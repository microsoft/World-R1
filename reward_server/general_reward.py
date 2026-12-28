"""Multi-GPU backend for the general visual-quality reward (HPSv2.1).

Uses `open_clip` directly to load `xswu/HPSv2` (`HPS_v2.1_compressed.pt`) instead of
relying on the unmaintained `hpsv2` package wrapper, avoiding:
- Headless Linux/Docker `from turtle import forward` (`No module named 'tkinter'`) crashes.
- Missing `bpe_simple_vocab_16e6.txt.gz` in the PyPI `hpsv2==1.2.0` wheel.
- PyTorch 2.6+ `torch.load(..., weights_only=True)` deserialization failures.
- Multi-GPU thread contention on process-global model dicts (uses spawned per-GPU workers).
"""

from __future__ import annotations

import os
import threading
import traceback
from io import BytesIO
from multiprocessing import get_context
from queue import Empty
from typing import Callable, List, Optional, Sequence

import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_HPSV21_REPO = "xswu/HPSv2"
DEFAULT_HPSV21_FILENAME = "HPS_v2.1_compressed.pt"


def resolve_hpsv21_checkpoint() -> str:
    """Resolve local path to HPSv2.1 weights via env var or Hugging Face Hub."""
    explicit = os.environ.get("HPS_V21_CKPT_PATH")
    if explicit and os.path.isfile(explicit):
        return explicit

    from huggingface_hub import hf_hub_download

    cache_dir = os.environ.get("HPS_ROOT") or None
    return hf_hub_download(
        repo_id=os.environ.get("HPS_V21_REPO_ID", DEFAULT_HPSV21_REPO),
        filename=os.environ.get("HPS_V21_FILENAME", DEFAULT_HPSV21_FILENAME),
        cache_dir=cache_dir,
    )


class HPSv21Scorer:
    """Clean, standalone ViT-H-14 HPSv2.1 image-text scorer backed by `open_clip`."""

    def __init__(self, device: Optional[torch.device] = None, ckpt_path: Optional[str] = None):
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.ckpt_path = ckpt_path
        self._model = None
        self._preprocess = None
        self._tokenizer = None

    def load(self) -> None:
        if self._model is not None:
            return
        import open_clip

        ckpt = self.ckpt_path or resolve_hpsv21_checkpoint()
        model, _, preprocess_val = open_clip.create_model_and_transforms(
            "ViT-H-14",
            pretrained=None,
            precision="amp" if self.device.type == "cuda" else "fp32",
            device=self.device,
            jit=False,
        )
        checkpoint = torch.load(ckpt, map_location=self.device, weights_only=False)
        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        model.requires_grad_(False)

        self._model = model
        self._preprocess = preprocess_val
        self._tokenizer = open_clip.get_tokenizer("ViT-H-14")

    @torch.no_grad()
    def __call__(self, pil_images: Sequence[Image.Image], prompt: str) -> List[float]:
        self.load()
        if not pil_images:
            return []

        image_batch = torch.stack([self._preprocess(img.convert("RGB")) for img in pil_images]).to(self.device)
        text_tokens = self._tokenizer([prompt]).to(self.device)

        use_amp = self.device.type == "cuda"
        with torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
            image_features = F.normalize(self._model.encode_image(image_batch).float(), dim=-1)
            text_features = F.normalize(self._model.encode_text(text_tokens).float(), dim=-1)
            scores = (image_features @ text_features.T).squeeze(-1)

        return [float(x) for x in scores.detach().cpu().tolist()]


def general_reward_worker_process(gpu_id: int, task_queue, result_queue) -> None:
    """Dedicated process owning one GPU's HPSv2.1 model state."""
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        scorer = HPSv21Scorer(device=torch.device("cuda:0"))
        scorer.load()
        result_queue.put(("READY", gpu_id))

        while True:
            task = task_queue.get()
            if task is None:
                break
            batch_idx, image_bytes, prompt = task
            try:
                image = Image.open(BytesIO(image_bytes)).convert("RGB")
                scores = scorer([image], prompt)
                result_queue.put((batch_idx, float(scores[0]), None))
            except Exception as exc:
                traceback.print_exc()
                result_queue.put((batch_idx, 0.5, str(exc)))
    except Exception as exc:
        traceback.print_exc()
        result_queue.put(("ERROR", gpu_id, str(exc)))


class GeneralRewardInstance:
    """Single-process general-reward worker with serialized execution."""

    def __init__(
        self,
        gpu_id: int = 0,
        score_fn: Optional[Callable[[Sequence[Image.Image], str], Sequence[float]]] = None,
    ):
        self.gpu_id = gpu_id
        self._custom_score_fn = score_fn
        self._scorer: Optional[HPSv21Scorer] = None
        self._lock = threading.Lock()

    def load_model(self) -> None:
        if self._custom_score_fn is None:
            dev = torch.device(f"cuda:{self.gpu_id}" if torch.cuda.is_available() else "cpu")
            self._scorer = HPSv21Scorer(device=dev)
            self._scorer.load()
        print(f"General reward worker {self.gpu_id} initialized")

    @torch.no_grad()
    def compute_score(self, images: Sequence[Image.Image], prompts: Sequence[str]) -> List[float]:
        with self._lock:
            if torch.cuda.is_available():
                torch.cuda.set_device(self.gpu_id)

            score_fn = self._custom_score_fn or self._scorer
            if score_fn is None:
                self.load_model()
                score_fn = self._scorer

            prompt_to_images: dict[str, list[tuple[int, Image.Image]]] = {}
            for index, prompt in enumerate(prompts):
                prompt_to_images.setdefault(prompt, []).append((index, images[index]))

            scores = [0.5] * len(images)
            for prompt, image_group in prompt_to_images.items():
                pil_images = [image for _, image in image_group]
                try:
                    hps_scores = score_fn(pil_images, prompt)
                    for group_index, (origin_index, _) in enumerate(image_group):
                        scores[origin_index] = float(hps_scores[group_index])
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as exc:
                    print(f"[GeneralReward] Scoring failed for prompt={prompt!r}: {exc}")
                    traceback.print_exc()
                    for origin_index, _ in image_group:
                        scores[origin_index] = 0.5

            return scores


class MultiGPUGeneralRewardManager:
    """Multi-GPU manager for general reward evaluation (process-isolated for >1 GPU)."""

    def __init__(
        self,
        score_fn: Optional[Callable[[Sequence[Image.Image], str], Sequence[float]]] = None,
    ):
        self._score_fn = score_fn
        self.instances: list[GeneralRewardInstance] = []
        self.processes: list = []
        self.task_queues: list = []
        self.result_queue = None
        self.num_gpus = 0
        self._batch_lock = threading.Lock()
        self._initialized = False

    @property
    def is_ready(self) -> bool:
        if not self._initialized:
            return False
        if self.processes:
            return all(p.is_alive() for p in self.processes)
        return bool(self.instances)

    def initialize(self) -> None:
        if self._score_fn is not None or not torch.cuda.is_available() or torch.cuda.device_count() <= 1:
            gpu_id = 0
            instance = GeneralRewardInstance(gpu_id=gpu_id, score_fn=self._score_fn)
            instance.load_model()
            self.instances = [instance]
            self.num_gpus = 1
            self._initialized = True
            return

        self.num_gpus = torch.cuda.device_count()
        ctx = get_context("spawn")
        self.result_queue = ctx.Queue()

        for gpu_id in range(self.num_gpus):
            task_queue = ctx.Queue()
            self.task_queues.append(task_queue)
            proc = ctx.Process(
                target=general_reward_worker_process,
                args=(gpu_id, task_queue, self.result_queue),
            )
            proc.start()
            self.processes.append(proc)

        for _ in range(self.num_gpus):
            msg = self._receive()
            if msg[0] != "READY":
                self.shutdown()
                raise RuntimeError(f"Unexpected general reward worker handshake: {msg}")
        self._initialized = True

    def _receive(self):
        while True:
            try:
                result = self.result_queue.get(timeout=1)
                break
            except Empty:
                for gpu_id, worker in enumerate(self.processes):
                    if not worker.is_alive():
                        self.shutdown()
                        raise RuntimeError(f"General reward worker {gpu_id} exited unexpectedly")
        if result[0] == "ERROR":
            self.shutdown()
            raise RuntimeError(f"General reward worker {result[1]} failed: {result[2]}")
        return result

    def compute_batch_scores(
        self, batch_images: Sequence[bytes], batch_prompts: Sequence[str]
    ) -> List[float]:
        with self._batch_lock:
            if not self._initialized:
                return [0.5] * len(batch_images)
            if self.processes:
                return self._compute_multiprocess(batch_images, batch_prompts)
            return self._compute_single(batch_images, batch_prompts)

    def _compute_single(
        self, batch_images: Sequence[bytes], batch_prompts: Sequence[str]
    ) -> List[float]:
        results = [0.5] * len(batch_images)
        valid_indices: list[int] = []
        valid_images: list[Image.Image] = []
        valid_prompts: list[str] = []

        for idx, (image_bytes, prompt) in enumerate(zip(batch_images, batch_prompts)):
            try:
                image = Image.open(BytesIO(image_bytes)).convert("RGB")
                valid_indices.append(idx)
                valid_images.append(image)
                valid_prompts.append(prompt)
            except Exception as exc:
                print(f"[GeneralReward] Failed to decode image {idx}: {exc}")

        if valid_images:
            scored = self.instances[0].compute_score(valid_images, valid_prompts)
            for origin_idx, val in zip(valid_indices, scored):
                results[origin_idx] = float(val)
        return results

    def _compute_multiprocess(
        self, batch_images: Sequence[bytes], batch_prompts: Sequence[str]
    ) -> List[float]:
        results = [0.5] * len(batch_images)
        pending: set[int] = set()
        for idx, (image_bytes, prompt) in enumerate(zip(batch_images, batch_prompts)):
            gpu_idx = idx % self.num_gpus
            pending.add(idx)
            self.task_queues[gpu_idx].put((idx, image_bytes, prompt))

        while pending:
            batch_idx, score, err = self._receive()
            pending.remove(batch_idx)
            if err is not None:
                print(f"[GeneralReward] Worker error on item {batch_idx}: {err}")
            results[batch_idx] = float(score)
        return results

    def shutdown(self) -> None:
        for task_queue in self.task_queues:
            task_queue.put(None)
        for proc in self.processes:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        self.processes.clear()
        self.task_queues.clear()
        self.instances.clear()
        self.result_queue = None
        self.num_gpus = 0
        self._initialized = False
