#!/usr/bin/env python3
"""Multi-GPU backend for the World-R1 3D reward."""

from __future__ import annotations

import base64
import datetime
import inspect
import json
import os
import re
import traceback
from io import BytesIO
from multiprocessing import Process, Queue
from queue import Empty
from threading import Event, Lock, Thread
from typing import Any, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from reward_server.reward_3d_backend import DEFAULT_RECONSTRUCTION_MODEL, Reward3DBackend

DEFAULT_QWEN_VL_MODEL = "Qwen/Qwen3-VL-4B-Instruct"

VIDEO_TASK_TEMPLATE = """You are given a text prompt: "{prompt}"
According the generated video sequence and the prompt, evaluate the video quality.

1. Analyze the video content and progression across all frames.
2. Identify key visual elements and instructions from the prompt.
3. Evaluate how well this video follows the prompt:
   - Does the camera movement align with the prompt? **If the camera is static, the score should be 0.**
   - Are all required elements present across the video?
   - Are object counts, colors, and positions accurate?
   - Is there logical temporal consistency between frames?

Provide a score from 0 to 9:
- 9: Perfect alignment with prompt and high quality
- 7-8: Very good alignment with minor issues
- 5-6: Good alignment but noticeable problems
- 3-4: Poor alignment with major issues
- 1-2: No alignment or very low quality
- 0: The camera is static, no movement.

Output only a single digit (0-9):"""

IMAGE_TASK_TEMPLATE = """You are a professional 3D vision expert. I used a text prompt to generate a video and reconstructed a corresponding 3D Pointmap from the video.
Original Prompt:
{text_prompt}

Your task is to judge the quality of the original video by analyzing the provided image of its resulting 3D pointmap. A good video (smooth, orbiting camera) creates a good pointmap. A bad video (static, jittery, or zooming) creates a bad pointmap.
Please provide a score from 0 to 9 based on these criteria:

- 9: Excellent - A dense, clean, and complete 3D model. Perfect 360° orbital motion, high stability.
- 7-8: Good - A clear object with strong 3D structure. May have minor holes or noise. Good, smooth camera arc with strong parallax.
- 4-6: Mediocre - Object is recognizable, but the map is sparse, noisy, or "flat" (lacks 3D depth). Poor parallax (e.g., just a zoom or pan instead of an orbit), or the video was jittery, blurry, or had object/lighting inconsistencies.
- 2-3: Poor - A chaotic jumble of points or a simple 2D projection. Static camera (no motion) or completely unstable.
- 0-1: Very Poor - Empty or just random noise. Unusable.

Output only a single digit (0-9):"""


def _lpips_inputs(rendered: torch.Tensor, reference: torch.Tensor):
    if rendered.ndim != 4 or reference.ndim != 4:
        raise ValueError("LPIPS expects TCHW tensors")
    if len(rendered) != len(reference) or not len(rendered):
        raise ValueError("LPIPS requires one rendered view per input frame")
    reference = reference.float()
    if reference.shape[-2:] != rendered.shape[-2:]:
        reference = torch.nn.functional.interpolate(
            reference, size=rendered.shape[-2:], mode="bilinear", align_corners=False
        )
    return rendered.float() * 2 - 1, reference * 2 - 1


def _pil_image_to_base64(image: Image.Image) -> str:
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image;base64,{encoded}"


def _resolve_digit_token_ids(processor: Any) -> List[int]:
    """Dynamically resolve token IDs for digits '0'..'9' instead of hardcoding 15..24."""
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        ids: List[int] = []
        for digit in range(10):
            encoded = tokenizer.encode(str(digit), add_special_tokens=False)
            if encoded:
                ids.append(int(encoded[-1]))
        if len(ids) == 10:
            return ids
    return list(range(15, 25))


def _prepare_model_inputs(batch_data: Any, device: torch.device) -> dict[str, Any]:
    """Forward ALL processor tensor outputs (including Transformers 5.x `mm_token_type_ids`)."""
    items = batch_data.items() if hasattr(batch_data, "items") else dict(batch_data).items()
    model_inputs: dict[str, Any] = {}
    for key, value in items:
        if value is None:
            continue
        if torch.is_tensor(value):
            model_inputs[key] = value.to(device)
        else:
            model_inputs[key] = value
    return model_inputs


class LocalQwenVLScorer:
    """Local Qwen3-VL logit-based scorer compatible with Transformers 4.x and 5.x.

    Fixes:
    - Forwards all processor tensors (including `mm_token_type_ids` required by Transformers 5.x).
    - Resolves digit token IDs dynamically from the tokenizer.
    - Disables `model.generate(...)` debug pass by default (5-10x faster); set
      `REWARD_3D_DEBUG_GENERATE=1` to re-enable.
    - Supports `QWEN_VL_MODEL_PATH` env override and `use_kernels=False` when available.
    """

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        model_path: Optional[str] = None,
        model: Optional[Any] = None,
        processor: Optional[Any] = None,
        vision_processor: Optional[Any] = None,
        debug_generate: Optional[bool] = None,
        temperature: float = 1.0,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.temperature = float(temperature)
        self.video_task_template = VIDEO_TASK_TEMPLATE
        self.image_task_template = IMAGE_TASK_TEMPLATE

        if debug_generate is None:
            self.debug_generate = (
                os.environ.get("REWARD_3D_DEBUG_GENERATE", "0").strip().lower()
                in {"1", "true", "yes"}
            )
        else:
            self.debug_generate = bool(debug_generate)

        resolved_model_path = (
            model_path
            or os.environ.get("QWEN_VL_MODEL_PATH")
            or DEFAULT_QWEN_VL_MODEL
        )

        if model is None or processor is None:
            import transformers
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            load_kwargs: dict[str, Any] = {}
            sig = inspect.signature(Qwen3VLForConditionalGeneration.from_pretrained)
            tf_major = int(str(getattr(transformers, "__version__", "4")).split(".")[0])
            if tf_major >= 5 or "dtype" in sig.parameters:
                load_kwargs["dtype"] = dtype
            else:
                load_kwargs["torch_dtype"] = dtype
            if (
                hasattr(Qwen3VLForConditionalGeneration, "set_use_kernels")
                or "use_kernels" in sig.parameters
            ):
                load_kwargs["use_kernels"] = False

            if model is None:
                model = Qwen3VLForConditionalGeneration.from_pretrained(
                    resolved_model_path,
                    **load_kwargs,
                ).to(self.device)
                model.requires_grad_(False)
                model.eval()
                if hasattr(model, "config") and hasattr(model.config, "use_cache"):
                    model.config.use_cache = False
            if processor is None:
                processor = AutoProcessor.from_pretrained(resolved_model_path)

        self.model = model
        self.processor = processor
        self._vision_processor = vision_processor
        self.digit_token_ids = _resolve_digit_token_ids(self.processor)

    def _extract_vision_info(self, messages: list):
        if self._vision_processor is not None:
            return self._vision_processor(messages)
        from qwen_vl_utils import process_vision_info

        return process_vision_info(messages)

    def _to_pil_frames(self, video: Any) -> List[Image.Image]:
        if isinstance(video, torch.Tensor):
            video_cpu = video.detach().cpu()
            if video_cpu.dtype.is_floating_point:
                video_cpu = (video_cpu.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
            frames: List[Image.Image] = []
            for idx in range(video_cpu.shape[0]):
                frame = video_cpu[idx]
                if frame.ndim == 3 and frame.shape[0] in (1, 3, 4):
                    frame = frame.permute(1, 2, 0)
                frames.append(Image.fromarray(frame.numpy()).convert("RGB"))
            return frames
        return list(video)

    def __call__(self, prompts: Sequence[str], videos: Sequence[Any]) -> List[float]:
        all_rewards: List[float] = []
        digit_ids_tensor = torch.as_tensor(
            self.digit_token_ids, device=self.device, dtype=torch.long
        )
        scores_range = torch.arange(0, 10, device=self.device, dtype=torch.float32)

        for prompt, video in zip(prompts, videos):
            batch_data = None
            model_inputs = None
            outputs = None
            logits = None
            try:
                pil_frames = self._to_pil_frames(video)
                if len(pil_frames) == 1:
                    task = self.image_task_template.format(text_prompt=prompt)
                    message = {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": _pil_image_to_base64(pil_frames[0])},
                            {"type": "text", "text": task},
                        ],
                    }
                else:
                    task = self.video_task_template.format(prompt=prompt)
                    message = {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": [_pil_image_to_base64(frame) for frame in pil_frames],
                            },
                            {"type": "text", "text": task},
                        ],
                    }

                text = self.processor.apply_chat_template(
                    [message], tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = self._extract_vision_info([[message]])
                batch_data = self.processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )

                model_inputs = _prepare_model_inputs(batch_data, self.device)
                input_ids = model_inputs["input_ids"]
                attention_mask = model_inputs.get("attention_mask")
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids)
                    model_inputs["attention_mask"] = attention_mask

                with torch.no_grad():
                    outputs = self.model(
                        **model_inputs,
                        use_cache=False,
                        return_dict=True,
                    )

                logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                last_valid_indices = (attention_mask != 0).long().cumsum(dim=1).argmax(dim=1)
                batch_arange = torch.arange(logits.size(0), device=logits.device)
                last_token_logits = logits[batch_arange, last_valid_indices, :]

                digit_logits = last_token_logits.index_select(-1, digit_ids_tensor).float()
                probs = (digit_logits / self.temperature).softmax(dim=-1)
                raw_score = float((probs * scores_range).sum(dim=-1)[0].item())
                score = float(np.clip(raw_score / 9.0, 0.0, 1.0))

                if self.debug_generate and hasattr(self.model, "generate"):
                    try:
                        generated_ids = self.model.generate(
                            **model_inputs,
                            max_new_tokens=128,
                            do_sample=False,
                        )
                        generated_text = self.processor.batch_decode(
                            generated_ids[:, input_ids.shape[1] :],
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )[0]
                        print(f"[Process {os.getpid()}] Generated text (debug): {generated_text.strip()}")
                    except Exception as gen_exc:
                        print(f"[Process {os.getpid()}] Debug generation failed: {gen_exc}")

                all_rewards.append(score)
            except Exception as exc:
                print(f"[Process {os.getpid()}] Error scoring video with Qwen3-VL: {exc}")
                traceback.print_exc()
                all_rewards.append(0.0)
            finally:
                del batch_data, model_inputs, outputs, logits
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        return all_rewards


class OpenAIScorer:
    """OpenAI / Azure OpenAI compatible vision scorer (no broken private imports)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_key = api_key or os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.endpoint = endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT") or os.environ.get(
            "OPENAI_API_BASE", "https://api.openai.com/v1/chat/completions"
        )
        self.model = model or os.environ.get("OPENAI_VISION_MODEL", "gpt-4o")
        self.video_task_template = """You are a professional 3D vision expert. I used a text prompt to generate a video and reconstructed a corresponding 3D Pointmap from the video.
Original Prompt:
{text_prompt}

Please provide a score from 0 to 10 based on 3D completeness, parallax, and stability.
Format your final answer as: <Score>X</Score>
"""
        self.image_task_template = self.video_task_template

    def __call__(self, prompts: Sequence[str], videos: Sequence[Any]) -> List[float]:
        import requests

        if not self.api_key:
            raise RuntimeError(
                "OpenAIScorer requires AZURE_OPENAI_API_KEY or OPENAI_API_KEY to be set."
            )

        all_rewards: List[float] = []
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "api-key": self.api_key,
        }

        for prompt, video in zip(prompts, videos):
            try:
                if isinstance(video, torch.Tensor):
                    video_cpu = video.detach().cpu()
                    if video_cpu.dtype.is_floating_point:
                        video_cpu = (video_cpu.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
                    frame = video_cpu[video_cpu.shape[0] // 2] if video_cpu.shape[0] > 1 else video_cpu[0]
                    if frame.ndim == 3 and frame.shape[0] in (1, 3, 4):
                        frame = frame.permute(1, 2, 0)
                    pil_img = Image.fromarray(frame.numpy()).convert("RGB")
                elif isinstance(video, str):
                    pil_img = Image.open(video).convert("RGB")
                else:
                    pil_img = video[len(video) // 2].convert("RGB")

                image_url = _pil_image_to_base64(pil_img)
                question = self.video_task_template.format(text_prompt=prompt)
                payload = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": question},
                                {"type": "image_url", "image_url": {"url": image_url}},
                            ],
                        }
                    ],
                    "max_tokens": 64,
                }
                resp = requests.post(self.endpoint, headers=headers, json=payload, timeout=120)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                match = re.search(r"<Score>(\d+(?:\.\d+)?)</Score>", content)
                score = float(np.clip(float(match.group(1)) / 10.0, 0.0, 1.0)) if match else 0.0
                all_rewards.append(score)
            except Exception as exc:
                print(f"[Process {os.getpid()}] Error scoring with OpenAIScorer: {exc}")
                traceback.print_exc()
                all_rewards.append(0.0)

        return all_rewards


def reward_3d_worker_process(gpu_id, model_name, scorer_type, task_queue, result_queue):
    """Worker process running the 3D reward stack on a dedicated physical GPU."""
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        import torch as torch_local

        device = torch_local.device("cuda:0")
        print(f"[Process {os.getpid()}] Initializing 3D reward backend on physical GPU {gpu_id}")
        resolved_recon_model = os.environ.get("DA3_MODEL_PATH") or model_name
        reward_3d_backend = Reward3DBackend(device=device, model_name=resolved_recon_model)

        if scorer_type == "qwen":
            gs_scorer = LocalQwenVLScorer(device=device, dtype=torch_local.bfloat16)
            meta_scorer = gs_scorer
            print(f"[Process {os.getpid()}] 3D reward backend + Qwen3-VL ready on GPU {gpu_id}")
        elif scorer_type == "openai":
            gs_scorer = LocalQwenVLScorer(device=device, dtype=torch_local.bfloat16)
            meta_scorer = OpenAIScorer()
            print(f"[Process {os.getpid()}] 3D reward backend + Qwen3-VL + OpenAI ready on GPU {gpu_id}")
        else:
            raise ValueError(f"Unknown scorer_type: {scorer_type}. Must be 'qwen' or 'openai'")

        lpips_model = None

        def compute_lpips_gs_score(gs_video_tensor, input_video_tensor):
            nonlocal lpips_model
            gs_norm, input_norm = _lpips_inputs(gs_video_tensor, input_video_tensor)
            if lpips_model is None:
                import lpips as lpips_lib

                lpips_model = lpips_lib.LPIPS(net="alex").to(device)
                lpips_model.eval()
            with torch_local.no_grad():
                lpips_values = lpips_model(gs_norm, input_norm)
            lpips_mean = float(lpips_values.mean().item())
            return float(np.clip(1.0 - lpips_mean, 0.0, 1.0))

        save_artifacts = os.environ.get("REWARD_3D_SAVE_ARTIFACTS", "1").strip().lower() not in {
            "0",
            "false",
            "no",
        }
        result_queue.put(("READY", gpu_id))

        while True:
            task = task_queue.get()
            if task is None:
                print(f"[Process {os.getpid()}] Received shutdown signal")
                break

            req_id = None
            camera_trajectory = None
            if len(task) == 7:
                req_id, batch_idx, video_frames, prompt, save_dir, use_lpips, camera_trajectory = task
            elif len(task) == 6:
                batch_idx, video_frames, prompt, save_dir, use_lpips, camera_trajectory = task
            elif len(task) == 5:
                batch_idx, video_frames, prompt, save_dir, use_lpips = task
            elif len(task) == 4:
                batch_idx, video_frames, prompt, save_dir = task
                use_lpips = False
            else:
                raise ValueError(f"Unexpected task format of length {len(task)}")

            try:
                frames_tensors = []
                for img in video_frames:
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    frame_tensor = torch_local.from_numpy(np.array(img)).float() / 255.0
                    frames_tensors.append(frame_tensor.permute(2, 0, 1))

                video_tensor = torch_local.stack(frames_tensors, dim=0).to(device)
                gs_video, meta_view, camera_motion_score, trajectory_comparison_image = (
                    reward_3d_backend(
                        video_tensor,
                        camera_trajectory=camera_trajectory,
                        trj_mode="original" if use_lpips else "extend",
                    )
                )

                gs_video_path = ""
                meta_view_path = ""
                trajectory_comparison_path = ""
                if save_artifacts and save_dir:
                    import cv2 as cv2_local

                    os.makedirs(save_dir, exist_ok=True)
                    gs_video_path = os.path.join(save_dir, f"batch_{batch_idx}_gs_video.mp4")
                    gs_frames_np = (gs_video.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    height, width = gs_frames_np.shape[1:3]
                    fourcc = cv2_local.VideoWriter_fourcc(*"mp4v")
                    gs_writer = cv2_local.VideoWriter(gs_video_path, fourcc, 24, (width, height))
                    for frame in gs_frames_np:
                        gs_writer.write(cv2_local.cvtColor(frame, cv2_local.COLOR_RGB2BGR))
                    gs_writer.release()

                    meta_view_path = os.path.join(save_dir, f"batch_{batch_idx}_meta_view.png")
                    meta_view_np = (meta_view.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    cv2_local.imwrite(
                        meta_view_path, cv2_local.cvtColor(meta_view_np, cv2_local.COLOR_RGB2BGR)
                    )

                    if trajectory_comparison_image is not None:
                        trajectory_comparison_path = os.path.join(
                            save_dir, f"batch_{batch_idx}_trajectory_comparison.png"
                        )
                        cv2_local.imwrite(
                            trajectory_comparison_path,
                            cv2_local.cvtColor(trajectory_comparison_image, cv2_local.COLOR_RGB2BGR),
                        )

                if use_lpips:
                    gs_score = compute_lpips_gs_score(gs_video, video_tensor)
                else:
                    gs_scores = gs_scorer([prompt], [gs_video])
                    gs_score = gs_scores[0] if gs_scores else 0.0

                meta_scores = meta_scorer([prompt], [meta_view.unsqueeze(0)])
                meta_score = meta_scores[0] if meta_scores else 0.0

                gs_score = float(np.clip(gs_score, 0.0, 1.0))
                meta_score = float(np.clip(meta_score, 0.0, 1.0))
                camera_motion_score = float(np.clip(camera_motion_score, 0.0, 1.0))
                final_score = gs_score + meta_score + camera_motion_score

                del video_tensor, gs_video, meta_view, trajectory_comparison_image
                torch_local.cuda.empty_cache()

                payload = (
                    batch_idx,
                    gs_score,
                    meta_score,
                    camera_motion_score,
                    final_score,
                    gs_video_path,
                    meta_view_path,
                    trajectory_comparison_path,
                )
                result_queue.put(("RESULT", req_id, *payload) if req_id is not None else payload)
            except Exception as exc:
                print(f"[Process {os.getpid()}] Error processing batch {batch_idx}: {exc}")
                traceback.print_exc()
                try:
                    torch_local.cuda.empty_cache()
                    torch_local.cuda.synchronize()
                except Exception:
                    pass
                fallback = (batch_idx, 0.0, 0.0, 0.0, 0.0, "", "", "")
                result_queue.put(("RESULT", req_id, *fallback) if req_id is not None else fallback)

    except Exception as exc:
        print(f"[Process {os.getpid()}] Fatal error in worker process: {exc}")
        traceback.print_exc()
        result_queue.put(("ERROR", gpu_id, str(exc)))


class MultiGPUReward3DManager:
    """Multi-GPU manager for 3D reward evaluation (concurrent work-stealing when num_gpus > 1)."""

    def __init__(
        self,
        model_name: str = DEFAULT_RECONSTRUCTION_MODEL,
        scorer_type: str = "qwen",
        use_lpips: bool = False,
    ):
        self.model_name = model_name
        self.scorer_type = scorer_type
        self.use_lpips = use_lpips
        self.num_gpus = 0
        self.processes: list = []
        self.task_queues: list = []
        self.task_queue = None
        self.result_queue = None
        self.current_gpu_index = 0
        self.call_counter = 0
        self.last_results = None
        self._batch_lock = Lock()
        self._pending: set[int] = set()
        self._state_lock = Lock()
        self._inflight: dict[int, dict[str, Any]] = {}
        self._stop_event = Event()
        self._dispatcher: Optional[Thread] = None
        self._fatal_error: Optional[str] = None
        self._save_artifacts = os.environ.get("REWARD_3D_SAVE_ARTIFACTS", "1").strip().lower() not in {
            "0",
            "false",
            "no",
        }

    @property
    def is_ready(self) -> bool:
        return (
            bool(self.processes)
            and self._fatal_error is None
            and all(p.is_alive() for p in self.processes)
        )

    def initialize(self):
        if not torch.cuda.is_available():
            print("CUDA not available. Cannot run the 3D reward backend.")
            return

        self.num_gpus = torch.cuda.device_count()
        self.result_queue = Queue()
        self._stop_event.clear()
        self._fatal_error = None

        if self.num_gpus > 1:
            print(f"Initializing the 3D reward backend on {self.num_gpus} GPUs (concurrent work-stealing)")
            self.task_queue = Queue()
            self.task_queues = [self.task_queue]
            for gpu_id in range(self.num_gpus):
                process = Process(
                    target=reward_3d_worker_process,
                    args=(gpu_id, self.model_name, self.scorer_type, self.task_queue, self.result_queue),
                )
                process.start()
                self.processes.append(process)
                print(f"Started worker process for GPU {gpu_id} (PID: {process.pid})")
            self._wait_for_workers()
            self._dispatcher = Thread(target=self._dispatch_loop, daemon=True)
            self._dispatcher.start()
        else:
            print(f"Initializing the 3D reward backend on {self.num_gpus} GPUs")
            for gpu_id in range(self.num_gpus):
                task_queue = Queue()
                self.task_queues.append(task_queue)
                process = Process(
                    target=reward_3d_worker_process,
                    args=(gpu_id, self.model_name, self.scorer_type, task_queue, self.result_queue),
                )
                process.start()
                self.processes.append(process)
                print(f"Started worker process for GPU {gpu_id} (PID: {process.pid})")
            self._wait_for_workers()

        print(f"Multi-GPU 3D reward backend initialized with {self.num_gpus} worker processes")

    def _receive(self):
        while True:
            try:
                result = self.result_queue.get(timeout=1)
                break
            except Empty:
                for gpu_id, worker in enumerate(self.processes):
                    if not worker.is_alive():
                        self.shutdown()
                        raise RuntimeError(f"3D reward worker {gpu_id} exited without a result")
        if result[0] == "ERROR":
            self.shutdown()
            raise RuntimeError(f"3D reward worker {result[1]} failed: {result[2]}")
        return result

    def _wait_for_workers(self):
        for _ in range(self.num_gpus):
            _, gpu_id = self._receive()
            print(f"Worker for GPU {gpu_id} is ready")

    def _fail_all_inflight(self, err_msg: str) -> None:
        with self._state_lock:
            self._fatal_error = err_msg
            for state in self._inflight.values():
                state["error"] = err_msg
                state["event"].set()

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                msg = self.result_queue.get(timeout=0.5)
            except Empty:
                for gpu_id, worker in enumerate(self.processes):
                    if not worker.is_alive():
                        self._fail_all_inflight(f"3D reward worker {gpu_id} exited without a result")
                        return
                continue
            if msg[0] == "ERROR":
                self._fail_all_inflight(f"3D reward worker {msg[1]} failed: {msg[2]}")
                return
            if msg[0] == "RESULT":
                (
                    _,
                    req_id,
                    batch_idx,
                    gs_score,
                    meta_score,
                    camera_motion_score,
                    final_score,
                    gs_video_path,
                    meta_view_path,
                    trajectory_comparison_path,
                ) = msg
                with self._state_lock:
                    state = self._inflight.get(req_id)
                    if state is not None:
                        state["results"][batch_idx].update(
                            {
                                "gs_score": float(gs_score),
                                "meta_score": float(meta_score),
                                "camera_motion_score": float(camera_motion_score),
                                "final_score": float(final_score),
                                "gs_video_path": gs_video_path,
                                "meta_view_path": meta_view_path,
                                "trajectory_comparison_path": trajectory_comparison_path,
                            }
                        )
                        state["remaining"] -= 1
                        if state["remaining"] <= 0:
                            state["event"].set()

    def compute_batch_scores(self, batch_videos, batch_prompts, camera_trajectories=None, use_lpips=None):
        return self.compute_batch_scores_with_details(
            batch_videos, batch_prompts, camera_trajectories, use_lpips
        )[0]

    def compute_batch_scores_with_details(
        self, batch_videos, batch_prompts, camera_trajectories=None, use_lpips=None
    ):
        if self._dispatcher is not None and self.task_queue is not None:
            return self._score_batch_concurrent(batch_videos, batch_prompts, camera_trajectories, use_lpips)
        with self._batch_lock:
            if self._pending:
                raise RuntimeError("Previous 3D reward batch was interrupted with outstanding results")
            return self._score_batch(batch_videos, batch_prompts, camera_trajectories, use_lpips)

    def _prepare_batch_inputs(self, batch_videos, batch_prompts, camera_trajectories, use_lpips):
        if use_lpips is None:
            use_lpips = self.use_lpips
        batch_size = len(batch_videos)
        per_video_results = [
            dict(
                video_id=i,
                prompt=prompt,
                lpips=bool(use_lpips),
                gs_score=0.0,
                meta_score=0.0,
                camera_motion_score=0.0,
                final_score=0.0,
                gs_video_path="",
                meta_view_path="",
                trajectory_comparison_path="",
            )
            for i, prompt in enumerate(batch_prompts)
        ]

        if camera_trajectories is None:
            camera_trajectories = [None] * batch_size
        elif not isinstance(camera_trajectories, list):
            camera_trajectories = [camera_trajectories] * batch_size
        elif len(camera_trajectories) != batch_size:
            if len(camera_trajectories) < batch_size:
                camera_trajectories = camera_trajectories + [None] * (batch_size - len(camera_trajectories))
            else:
                camera_trajectories = camera_trajectories[:batch_size]

        tasks = []
        for batch_idx, (video_frames, prompt, camera_trajectory) in enumerate(
            zip(batch_videos, batch_prompts, camera_trajectories, strict=True)
        ):
            try:
                frames = [Image.open(BytesIO(frame_bytes)).convert("RGB") for frame_bytes in video_frames]
                tasks.append((batch_idx, frames, prompt, use_lpips, camera_trajectory))
            except Exception as exc:
                print(f"Error preparing batch {batch_idx}: {exc}")

        return per_video_results, tasks

    def _score_batch_concurrent(self, batch_videos, batch_prompts, camera_trajectories, use_lpips):
        if not self.processes:
            print("Error: 3D reward worker processes not initialized")
            return [0.0] * len(batch_videos), None
        if self._fatal_error is not None:
            raise RuntimeError(self._fatal_error)

        per_video_results, tasks = self._prepare_batch_inputs(
            batch_videos, batch_prompts, camera_trajectories, use_lpips
        )
        with self._state_lock:
            req_id = self.call_counter
            self.call_counter += 1
            batch_dir = ""
            if self._save_artifacts:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                batch_dir = f"logs/reward_3d/call_{req_id}_{timestamp}"
            done_event = Event()
            if tasks:
                self._inflight[req_id] = {
                    "results": per_video_results,
                    "remaining": len(tasks),
                    "event": done_event,
                    "error": None,
                }
            else:
                done_event.set()

        if tasks:
            for batch_idx, frames, prompt, task_use_lpips, camera_trajectory in tasks:
                self.task_queue.put(
                    (req_id, batch_idx, frames, prompt, batch_dir, task_use_lpips, camera_trajectory)
                )
            done_event.wait()
            with self._state_lock:
                state = self._inflight.pop(req_id, None)
            if state is not None and state.get("error"):
                raise RuntimeError(state["error"])

        if self._save_artifacts and batch_dir:
            os.makedirs(batch_dir, exist_ok=True)
            with open(os.path.join(batch_dir, "reward_3d_scores.json"), "w", encoding="utf-8") as handle:
                json.dump(per_video_results, handle, ensure_ascii=False, indent=2)

        final_scores = [row["final_score"] for row in per_video_results]
        self.last_results = {
            "batch_dir": batch_dir,
            "final_scores": final_scores,
            "gs_scores": [row["gs_score"] for row in per_video_results],
            "meta_scores": [row["meta_score"] for row in per_video_results],
            "camera_motion_scores": [row["camera_motion_score"] for row in per_video_results],
            "per_video_results": per_video_results,
        }
        return final_scores, per_video_results

    def _score_batch(self, batch_videos, batch_prompts, camera_trajectories, use_lpips):
        if not self.processes:
            print("Error: 3D reward worker processes not initialized")
            return [0.0] * len(batch_videos), None

        per_video_results, tasks = self._prepare_batch_inputs(
            batch_videos, batch_prompts, camera_trajectories, use_lpips
        )
        batch_dir = ""
        if self._save_artifacts:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            batch_dir = f"logs/reward_3d/call_{self.call_counter}_{timestamp}"
            os.makedirs(batch_dir, exist_ok=True)
        self.call_counter += 1

        for batch_idx, frames, prompt, task_use_lpips, camera_trajectory in tasks:
            gpu_idx = self.current_gpu_index % self.num_gpus
            self._pending.add(batch_idx)
            self.task_queues[gpu_idx].put(
                (batch_idx, frames, prompt, batch_dir, task_use_lpips, camera_trajectory)
            )
            self.current_gpu_index += 1

        while self._pending:
            (
                batch_idx,
                gs_score,
                meta_score,
                camera_motion_score,
                final_score,
                gs_video_path,
                meta_view_path,
                trajectory_comparison_path,
            ) = self._receive()
            self._pending.remove(batch_idx)
            per_video_results[batch_idx].update(
                {
                    "gs_score": float(gs_score),
                    "meta_score": float(meta_score),
                    "camera_motion_score": float(camera_motion_score),
                    "final_score": float(final_score),
                    "gs_video_path": gs_video_path,
                    "meta_view_path": meta_view_path,
                    "trajectory_comparison_path": trajectory_comparison_path,
                }
            )

        if self._save_artifacts and batch_dir:
            results_path = os.path.join(batch_dir, "reward_3d_scores.json")
            with open(results_path, "w", encoding="utf-8") as handle:
                json.dump(per_video_results, handle, ensure_ascii=False, indent=2)

        final_scores = [row["final_score"] for row in per_video_results]
        self.last_results = {
            "batch_dir": batch_dir,
            "final_scores": final_scores,
            "gs_scores": [row["gs_score"] for row in per_video_results],
            "meta_scores": [row["meta_score"] for row in per_video_results],
            "camera_motion_scores": [row["camera_motion_score"] for row in per_video_results],
            "per_video_results": per_video_results,
        }
        return final_scores, per_video_results

    def shutdown(self):
        print("Shutting down 3D reward worker processes...")
        self._stop_event.set()
        if self.task_queue is not None:
            for _ in self.processes:
                try:
                    self.task_queue.put(None)
                except Exception:
                    pass
        else:
            for task_queue in self.task_queues:
                try:
                    task_queue.put(None)
                except Exception:
                    pass

        for process in self.processes:
            process.join(timeout=10)
            if process.is_alive():
                print(f"Force terminating process {process.pid}")
                process.terminate()
                process.join()

        self.processes.clear()
        self.task_queues.clear()
        self.task_queue = None
        self._pending.clear()
        with self._state_lock:
            self._inflight.clear()
        self._dispatcher = None
        self.result_queue = None
        self.num_gpus = 0
        print("All 3D reward worker processes shut down")
