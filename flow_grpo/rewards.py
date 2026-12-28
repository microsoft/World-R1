"""World-R1 reward client and multi-reward aggregation.

Implements:
    R = R_3D + R_gen, where R_3D = S_meta + S_recon + S_traj.

Fixes over upstream:
- Calls `response.raise_for_status()` before `pickle.loads(...)` so HTTP 500 errors
  surface readable server tracebacks instead of opaque `UnpicklingError`.
- Bounded HTTP retry policy (`REWARD_HTTP_RETRIES`, default 5, transient 502/503/504 only).
- Per-item dynamic masking (a mixed static/dynamic batch still scores static items with `reward_3d`).
- Configurable `skip_3d_rewards` list (honors `config.dynamic_training.skip_3d_rewards`).
- Deterministic frame-selection option for `remote_reward_general` (`middle`, `multi`, or `random`).
"""

from __future__ import annotations

import os
import pickle
import random
import time
from io import BytesIO
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import requests
import torch
from PIL import Image
from requests.adapters import HTTPAdapter, Retry

REWARD_3D = "reward_3d"
REWARD_GENERAL = "reward_general"
REWARD_TOTAL = "reward_total"
SCORE_META_VIEW = "score_meta_view"
SCORE_RECONSTRUCTION = "score_reconstruction"
SCORE_TRAJECTORY_ALIGNMENT = "score_trajectory_alignment"
TRAJECTORY_COMPARISON_PATHS = "trajectory_comparison_paths"


def _resolve_remote_url(
    url_env: str,
    host_env: str,
    port_env: str,
    default_path: str,
    default_port: int,
) -> str:
    explicit_url = os.getenv(url_env)
    if explicit_url:
        return explicit_url.rstrip("/")

    explicit_host = os.getenv(host_env)
    explicit_port = os.getenv(port_env)
    if explicit_host or explicit_port:
        host = explicit_host or "127.0.0.1"
        port = int(explicit_port or default_port)
        return f"http://{host}:{port}"

    host = os.getenv("REWARD_SERVER_HOST", "127.0.0.1")
    port = int(os.getenv("REWARD_SERVER_PORT", str(default_port)))
    return f"http://{host}:{port}{default_path}"


def _build_http_session() -> requests.Session:
    sess = requests.Session()
    sess.trust_env = False
    max_retries = int(os.getenv("REWARD_HTTP_RETRIES", "5"))
    retries = Retry(
        total=max_retries,
        connect=max_retries,
        read=max_retries,
        backoff_factor=1.0,
        status_forcelist=[502, 503, 504],
        allowed_methods=False,
    )
    sess.mount("http://", HTTPAdapter(max_retries=retries))
    sess.mount("https://", HTTPAdapter(max_retries=retries))
    return sess


def wait_for_reward_server(url: str, timeout: float = 180.0, poll_interval: float = 1.0) -> bool:
    """Poll `{url}/health` until HTTP 200 or timeout expires."""
    health_url = url.rstrip("/") + "/health"
    sess = requests.Session()
    sess.trust_env = False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = sess.get(health_url, timeout=5)
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(poll_interval)
    return False


def _decode_pickle_response(response: requests.Response, service_name: str) -> dict[str, Any]:
    if not response.ok:
        detail = response.content.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"{service_name} HTTP {response.status_code} from {response.url}: {detail[:1000]}"
        )
    try:
        return pickle.loads(response.content)
    except Exception as exc:
        preview = response.content[:200]
        raise RuntimeError(
            f"{service_name} returned non-pickle payload from {response.url}: {preview!r}"
        ) from exc


def _frame_to_rgb_uint8(frame: torch.Tensor) -> np.ndarray:
    frame_cpu = frame.detach().cpu()
    if frame_cpu.ndim == 3 and frame_cpu.shape[0] == 3 and frame_cpu.shape[-1] != 3:
        frame_cpu = frame_cpu.permute(1, 2, 0)
    if frame_cpu.dtype.is_floating_point:
        frame_cpu = (frame_cpu.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    else:
        frame_cpu = frame_cpu.to(torch.uint8)
    return frame_cpu.numpy()


def remote_reward_3d(device):
    del device

    batch_size = 8
    url = _resolve_remote_url(
        url_env="REWARD_3D_SERVER_URL",
        host_env="REWARD_3D_HOST",
        port_env="REWARD_3D_PORT",
        default_path="/",
        default_port=8089,
    )
    sess = _build_http_session()

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = images.detach().cpu()
            if images.dim() == 4:
                images = images.unsqueeze(1)

        batch_videos = []
        for b in range(len(images)):
            video = images[b]
            video_frames = []
            for frame_idx in range(len(video)):
                frame = video[frame_idx]
                frame_np = _frame_to_rgb_uint8(frame) if isinstance(frame, torch.Tensor) else np.asarray(frame, dtype=np.uint8)
                buffer = BytesIO()
                Image.fromarray(frame_np).save(buffer, format="JPEG")
                video_frames.append(buffer.getvalue())
            batch_videos.append(video_frames)

        num_items = len(prompts) if prompts is not None else len(batch_videos)
        if isinstance(metadata, list):
            camera_trajectories = [
                item.get("camera_trajectory") if isinstance(item, dict) else None
                for item in metadata
            ]
        elif isinstance(metadata, dict):
            camera_trajectories = [metadata.get("camera_trajectory")] * num_items
        else:
            camera_trajectories = [None] * num_items

        if len(camera_trajectories) < num_items:
            camera_trajectories.extend([None] * (num_items - len(camera_trajectories)))
        elif len(camera_trajectories) > num_items:
            camera_trajectories = camera_trajectories[:num_items]

        all_scores: list[float] = []
        all_reconstruction_scores: list[float] = []
        all_meta_view_scores: list[float] = []
        all_trajectory_alignment_scores: list[float] = []
        all_trajectory_comparison_paths: list[str] = []

        for start in range(0, len(batch_videos), batch_size):
            end = start + batch_size
            data = {
                "videos": batch_videos[start:end],
                "prompts": list(prompts[start:end]),
                "camera_trajectories": camera_trajectories[start:end],
            }
            response = sess.post(url, data=pickle.dumps(data), timeout=2000)
            response_data = _decode_pickle_response(response, "reward_3d")
            all_scores.extend(float(x) for x in response_data["outputs"])
            if response_data.get("details"):
                all_reconstruction_scores.extend(float(item["gs_score"]) for item in response_data["details"])
                all_meta_view_scores.extend(float(item["meta_score"]) for item in response_data["details"])
                all_trajectory_alignment_scores.extend(
                    float(item["camera_motion_score"]) for item in response_data["details"]
                )
                all_trajectory_comparison_paths.extend(
                    item.get("trajectory_comparison_path", "") for item in response_data["details"]
                )

        out_metadata: dict[str, Any] = {}
        if all_reconstruction_scores:
            out_metadata[SCORE_RECONSTRUCTION] = all_reconstruction_scores
        if all_meta_view_scores:
            out_metadata[SCORE_META_VIEW] = all_meta_view_scores
        if all_trajectory_alignment_scores:
            out_metadata[SCORE_TRAJECTORY_ALIGNMENT] = all_trajectory_alignment_scores
        if all_trajectory_comparison_paths:
            out_metadata[TRAJECTORY_COMPARISON_PATHS] = all_trajectory_comparison_paths
        return all_scores, out_metadata

    return _fn


def remote_reward_general(device):
    del device

    batch_size = 64
    url = _resolve_remote_url(
        url_env="GENERAL_REWARD_SERVER_URL",
        host_env="GENERAL_REWARD_HOST",
        port_env="GENERAL_REWARD_PORT",
        default_path="/",
        default_port=8090,
    )
    sess = _build_http_session()
    default_strategy = os.getenv("REWARD_GENERAL_FRAME_STRATEGY", "middle").strip().lower()

    def _select_frame_indices(num_frames: int, strategy: str) -> List[int]:
        if num_frames <= 1:
            return [0]
        if strategy == "random":
            return [random.randint(0, num_frames - 1)]
        if strategy == "multi":
            return sorted({0, num_frames // 2, num_frames - 1})
        # Default "middle": deterministic and representative across train and eval.
        return [num_frames // 2]

    def _fn(images, prompts, metadata):
        strategy = default_strategy
        if isinstance(metadata, dict) and metadata.get("frame_strategy"):
            strategy = str(metadata["frame_strategy"]).lower()
        elif isinstance(metadata, list) and metadata and isinstance(metadata[0], dict) and metadata[0].get("frame_strategy"):
            strategy = str(metadata[0]["frame_strategy"]).lower()

        per_item_frames: list[list[bytes]] = []
        if isinstance(images, torch.Tensor):
            images_cpu = images.detach().cpu()
            if images_cpu.dim() == 5:
                num_frames = images_cpu.shape[1]
                frame_indices = _select_frame_indices(num_frames, strategy)
                for b in range(images_cpu.shape[0]):
                    encoded_list = []
                    for f_idx in frame_indices:
                        arr = _frame_to_rgb_uint8(images_cpu[b, f_idx])
                        buf = BytesIO()
                        Image.fromarray(arr).save(buf, format="JPEG")
                        encoded_list.append(buf.getvalue())
                    per_item_frames.append(encoded_list)
            elif images_cpu.dim() == 4:
                for b in range(images_cpu.shape[0]):
                    arr = _frame_to_rgb_uint8(images_cpu[b])
                    buf = BytesIO()
                    Image.fromarray(arr).save(buf, format="JPEG")
                    per_item_frames.append([buf.getvalue()])
            else:
                raise ValueError(f"Expected 4D or 5D tensor for general reward, got shape {tuple(images_cpu.shape)}")
        else:
            for item in images:
                arr = np.asarray(item, dtype=np.uint8)
                buf = BytesIO()
                Image.fromarray(arr).save(buf, format="JPEG")
                per_item_frames.append([buf.getvalue()])

        flat_images: list[bytes] = []
        flat_prompts: list[str] = []
        counts: list[int] = []
        for frames_for_item, prompt in zip(per_item_frames, prompts):
            counts.append(len(frames_for_item))
            flat_images.extend(frames_for_item)
            flat_prompts.extend([prompt] * len(frames_for_item))

        flat_scores: list[float] = []
        for start in range(0, len(flat_images), batch_size):
            end = start + batch_size
            data = {"images": flat_images[start:end], "prompts": flat_prompts[start:end]}
            response = sess.post(url, data=pickle.dumps(data), timeout=1000)
            response_data = _decode_pickle_response(response, "reward_general")
            flat_scores.extend(float(x) for x in response_data["outputs"])

        all_scores: list[float] = []
        cursor = 0
        for count in counts:
            chunk = flat_scores[cursor : cursor + count]
            all_scores.append(float(np.mean(chunk)) if chunk else 0.0)
            cursor += count

        return all_scores, {}

    return _fn


def _slice_items(items: Any, indices: Sequence[int]):
    if isinstance(items, torch.Tensor):
        return items[list(indices)]
    if isinstance(items, np.ndarray):
        return items[list(indices)]
    return [items[i] for i in indices]


def multi_score(
    device,
    score_dict: dict[str, float],
    skip_3d_rewards: Optional[Iterable[str]] = None,
    reward_fns_override: Optional[dict[str, Any]] = None,
):
    reward_functions = {
        REWARD_3D: remote_reward_3d,
        REWARD_GENERAL: remote_reward_general,
    }
    if reward_fns_override:
        reward_fns = {k: reward_fns_override[k] for k in score_dict}
    else:
        unknown_rewards = set(score_dict.keys()) - set(reward_functions.keys())
        if unknown_rewards:
            raise ValueError(
                f"Unknown reward keys: {sorted(unknown_rewards)}. "
                f"Supported keys: {sorted(reward_functions.keys())}."
            )
        reward_fns = {reward_name: reward_functions[reward_name](device) for reward_name in score_dict}

    skip_set = set(skip_3d_rewards) if skip_3d_rewards is not None else {REWARD_3D}

    def _fn(images, prompts, metadata, ref_images=None, only_strict=True):
        del ref_images, only_strict

        num_items = len(prompts) if prompts is not None else len(images)
        total_scores = np.zeros(num_items, dtype=np.float32)
        results: dict[str, Any] = {}
        merged_metadata: dict[str, Any] = {}

        if isinstance(metadata, list) and len(metadata) == num_items:
            dynamic_flags = [
                bool(item.get("is_dynamic", False)) if isinstance(item, dict) else False
                for item in metadata
            ]
        elif isinstance(metadata, dict):
            dynamic_flags = [bool(metadata.get("is_dynamic", False))] * num_items
        else:
            dynamic_flags = [False] * num_items

        for reward_name, weight in score_dict.items():
            if reward_name in skip_set:
                active_indices = [i for i, is_dyn in enumerate(dynamic_flags) if not is_dyn]
            else:
                active_indices = list(range(num_items))

            if not active_indices:
                continue

            if len(active_indices) == num_items:
                reward_scores, reward_metadata = reward_fns[reward_name](images, prompts, metadata)
                reward_scores_arr = np.asarray(reward_scores, dtype=np.float32)
                total_scores += float(weight) * reward_scores_arr
                results[reward_name] = reward_scores_arr.tolist()
                if reward_metadata:
                    merged_metadata.update(reward_metadata)
            else:
                # Per-item dynamic masking: score only non-dynamic items and zero-fill dynamic items.
                sub_images = _slice_items(images, active_indices)
                sub_prompts = [prompts[i] for i in active_indices]
                sub_metadata = (
                    [metadata[i] for i in active_indices]
                    if isinstance(metadata, list)
                    else metadata
                )
                sub_scores, sub_meta = reward_fns[reward_name](sub_images, sub_prompts, sub_metadata)
                full_scores = np.zeros(num_items, dtype=np.float32)
                for idx, val in zip(active_indices, sub_scores):
                    full_scores[idx] = float(val)
                total_scores += float(weight) * full_scores
                results[reward_name] = full_scores.tolist()

                if sub_meta:
                    for key, values in sub_meta.items():
                        if isinstance(values, list) and len(values) == len(active_indices):
                            default_val: Any = "" if values and isinstance(values[0], str) else 0.0
                            full_vals = [default_val] * num_items
                            for idx, val in zip(active_indices, values):
                                full_vals[idx] = val
                            merged_metadata[key] = full_vals
                        else:
                            merged_metadata[key] = values

        for key in (SCORE_RECONSTRUCTION, SCORE_META_VIEW, SCORE_TRAJECTORY_ALIGNMENT):
            if key in merged_metadata:
                results[key] = merged_metadata[key]
        results[REWARD_TOTAL] = total_scores.tolist()
        return results, merged_metadata

    return _fn
