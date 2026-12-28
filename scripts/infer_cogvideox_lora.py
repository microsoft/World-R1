#!/usr/bin/env python3
"""CogVideoX LoRA inference script with optional World-R1 camera-aware noise wrapping."""

import argparse
import inspect
import multiprocessing as mp
import os
import re
import sys

import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video
from peft import PeftModel

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from flow_grpo.diffusers_patch.camera_trajectory_utils import (
    build_stepwise_delta_callback,
    get_camera_trajectories_for_batch,
    lowpass_latent_delta,
    prepare_latents_with_camera,
)
from flow_grpo.diffusers_patch.cogvideox_pipeline_with_logprob import prepare_cogvideox_latents


def parse_dtype(name: str) -> torch.dtype:
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def resolve_device(device_arg: str) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_devices(devices_arg: str) -> list[str]:
    if not devices_arg:
        return []
    return [item.strip() for item in devices_arg.split(",") if item.strip()]


def load_prompts(path: str) -> list[str]:
    prompts = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            prompts.append(line)
    return prompts


def slugify(text: str, max_len: int = 60) -> str:
    ascii_text = text.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", ascii_text).strip("_").lower()
    return (cleaned or "prompt")[:max_len]


def _dtype_kwarg(loader_fn, dtype: torch.dtype) -> dict:
    sig = inspect.signature(loader_fn)
    return {"dtype": dtype} if "dtype" in sig.parameters else {"torch_dtype": dtype}


def build_pipeline(
    model_id: str,
    lora_path: str,
    device: torch.device,
    dtype: torch.dtype,
    show_progress: bool,
    cpu_offload: bool,
) -> CogVideoXPipeline:
    pipe = CogVideoXPipeline.from_pretrained(
        model_id, **_dtype_kwarg(CogVideoXPipeline.from_pretrained, dtype)
    )
    pipe.set_progress_bar_config(disable=not show_progress)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    pipe.transformer.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.vae.requires_grad_(False)

    if lora_path:
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, lora_path)
        pipe.transformer.set_adapter("default")

    if device.type == "cuda" and cpu_offload:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to(device)
    pipe.transformer.eval()
    pipe.text_encoder.eval()
    pipe.vae.eval()
    return pipe


def _prepare_inference_camera_latents(pipe, prompt: str, args_dict: dict, device: torch.device, dtype: torch.dtype, generator):
    wrap_strength = float(args_dict.get("wrap_strength", 0.0))
    if not args_dict.get("use_camera_trajectory") and wrap_strength <= 0.0:
        return None, None

    effective_strength = wrap_strength if wrap_strength > 0.0 else 0.4
    trajectories, detected, _, _ = get_camera_trajectories_for_batch(
        [prompt],
        batch_size=1,
        frames_per_trajectory=args_dict["num_frames"],
        force_camera_movement=args_dict.get("force_camera_movement"),
    )
    if not detected or not detected[0]:
        return None, None

    common_kwargs = dict(
        prompt=[prompt],
        batch_size=1,
        num_channels_latents=pipe.transformer.config.in_channels,
        height=args_dict["height"],
        width=args_dict["width"],
        num_frames=args_dict["num_frames"],
        dtype=torch.float32,
        device=device,
        generator=generator,
        vae_scale_factor_temporal=pipe.vae_scale_factor_temporal,
        frames_per_trajectory=args_dict["num_frames"],
        force_camera_movement=args_dict.get("force_camera_movement"),
        noise_downspatial_mode="resize_noise",
        noise_degradation=float(args_dict.get("noise_degradation", 0.35)),
        noise_wrap_flow_scale=int(args_dict.get("noise_wrap_flow_scale", 16)),
        camera_trajectories=trajectories,
        detected_movements_batch=detected,
    )
    mode = args_dict.get("wrap_injection_mode", "stepwise_delta")
    kernel = int(args_dict.get("delta_lowpass_kernel", 9))

    if mode != "stepwise_delta":
        latents = prepare_latents_with_camera(
            **common_kwargs,
            wrap_strength=effective_strength,
            wrap_injection_mode=mode,
            delta_lowpass_kernel=kernel,
        )
        prepared, _ = prepare_cogvideox_latents(
            latents,
            in_channels=pipe.transformer.config.in_channels,
            patch_size_t=pipe.transformer.config.patch_size_t,
        )
        return prepared.to(device=device, dtype=dtype), None

    wrapped, base = prepare_latents_with_camera(**common_kwargs, return_base_latents=True)
    wrapped, _ = prepare_cogvideox_latents(
        wrapped.float(),
        in_channels=pipe.transformer.config.in_channels,
        patch_size_t=pipe.transformer.config.patch_size_t,
    )
    base, _ = prepare_cogvideox_latents(
        base.float(),
        in_channels=pipe.transformer.config.in_channels,
        patch_size_t=pipe.transformer.config.patch_size_t,
    )
    delta_low = lowpass_latent_delta(wrapped - base, kernel)
    callback = build_stepwise_delta_callback(
        delta_low=delta_low.to(device=device, dtype=dtype),
        wrap_strength=effective_strength,
        guidance_steps=int(args_dict.get("stepwise_guidance_steps", 8)),
    )
    return base.to(device=device, dtype=dtype), callback


def run_inference(device_str: str, prompt_items: list[tuple[int, str]], args_dict: dict) -> None:
    device = torch.device(device_str)
    dtype = parse_dtype(args_dict["dtype"])
    if device.type == "cpu" and dtype != torch.float32:
        print("CPU does not support fp16/bf16 well; falling back to fp32.")
        dtype = torch.float32
    if device.type == "cuda":
        torch.cuda.set_device(device)

    os.makedirs(args_dict["out_dir"], exist_ok=True)
    pipe = build_pipeline(
        args_dict["model"],
        args_dict["lora_path"],
        device,
        dtype,
        args_dict["show_progress"],
        args_dict["cpu_offload"],
    )

    for idx, prompt in prompt_items:
        print(f"[{device_str}] [{idx + 1}/{args_dict['total_prompts']}] {prompt}")
        generator = None
        if args_dict["seed"] is not None:
            generator = torch.Generator(device=device).manual_seed(args_dict["seed"] + idx)

        latents, callback = _prepare_inference_camera_latents(
            pipe, prompt, args_dict, device, dtype, generator
        )
        call_kwargs = dict(
            prompt=prompt,
            num_videos_per_prompt=1,
            height=args_dict["height"],
            width=args_dict["width"],
            num_inference_steps=args_dict["num_steps"],
            num_frames=args_dict["num_frames"],
            guidance_scale=args_dict["guidance_scale"],
            generator=generator,
        )
        if latents is not None:
            call_kwargs["latents"] = latents
        if callback is not None:
            call_kwargs["callback_on_step_end"] = callback
            call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

        with torch.no_grad():
            video = pipe(**call_kwargs).frames[0]

        slug = slugify(prompt)
        output_path = os.path.join(args_dict["out_dir"], f"{idx:04d}_{slug}.mp4")
        export_to_video(video, output_path, fps=args_dict["fps"])
        print(f"[{device_str}] Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CogVideoX LoRA inference script for World-R1.")
    parser.add_argument("--model", default="THUDM/CogVideoX1.5-5B")
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--out-dir", default="outputs/infer_cogvideox")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--device", default="")
    parser.add_argument("--devices", default="")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--show-progress", action="store_true")
    # World-R1 camera-aware noise wrapping flags
    parser.add_argument("--use-camera-trajectory", action="store_true")
    parser.add_argument("--wrap-strength", type=float, default=0.0)
    parser.add_argument(
        "--wrap-injection-mode",
        choices=["stepwise_delta", "lowpass_delta", "blend"],
        default="stepwise_delta",
    )
    parser.add_argument("--delta-lowpass-kernel", type=int, default=9)
    parser.add_argument("--stepwise-guidance-steps", type=int, default=8)
    parser.add_argument("--noise-degradation", type=float, default=0.35)
    parser.add_argument("--noise-wrap-flow-scale", type=int, default=16)
    parser.add_argument("--force-camera-movement", default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    prompts = load_prompts(args.prompt_file)
    if not prompts:
        raise ValueError("No prompts found in the prompt file.")

    devices = parse_devices(args.devices)
    prompt_items = list(enumerate(prompts))
    args_dict = vars(args)
    args_dict["total_prompts"] = len(prompts)

    if devices:
        buckets = [[] for _ in range(len(devices))]
        for idx, item in enumerate(prompt_items):
            buckets[idx % len(devices)].append(item)

        ctx = mp.get_context("spawn")
        workers = []
        for device_str, bucket in zip(devices, buckets):
            if not bucket:
                continue
            proc = ctx.Process(target=run_inference, args=(device_str, bucket, args_dict))
            proc.start()
            workers.append(proc)

        for proc in workers:
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"Worker {proc.name} failed with exit code {proc.exitcode}.")
    else:
        device = resolve_device(args.device)
        run_inference(str(device), prompt_items, args_dict)


if __name__ == "__main__":
    main()
