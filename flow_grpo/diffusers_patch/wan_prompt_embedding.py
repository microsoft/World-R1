"""Prompt encoding utilities for Wan T5 text encoders."""

import html
import re
from typing import List, Optional, Sequence, Union

import torch

try:
    import ftfy
except ImportError:
    ftfy = None


def basic_clean(text: str) -> str:
    if ftfy is not None:
        text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prompt_clean(text: str) -> str:
    return whitespace_clean(basic_clean(text))


def _unwrap_single(obj):
    if isinstance(obj, (list, tuple)):
        if not obj:
            raise ValueError("Expected non-empty sequence for text_encoder/tokenizer.")
        return obj[0]
    return obj


def _get_t5_prompt_embeds(
    text_encoder,
    tokenizer,
    prompt: Union[str, List[str]],
    max_sequence_length: int = 226,
    num_videos_per_prompt: int = 1,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    prompt = [prompt] if isinstance(prompt, str) else list(prompt)
    prompt = [prompt_clean(item) for item in prompt]
    batch_size = len(prompt)

    enc_device = device if device is not None else getattr(text_encoder, "device", torch.device("cpu"))
    enc_dtype = dtype if dtype is not None else getattr(text_encoder, "dtype", torch.float32)

    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    text_input_ids = text_inputs.input_ids.to(enc_device)
    mask = text_inputs.attention_mask.to(enc_device)
    seq_lens = mask.gt(0).sum(dim=1).long()

    outputs = text_encoder(text_input_ids, mask)
    prompt_embeds = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
    prompt_embeds = prompt_embeds.to(dtype=enc_dtype, device=enc_device)

    padded = []
    for emb, seq_len in zip(prompt_embeds, seq_lens):
        valid = emb[: int(seq_len.item())]
        pad_len = max_sequence_length - valid.size(0)
        if pad_len > 0:
            valid = torch.cat([valid, valid.new_zeros(pad_len, valid.size(1))], dim=0)
        padded.append(valid)
    prompt_embeds = torch.stack(padded, dim=0)

    _, seq_len, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)
    return prompt_embeds


def encode_prompt(
    text_encoder,
    tokenizer,
    prompt: Optional[Union[str, Sequence[str]]],
    max_sequence_length: int = 226,
    num_videos_per_prompt: int = 1,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    prompt_embeds: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Encodes text prompts into T5 hidden states for Wan pipelines."""
    encoder = _unwrap_single(text_encoder)
    tok = _unwrap_single(tokenizer)

    target_device = device if device is not None else getattr(encoder, "device", torch.device("cpu"))
    target_dtype = dtype if dtype is not None else getattr(encoder, "dtype", torch.float32)

    if prompt_embeds is not None:
        return prompt_embeds.to(device=target_device, dtype=target_dtype)

    if prompt is None:
        raise ValueError("Either `prompt` or `prompt_embeds` must be provided.")

    return _get_t5_prompt_embeds(
        text_encoder=encoder,
        tokenizer=tok,
        prompt=prompt,
        max_sequence_length=max_sequence_length,
        num_videos_per_prompt=num_videos_per_prompt,
        device=target_device,
        dtype=target_dtype,
    )
