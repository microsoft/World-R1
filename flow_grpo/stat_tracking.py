"""Per-prompt reward statistics and group-relative advantage computation."""

from typing import Sequence, Tuple

import numpy as np


class PerPromptStatTracker:
    """Tracks per-prompt rewards within an epoch and computes group-normalized advantages."""

    def __init__(self, global_std: bool = False):
        self.global_std = bool(global_std)
        self.stats: dict[str, list[float]] = {}
        self.history_prompts: set[str] = set()

    def update(
        self,
        prompts: Sequence[str],
        rewards: Sequence[float],
        type: str = "grpo",
    ) -> np.ndarray:
        prompts_list = [str(p) for p in prompts]
        rewards_arr = np.asarray(rewards, dtype=np.float64)
        if len(prompts_list) != len(rewards_arr):
            raise ValueError(
                f"prompts ({len(prompts_list)}) and rewards ({len(rewards_arr)}) must have equal length."
            )
        if len(prompts_list) == 0:
            return np.empty(0, dtype=np.float64)

        prompts_arr = np.asarray(prompts_list, dtype=object)
        unique_prompts = list(dict.fromkeys(prompts_list))
        advantages = np.zeros_like(rewards_arr, dtype=np.float64)

        for prompt in unique_prompts:
            mask = prompts_arr == prompt
            prompt_rewards = rewards_arr[mask]
            if prompt not in self.stats:
                self.stats[prompt] = []
            # Keep stats as plain lists so repeated update() calls never fail.
            self.stats[prompt].extend(prompt_rewards.tolist())
            self.history_prompts.add(prompt)

        global_std_val = (
            float(np.std(rewards_arr)) + 1e-4 if self.global_std else None
        )

        for prompt in unique_prompts:
            mask = prompts_arr == prompt
            prompt_rewards = rewards_arr[mask]
            history_arr = np.asarray(self.stats[prompt], dtype=np.float64)
            mean = float(np.mean(history_arr))
            std = (
                global_std_val
                if self.global_std
                else float(np.std(history_arr)) + 1e-4
            )

            if type == "grpo":
                advantages[mask] = (prompt_rewards - mean) / std
            elif type == "rwr":
                advantages[mask] = prompt_rewards
            elif type == "sft":
                max_reward = np.max(prompt_rewards)
                advantages[mask] = (prompt_rewards == max_reward).astype(np.float64)
            elif type == "dpo":
                result = np.zeros_like(prompt_rewards, dtype=np.float64)
                if len(prompt_rewards) >= 2:
                    max_idx = int(np.argmax(prompt_rewards))
                    min_idx = int(np.argmin(prompt_rewards))
                    if max_idx == min_idx:
                        min_idx = 0
                        max_idx = 1
                    result[max_idx] = 1.0
                    result[min_idx] = -1.0
                advantages[mask] = result
            else:
                raise ValueError(
                    f"Unsupported advantage type {type!r}. Expected one of 'grpo', 'rwr', 'sft', 'dpo'."
                )

        return advantages

    def get_stats(self) -> Tuple[float, int]:
        avg_group_size = (
            sum(len(v) for v in self.stats.values()) / len(self.stats)
            if self.stats
            else 0.0
        )
        return avg_group_size, len(self.history_prompts)

    def clear(self) -> None:
        self.stats = {}
