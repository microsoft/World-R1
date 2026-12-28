"""Exponential Moving Average (EMA) parameter wrapper."""

from collections.abc import Iterable
from typing import Optional

import torch


class EMAModuleWrapper:
    """Maintains an exponential moving average of trainable model parameters."""

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        decay: float = 0.9999,
        update_step_interval: int = 1,
        device: Optional[torch.device] = None,
    ):
        parameters = list(parameters)
        self.ema_parameters = [
            p.detach().clone().to(device=device) if device is not None else p.detach().clone()
            for p in parameters
        ]
        self.temp_stored_parameters: Optional[list[torch.Tensor]] = None
        self.decay = float(decay)
        self.update_step_interval = int(update_step_interval)
        self.device = device

    def get_current_decay(self, optimization_step: int) -> float:
        return min(
            (1 + optimization_step) / (10 + optimization_step),
            self.decay,
        )

    @torch.no_grad()
    def step(self, parameters: Iterable[torch.nn.Parameter], optimization_step: int) -> None:
        parameters = list(parameters)
        if len(parameters) != len(self.ema_parameters):
            raise ValueError(
                f"Expected {len(self.ema_parameters)} parameters for EMA step, got {len(parameters)}"
            )

        if (optimization_step + 1) % self.update_step_interval != 0:
            return

        one_minus_decay = 1.0 - self.get_current_decay(optimization_step)
        for ema_parameter, parameter in zip(self.ema_parameters, parameters, strict=True):
            if not parameter.requires_grad:
                continue
            if ema_parameter.device == parameter.device:
                ema_parameter.add_(one_minus_decay * (parameter.detach() - ema_parameter))
            else:
                parameter_copy = parameter.detach().to(
                    device=ema_parameter.device, dtype=ema_parameter.dtype
                )
                parameter_copy.sub_(ema_parameter)
                parameter_copy.mul_(one_minus_decay)
                ema_parameter.add_(parameter_copy)
                del parameter_copy

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        if device is not None:
            self.device = device
        self.ema_parameters = [
            p.to(device=self.device, dtype=dtype)
            if p.is_floating_point()
            else p.to(device=self.device)
            for p in self.ema_parameters
        ]

    @torch.no_grad()
    def copy_ema_to(
        self, parameters: Iterable[torch.nn.Parameter], store_temp: bool = True
    ) -> None:
        # Materialize iterable once so generators are not exhausted before copying.
        parameters = list(parameters)
        if store_temp:
            # Always clone() so CPU parameters are never aliased to the live tensor storage.
            self.temp_stored_parameters = [
                parameter.detach().cpu().clone() for parameter in parameters
            ]

        for ema_parameter, parameter in zip(self.ema_parameters, parameters, strict=True):
            parameter.data.copy_(ema_parameter.to(device=parameter.device, dtype=parameter.dtype))

    @torch.no_grad()
    def copy_temp_to(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        if self.temp_stored_parameters is None:
            raise RuntimeError("No temporary parameters stored. Call copy_ema_to(..., store_temp=True) first.")

        parameters = list(parameters)
        for temp_parameter, parameter in zip(self.temp_stored_parameters, parameters, strict=True):
            parameter.data.copy_(temp_parameter.to(device=parameter.device, dtype=parameter.dtype))

        self.temp_stored_parameters = None

    def load_state_dict(self, state_dict: dict) -> None:
        if "decay" in state_dict and state_dict["decay"] is not None:
            self.decay = float(state_dict["decay"])
        if "update_step_interval" in state_dict and state_dict["update_step_interval"] is not None:
            self.update_step_interval = int(state_dict["update_step_interval"])
        loaded_params = state_dict.get("ema_parameters")
        if loaded_params is not None:
            self.ema_parameters = [
                p.detach().clone().to(device=self.device) if self.device is not None else p.detach().clone()
                for p in loaded_params
            ]

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "update_step_interval": self.update_step_interval,
            "ema_parameters": [p.detach().cpu().clone() for p in self.ema_parameters],
        }
