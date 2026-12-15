from __future__ import annotations

import torch
from torch import nn

from src.config import Config


class MLP(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        widths = [config.input_size, *config.hidden_sizes, config.K]
        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
