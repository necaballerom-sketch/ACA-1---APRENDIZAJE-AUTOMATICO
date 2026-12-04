"""
Arquitectura de Red Neuronal Tabular Profunda (MLP con conexión residual,
BatchNorm, SiLU y Dropout) implementada en PyTorch para predicción de riesgo
de insatisfacción en comercio electrónico.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TabularRiskMLP(nn.Module):
    """Perceptrón Multicapa Tabular con bloque residual y regularización."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout

        self.in_block = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        self.res_act = nn.SiLU()
        self.out_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_block(x)
        h = self.res_act(h + self.res_block(h))
        return self.out_block(h).squeeze(-1)
