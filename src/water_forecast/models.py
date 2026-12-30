from __future__ import annotations

import torch
from torch import nn


class TemporalAttention(nn.Module):
    """Scalar score for every daily hidden state."""

    def __init__(self, hidden_size):
        super().__init__()
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, sequence):
        weights = self.score(sequence).squeeze(-1).softmax(dim=1)
        return (weights.unsqueeze(-1) * sequence).sum(dim=1), weights


class Forecaster(nn.Module):
    """Configurable ablation family: LSTM, CNN-LSTM, CNN-LSTM-Attention."""

    def __init__(
        self,
        variant: str,
        hidden_size: int,
        cnn_filters: int,
        kernel_size: int,
        dropout: float,
        *,
        input_size: int,
    ):
        super().__init__()
        if variant not in {"lstm", "cnn_lstm", "cnn_lstm_attention"}:
            raise ValueError(f"Unsupported model variant: {variant}")
        self.variant = variant
        self.use_cnn = "cnn" in variant
        self.use_attention = "attention" in variant
        channels = cnn_filters if self.use_cnn else input_size
        self.cnn = (
            nn.Sequential(
                nn.ConstantPad1d((kernel_size - 1, 0), 0.0),
                nn.Conv1d(input_size, cnn_filters, kernel_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            if self.use_cnn
            else nn.Identity()
        )
        # A single-layer LSTM ignores its built-in dropout argument; apply it explicitly instead.
        self.lstm = nn.LSTM(channels, hidden_size, batch_first=True)
        self.sequence_dropout = nn.Dropout(dropout)
        self.attention = None
        if self.use_attention:
            self.attention = TemporalAttention(hidden_size)
        self.output = nn.Sequential(
            nn.Linear(hidden_size, 16), nn.ReLU(), nn.Linear(16, 1)
        )

    def predict_with_attention(self, x: torch.Tensor):
        if self.use_cnn:
            x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        sequence, _ = self.lstm(x)
        sequence = self.sequence_dropout(sequence)
        context, weights = (
            self.attention(sequence) if self.attention else (sequence[:, -1, :], None)
        )
        return self.output(context).squeeze(-1), weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.predict_with_attention(x)[0]
