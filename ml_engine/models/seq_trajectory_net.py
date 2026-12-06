"""
Spatio-Temporal Cyclone Trajectory Network (CNN + GRU)
------------------------------------------------------
Input:
  - frames : Tensor of shape (B, T, 1, 64, 64)  -> T consecutive satellite frames (e.g., T=4 at 3h intervals)
  - coords : Tensor of shape (B, T, 3)          -> Past [lat, lon, wind_kmh] at each frame timestamp
Output:
  - future : Tensor of shape (B, 4, 3)          -> Predicted [lat, lon, wind_kmh] for +6h, +12h, +18h, +24h
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FrameEncoderCNN(nn.Module):
    """Extracts spatial cloud-band and eye-wall features from each satellite frame."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),   # 64 -> 32
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SatelliteSequenceTrajectoryNet(nn.Module):
    """
    Fuses sequential satellite imagery with past track kinematics to predict
    future +6h, +12h, +18h, +24h coordinates (lat, lon) and wind speed.
    """

    def __init__(self, forecast_steps: int = 4, cnn_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.forecast_steps = forecast_steps
        self.cnn = FrameEncoderCNN(out_dim=cnn_dim)
        self.gru = nn.GRU(
            input_size=cnn_dim + 3,  # CNN embedding + [lat, lon, wind_kmh]
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        # Predicts delta offsets [d_lat, d_lon, d_wind] relative to the last observed point
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, forecast_steps * 3),
        )

    def forward(self, frames: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = frames.shape
        img_feats = self.cnn(frames.view(b * t, c, h, w)).view(b, t, -1)
        seq_in = torch.cat([img_feats, coords], dim=-1)  # (B, T, cnn_dim + 3)
        _, h_n = self.gru(seq_in)
        deltas = self.head(h_n[-1]).view(b, self.forecast_steps, 3)

        # Anchor predictions to the last observed [lat, lon, wind_kmh]
        last_obs = coords[:, -1:, :]  # (B, 1, 3)
        return last_obs + deltas