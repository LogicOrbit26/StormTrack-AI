"""
End-to-End Sequence-to-Trajectory Training Pipeline (HURSAT-B1 + IBTrACS)
-------------------------------------------------------------------------
1. Fetches ground-truth (LAT, LON) from NOAA IBTrACS v04r01 (North Indian basin)
   for Cyclone Gonu (SID: 2007151N14072) and merges with splits.csv on ISO_TIME.
2. Builds continuous sliding-window sequences of satellite IR frames + past track
   coordinates -> future +6h, +12h, +18h, +24h coordinates (lat, lon, wind_kt).
3. Trains SatelliteSequenceTrajectoryNet (CNN + GRU) and saves weights to
   ml_engine/models/gonu_seq_trajectory.pt.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from ml_engine.models.seq_trajectory_net import SatelliteSequenceTrajectoryNet

DATASET_DIR = ROOT_DIR / "ml_engine" / "dataset" / "processed" / "real_gonu_meteosat7"
IMAGE_DIR = DATASET_DIR / "images"
MASK_DIR = DATASET_DIR / "masks"
SPLITS_PATH = DATASET_DIR / "splits.csv"
META_PATH = DATASET_DIR / "metadata.csv"
COORDS_SPLITS_PATH = DATASET_DIR / "splits_with_coords.csv"
MODEL_SAVE_PATH = ROOT_DIR / "ml_engine" / "models" / "gonu_seq_trajectory.pt"

IBTRACS_NI_URL = (
    "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
    "v04r01/access/csv/ibtracs.NI.list.v04r01.csv"
)
GONU_SID = "2007151N14072"


# ---------------------------------------------------------------------
# 1. Merge continuous image metadata with IBTrACS (LAT, LON) coordinates
# ---------------------------------------------------------------------
def prepare_coordinates_csv() -> pd.DataFrame:
    if COORDS_SPLITS_PATH.exists():
        print(f"Loaded cached coordinates dataset: {COORDS_SPLITS_PATH}")
        return pd.read_csv(COORDS_SPLITS_PATH)

    splits = pd.read_csv(SPLITS_PATH)
    meta = pd.read_csv(META_PATH)[["image_file", "ISO_TIME"]]
    merged = splits.merge(meta, on="image_file", how="left")
    merged["ISO_TIME"] = pd.to_datetime(merged["ISO_TIME"], utc=True)

    print("Downloading NOAA IBTrACS v04r01 (North Indian Ocean) for ground-truth coordinates...")
    ib = pd.read_csv(
        IBTRACS_NI_URL,
        usecols=["SID", "ISO_TIME", "LAT", "LON"],
        skiprows=[1],  # row 1 in IBTrACS CSVs is units metadata
        low_memory=False,
    )
    gonu_track = ib[ib["SID"] == GONU_SID].copy()
    gonu_track["ISO_TIME"] = pd.to_datetime(gonu_track["ISO_TIME"], utc=True)
    gonu_track["LAT"] = pd.to_numeric(gonu_track["LAT"], errors="coerce")
    gonu_track["LON"] = pd.to_numeric(gonu_track["LON"], errors="coerce")
    gonu_track = gonu_track.dropna(subset=["LAT", "LON"]).sort_values("ISO_TIME")

    # Nearest-timestamp merge (within 30 mins) to align every 3-hourly satellite frame
    merged = merged.sort_values("ISO_TIME").reset_index(drop=True)
    final_df = pd.merge_asof(
        merged,
        gonu_track[["ISO_TIME", "LAT", "LON"]],
        on="ISO_TIME",
        direction="nearest",
        tolerance=pd.Timedelta("30min"),
    )
    final_df = final_df.dropna(subset=["LAT", "LON"]).reset_index(drop=True)
    final_df.to_csv(COORDS_SPLITS_PATH, index=False)
    print(f"Saved {len(final_df)} aligned frame-coordinate records to {COORDS_SPLITS_PATH}")
    return final_df


# ---------------------------------------------------------------------
# 2. Sliding-Window Continuous Sequence Dataset
# ---------------------------------------------------------------------
class CycloneSequenceDataset(Dataset):
    """
    Creates continuous sequences:
      Input  : T=4 consecutive 3-hourly frames [t-9h, t-6h, t-3h, t] + [LAT, LON, WIND]
      Target : K=4 future 6-hourly points   [t+6h, t+12h, t+18h, t+24h] [LAT, LON, WIND]
               (stride=2 steps of 3h = 6h intervals)
    """

    def __init__(self, df: pd.DataFrame, seq_len: int = 4, forecast_steps: int = 4, step_stride: int = 2):
        self.df = df.sort_values("ISO_TIME").reset_index(drop=True)
        self.seq_len = seq_len
        self.forecast_steps = forecast_steps
        self.step_stride = step_stride

        self.samples: list[tuple[list[int], list[int]]] = []
        total_span = seq_len + forecast_steps * step_stride
        for start in range(len(self.df) - total_span + 1):
            in_idx = list(range(start, start + seq_len))
            last_in = in_idx[-1]
            out_idx = [last_in + step_stride * k for k in range(1, forecast_steps + 1)]
            self.samples.append((in_idx, out_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def _load_frame(self, image_file: str) -> torch.Tensor:
        img = np.load(IMAGE_DIR / image_file, allow_pickle=False).astype(np.float32)
        if img.ndim == 3:
            img = img[:, :, 0]
        # Normalize brightness temperature roughly to [0, 1]
        img = np.nan_to_num(img, nan=250.0)
        img = (img - 180.0) / 130.0
        t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        t = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False)
        return t.squeeze(0)  # (1, 64, 64)

    def __getitem__(self, idx: int):
        in_idx, out_idx = self.samples[idx]

        frames = torch.stack([self._load_frame(self.df.loc[i, "image_file"]) for i in in_idx], dim=0)

        in_rows = self.df.loc[in_idx, ["LAT", "LON", "wind_speed_knots"]].to_numpy(dtype=np.float32)
        out_rows = self.df.loc[out_idx, ["LAT", "LON", "wind_speed_knots"]].to_numpy(dtype=np.float32)

        return frames, torch.from_numpy(in_rows), torch.from_numpy(out_rows)


# ---------------------------------------------------------------------
# 3. Train & Evaluate Sequence-to-Trajectory Model
# ---------------------------------------------------------------------
def train():
    df = prepare_coordinates_csv()
    full_dataset = CycloneSequenceDataset(df, seq_len=4, forecast_steps=4, step_stride=2)

    # Chronological 80/20 split (no future data leakage)
    split_pt = max(1, int(0.8 * len(full_dataset)))
    train_ds = torch.utils.data.Subset(full_dataset, range(0, split_pt))
    val_ds = torch.utils.data.Subset(full_dataset, range(split_pt, len(full_dataset)))

    print(f"Total continuous windows: {len(full_dataset)} | Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SatelliteSequenceTrajectoryNet(forecast_steps=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss()

    for epoch in range(1, 61):
        model.train()
        train_loss = 0.0
        for frames, past_coords, future_coords in train_loader:
            frames, past_coords, future_coords = (
                frames.to(device),
                past_coords.to(device),
                future_coords.to(device),
            )
            optimizer.zero_grad()
            preds = model(frames, past_coords)
            # Weight lat/lon errors higher than wind_kt so coordinate precision dominates
            coord_loss = criterion(preds[:, :, :2], future_coords[:, :, :2])
            wind_loss = 0.05 * criterion(preds[:, :, 2], future_coords[:, :, 2])
            loss = coord_loss + wind_loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(frames)

        if epoch % 15 == 0 or epoch == 1:
            model.eval()
            latlon_err = []
            with torch.no_grad():
                for frames, past_coords, future_coords in val_loader:
                    preds = model(frames.to(device), past_coords.to(device)).cpu()
                    deg_err = torch.abs(preds[:, :, :2] - future_coords[:, :, :2]).mean().item()
                    latlon_err.append(deg_err)
            val_deg = float(np.mean(latlon_err)) if latlon_err else 0.0
            print(
                f"Epoch {epoch:02d}/60 | Train Loss: {train_loss / len(train_ds):.4f} "
                f"| Val Coord MAE: {val_deg:.3f}° (~{val_deg * 111:.1f} km)"
            )

    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\nSaved trained sequence-to-trajectory model to: {MODEL_SAVE_PATH}")

    # Sample prediction printout
    model.eval()
    frames, past_coords, future_coords = full_dataset[-1]
    with torch.no_grad():
        sample_pred = model(frames.unsqueeze(0).to(device), past_coords.unsqueeze(0).to(device)).squeeze(0).cpu()
    print("\nSample 24h Coordinate Forecast (+6h, +12h, +18h, +24h):")
    for step, (pred, true) in enumerate(zip(sample_pred, future_coords), start=1):
        print(
            f"  +{step*6:02d}h | Pred: ({pred[0]:.2f}°N, {pred[1]:.2f}°E, {pred[2]:.0f} kt) "
            f"| Actual: ({true[0]:.2f}°N, {true[1]:.2f}°E, {true[2]:.0f} kt)"
        )


if __name__ == "__main__":
    train()