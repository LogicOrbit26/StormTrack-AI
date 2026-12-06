from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parents[1]
COORDS_CSV = ROOT_DIR / "ml_engine" / "dataset" / "processed" / "real_gonu_meteosat7" / "splits_with_coords.csv"
IMAGE_DIR = ROOT_DIR / "ml_engine" / "dataset" / "processed" / "real_gonu_meteosat7" / "images"
MODEL_OUT = ROOT_DIR / "ml_engine" / "models" / "gonu_stage_cnn.pt"

STAGES = ["Formation", "Developing", "Intensifying", "Mature", "Weakening"]


def wind_kt_to_stage_idx(wind_kt: float, peak_passed: bool) -> int:
    wind_kmh = wind_kt * 1.852
    if peak_passed and wind_kmh < 150:
        return 4  # Weakening
    if wind_kmh < 62:
        return 0  # Formation
    if wind_kmh < 89:
        return 1  # Developing
    if wind_kmh < 150:
        return 2  # Intensifying
    return 3      # Mature


class CycloneStageCNN(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_dataset() -> tuple[torch.Tensor, torch.Tensor]:
    df = pd.read_csv(COORDS_CSV).sort_values("ISO_TIME").reset_index(drop=True)
    peak_idx = int(df["wind_speed_knots"].idxmax())

    xs, ys = [], []
    for i, row in df.iterrows():
        arr = np.load(IMAGE_DIR / row["image_file"], allow_pickle=False).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        arr = np.nan_to_num(arr, nan=250.0)
        # Normalize brightness temperature / intensity to [0, 1]
        arr = np.clip((310.0 - arr) / 130.0, 0.0, 1.0)
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        t = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False).squeeze(0)
        xs.append(t)
        ys.append(wind_kt_to_stage_idx(float(row["wind_speed_knots"]), i > peak_idx))

    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def train():
    torch.manual_seed(42)
    X, y = load_dataset()
    loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True, num_workers=0)

    model = CycloneStageCNN(num_classes=len(STAGES))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, 31):
        total_loss, correct = 0.0, 0
        for bx, by in loader:
            # Random 90-degree rotations for storm rotational invariance
            k = int(torch.randint(0, 4, (1,)).item())
            bx_aug = torch.rot90(bx, k, dims=(2, 3))
            optimizer.zero_grad()
            logits = model(bx_aug)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
            correct += (logits.argmax(dim=1) == by).sum().item()
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/30 | Loss: {total_loss / len(X):.4f} | Acc: {correct / len(X) * 100:.1f}%")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_OUT)
    print(f"Saved trained PyTorch CNN classifier to {MODEL_OUT}")


if __name__ == "__main__":
    train()