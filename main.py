"""CUDA対応のPyTorchサンプルアプリ。

単純な正弦波回帰問題をMLPで学習し、CUDA環境があればGPU上で実行する。
"""

from __future__ import annotations

import math
import time
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim


def create_dataset(num_samples: int = 2048) -> Tuple[torch.Tensor, torch.Tensor]:
    """単純な回帰問題用のデータセットを生成する。"""
    x = torch.linspace(0, 2 * math.pi, num_samples).unsqueeze(1)
    y = torch.sin(x)
    return x, y


class SimpleRegressor(nn.Module):
    """Sine波を近似するための小さなMLP。"""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train(model: nn.Module, device: torch.device, epochs: int = 200) -> None:
    """モデルを学習する。"""
    x_cpu, y_cpu = create_dataset()
    x = x_cpu.to(device)
    y = y_cpu.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0 or epoch == 1:
            elapsed = time.perf_counter() - start
            print(f"[{epoch:04d}/{epochs}] loss={loss.item():.6f} elapsed={elapsed:6.2f}s")


def main() -> None:
    """エントリーポイント。CUDAの利用可否を確認しつつ学習を実行。"""
    if torch.cuda.is_available():
        device_idx = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_idx)
        print(f"CUDAが利用可能: デバイス {device_idx} - {device_name}")
        device = torch.device("cuda")
    else:
        print("CUDAが利用できません。CPUで実行します。")
        device = torch.device("cpu")

    print(f"PyTorch バージョン: {torch.__version__}")
    print(f"使用デバイス: {device}")

    model = SimpleRegressor().to(device)
    train(model, device)

    with torch.no_grad():
        sample = torch.tensor([[math.pi / 2]], device=device)
        pred = model(sample).cpu().item()
        print(f"sin(pi/2) の推論結果: {pred:.4f}")


if __name__ == "__main__":
    main()

