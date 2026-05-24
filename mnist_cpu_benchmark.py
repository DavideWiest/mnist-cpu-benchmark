#!/usr/bin/env python3
"""Benchmark CPU epoch times for MLP and CNN models on augmented MNIST."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class MLP(nn.Module):
    """784 -> 512 -> 256 -> 10 multilayer perceptron."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


class CNN(nn.Module):
    """Conventional compact two-convolution MNIST classifier."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--cpu-affinity",
        help="Restrict the benchmark to CPU IDs, for example 0-15 or 0,2,4,6.",
    )
    parser.add_argument("--seed", type=int, default=20260524)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/mnist_cpu_benchmark_results.json"),
    )
    return parser.parse_args()


def parse_cpu_affinity(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", maxsplit=1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"invalid CPU range: {part}")
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(part))
    if not cpus:
        raise ValueError("CPU affinity cannot be empty")
    return cpus


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def get_data_loaders(
    data_dir: Path, batch_size: int, workers: int, seed: int
) -> tuple[DataLoader, DataLoader]:
    train_transform = transforms.Compose(
        [
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_data = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_data = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=test_transform
    )
    generator = torch.Generator().manual_seed(seed)
    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": False,
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_data, shuffle=True, generator=generator, **common
    )
    test_loader = DataLoader(test_data, shuffle=False, **common)
    return train_loader, test_loader


def evaluate(
    model: nn.Module, data_loader: DataLoader, criterion: nn.Module
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    with torch.inference_mode():
        for images, targets in data_loader:
            logits = model(images)
            total_loss += criterion(logits, targets).item() * images.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            seen += images.size(0)
    return total_loss / seen, 100.0 * correct / seen


def run_model(
    name: str,
    model_factory: Callable[[], nn.Module],
    epochs: int,
    data_dir: Path,
    batch_size: int,
    workers: int,
    seed: int,
) -> dict[str, object]:
    seed_all(seed)
    model = model_factory()
    train_loader, test_loader = get_data_loaders(
        data_dir=data_dir, batch_size=batch_size, workers=workers, seed=seed
    )
    model = model.to("cpu")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    epoch_results: list[dict[str, float | int]] = []

    print(f"\n{name}: {sum(p.numel() for p in model.parameters()):,} parameters")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        seen = 0
        train_start = time.perf_counter()
        for images, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            seen += images.size(0)
        train_seconds = time.perf_counter() - train_start

        eval_start = time.perf_counter()
        test_loss, test_accuracy = evaluate(model, test_loader, criterion)
        eval_seconds = time.perf_counter() - eval_start
        result = {
            "epoch": epoch,
            "train_seconds": train_seconds,
            "eval_seconds": eval_seconds,
            "total_seconds": train_seconds + eval_seconds,
            "train_loss": total_loss / seen,
            "train_accuracy": 100.0 * correct / seen,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
        }
        epoch_results.append(result)
        print(
            f"  epoch {epoch:02d}: train {train_seconds:7.3f}s | "
            f"eval {eval_seconds:6.3f}s | total {train_seconds + eval_seconds:7.3f}s | "
            f"test acc {test_accuracy:5.2f}%"
        )

    train_times = [float(result["train_seconds"]) for result in epoch_results]
    total_times = [float(result["total_seconds"]) for result in epoch_results]
    return {
        "model": name,
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs": epoch_results,
        "summary": {
            "mean_train_seconds": mean(train_times),
            "median_train_seconds": median(train_times),
            "total_train_seconds": sum(train_times),
            "mean_epoch_with_eval_seconds": mean(total_times),
            "total_seconds_with_eval": sum(total_times),
            "final_test_accuracy": epoch_results[-1]["test_accuracy"],
        },
    }


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.cpu_affinity:
        requested_affinity = parse_cpu_affinity(args.cpu_affinity)
        available_affinity = os.sched_getaffinity(0)
        unavailable = requested_affinity - available_affinity
        if unavailable:
            unavailable_text = ",".join(str(cpu) for cpu in sorted(unavailable))
            raise ValueError(f"requested CPUs are unavailable: {unavailable_text}")
        os.sched_setaffinity(0, requested_affinity)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    seed_all(args.seed)

    active_affinity = sorted(os.sched_getaffinity(0))
    print(
        f"PyTorch {torch.__version__}; CPU threads={torch.get_num_threads()}; "
        f"affinity={','.join(str(cpu) for cpu in active_affinity)}"
    )
    print(
        "Train preprocessing: RandomAffine(degrees=10, translate=(0.05, 0.05)), "
        "ToTensor, Normalize((0.1307,), (0.3081,))"
    )
    print("Test preprocessing: ToTensor, Normalize((0.1307,), (0.3081,))")

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "system": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "cpu_threads_used_by_torch": torch.get_num_threads(),
            "cpu_affinity": active_affinity,
            "data_loader_workers": args.workers,
            "torch_version": torch.__version__,
            "torchvision_version": __import__("torchvision").__version__,
        },
        "configuration": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": "Adam(lr=0.001)",
            "loss": "CrossEntropyLoss",
            "seed": args.seed,
            "train_preprocessing": [
                "RandomAffine(degrees=10, translate=(0.05, 0.05))",
                "ToTensor()",
                "Normalize((0.1307,), (0.3081,))",
            ],
            "test_preprocessing": [
                "ToTensor()",
                "Normalize((0.1307,), (0.3081,))",
            ],
        },
        "results": [],
    }
    results["results"].append(
        run_model(
            "MLP-512-256-10",
            MLP,
            args.epochs,
            args.data_dir,
            args.batch_size,
            args.workers,
            args.seed,
        )
    )
    results["results"].append(
        run_model(
            "CNN-32-64-FC128-10",
            CNN,
            args.epochs,
            args.data_dir,
            args.batch_size,
            args.workers,
            args.seed,
        )
    )
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
    print(f"\nDetailed results written to {args.output}")


if __name__ == "__main__":
    main()
