"""
Shared utilities for GNN-ProtoNet.

Added seed control and a lightweight result logger so every experiment
automatically dumps JSON to results/ — makes re-running ablations painless.
"""

import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from config import RESULTS_DIR, DEVICE


# ── Reproducibility ────────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Set seeds for full reproducibility across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ── Experiment logger ──────────────────────────────────────────────────────────

class ExperimentLogger:
    """
    Lightweight JSON result logger.

    Usage
    -----
    log = ExperimentLogger("loso_gat_k5")
    log.record("accuracy", 0.873)
    log.save()
    """

    def __init__(self, name: str):
        self.name = name
        self.start_time = time.time()
        self.data: dict = {
            "experiment": name,
            "timestamp": datetime.now().isoformat(),
            "device": DEVICE,
        }

    def record(self, key: str, value):
        self.data[key] = value

    def update(self, d: dict):
        self.data.update(d)

    def elapsed(self) -> float:
        return round(time.time() - self.start_time, 2)

    def save(self) -> Path:
        self.data["elapsed_seconds"] = self.elapsed()
        out_path = RESULTS_DIR / f"{self.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(out_path, "w") as f:
            json.dump(self.data, f, indent=2)
        print(f"\n[Logger] Results saved → {out_path}")
        return out_path


# ── Model helpers ──────────────────────────────────────────────────────────────

def count_parameters(model: torch.nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def move_graphs(graphs: list, device: str) -> list:
    """Move a list of PyG Data objects to device."""
    return [g.to(device) for g in graphs]


def model_summary(model: torch.nn.Module):
    n = count_parameters(model)
    print(f"  Encoder: {model.encoder_type.upper()}")
    print(f"  Trainable params: {n:,}")
    return n


# ── Pretty printing ────────────────────────────────────────────────────────────

def print_header(title: str, width: int = 60):
    print(f"\n{'='*width}")
    print(f"  {title}")
    print(f"{'='*width}")


def print_metrics(metrics: dict, k_shot: int = None, encoder: str = None):
    label = ""
    if k_shot is not None:
        label += f"K={k_shot}"
    if encoder is not None:
        label += f"  Encoder={encoder.upper()}"
    if label:
        print(f"  [{label}]")

    for key in ["accuracy", "sensitivity", "specificity", "f1_score", "auc_roc"]:
        if key in metrics:
            print(f"  {key:<20}: {metrics[key]:.4f}")
