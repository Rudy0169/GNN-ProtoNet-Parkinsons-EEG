"""
Data loading and subject management for GNN-ProtoNet.

Supports:
- Real OpenNeuro datasets (UC San Diego, UNM, Iowa)
- Synthetic data generation for quick pipeline testing
"""

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import mne
import numpy as np

from config import (
    CANONICAL_CHANNELS, DATA_RAW, DATASETS,
    N_ELECTRODES, TARGET_SFREQ, EPOCH_DURATION,
)


# ── Subject dataclass ──────────────────────────────────────────────────────────

@dataclass
class Subject:
    """
    Container for one participant's data at every pipeline stage.

    Fields are populated progressively:
      raw          → loaded from disk
      epochs       → after preprocessing
      node_features → after feature extraction  (n_epochs, n_ch, 13)
      plv_matrix   → after feature extraction   (n_epochs, n_ch, n_ch)
      graphs       → after graph construction   list[PyG Data]
    """
    subject_id:    str
    dataset:       str          # 'UC' | 'UNM' | 'Iowa'
    label:         int          # 1 = PD, 0 = HC
    raw:           Optional[mne.io.BaseRaw] = field(default=None, repr=False)
    epochs:        Optional[mne.Epochs]     = field(default=None, repr=False)
    node_features: Optional[np.ndarray]    = field(default=None, repr=False)
    plv_matrix:    Optional[np.ndarray]    = field(default=None, repr=False)
    graphs:        Optional[list]          = field(default=None, repr=False)

    def __repr__(self):
        status = []
        if self.raw is not None:          status.append("raw")
        if self.epochs is not None:       status.append("epochs")
        if self.node_features is not None:status.append("features")
        if self.graphs is not None:       status.append(f"graphs×{len(self.graphs)}")
        label_str = "PD" if self.label == 1 else "HC"
        return (f"Subject({self.subject_id}, {self.dataset}, "
                f"{label_str}, [{' → '.join(status) or 'empty'}])")


# ── Real data loading ──────────────────────────────────────────────────────────

def _find_eeg_file(subject_dir: Path) -> Optional[Path]:
    """Search for an EEG file in a BIDS subject directory."""
    for ext in [".set", ".edf", ".bdf", ".fif", ".vhdr", ".cnt"]:
        hits = list(subject_dir.rglob(f"*eeg*{ext}")) + list(subject_dir.rglob(f"*{ext}"))
        if hits:
            # Prefer eeg/ sub-folder files
            eeg_hits = [h for h in hits if "eeg" in str(h)]
            return eeg_hits[0] if eeg_hits else hits[0]
    return None


def _load_raw_file(filepath: Path) -> Optional[mne.io.BaseRaw]:
    """Load a raw EEG file, returning None on failure."""
    ext = filepath.suffix.lower()
    try:
        loaders = {
            ".set":  lambda p: mne.io.read_raw_eeglab(p, preload=True, verbose=False),
            ".edf":  lambda p: mne.io.read_raw_edf(p, preload=True, verbose=False),
            ".bdf":  lambda p: mne.io.read_raw_bdf(p, preload=True, verbose=False),
            ".fif":  lambda p: mne.io.read_raw_fif(p, preload=True, verbose=False),
            ".vhdr": lambda p: mne.io.read_raw_brainvision(p, preload=True, verbose=False),
            ".cnt":  lambda p: mne.io.read_raw_cnt(p, preload=True, verbose=False),
        }
        if ext not in loaders:
            return None
        raw = loaders[ext](filepath)
        raw.pick_types(eeg=True, verbose=False)
        return raw
    except Exception as exc:
        print(f"      [load error] {filepath.name}: {exc}")
        return None


def load_dataset(dataset_name: str, pd_label: int = 1) -> list:
    """
    Load all subjects for one OpenNeuro dataset.

    Expected BIDS layout:
        data/raw/<dataset_name>/sub-<id>/eeg/*.<ext>

    PD subjects: directories containing 'pd' (case-insensitive)
    HC subjects: directories containing 'hc' or 'control'

    Returns
    -------
    subjects : list[Subject]  — only those with successfully loaded raw data
    """
    ds_dir = DATA_RAW / dataset_name
    if not ds_dir.exists():
        print(f"  [WARN] Dataset directory not found: {ds_dir}")
        return []

    subjects = []
    sub_dirs = sorted(d for d in ds_dir.iterdir() if d.is_dir() and d.name.startswith("sub-"))

    for sub_dir in sub_dirs:
        name_lower = sub_dir.name.lower()
        if "pd" in name_lower:
            label = 1
        elif "hc" in name_lower or "control" in name_lower:
            label = 0
        else:
            # Try to infer from group file if present
            label = -1
            tsv = ds_dir / "participants.tsv"
            if tsv.exists():
                import csv
                with open(tsv) as f:
                    reader = csv.DictReader(f, delimiter="\t")
                    for row in reader:
                        if sub_dir.name in row.get("participant_id", ""):
                            grp = row.get("group", row.get("Group", "")).lower()
                            label = 1 if "pd" in grp else (0 if "hc" in grp or "control" in grp else -1)
                            break
            if label == -1:
                print(f"  [SKIP] Cannot determine label for {sub_dir.name}")
                continue

        eeg_file = _find_eeg_file(sub_dir)
        if eeg_file is None:
            print(f"  [SKIP] No EEG file found in {sub_dir.name}")
            continue

        raw = _load_raw_file(eeg_file)
        if raw is None:
            continue

        subj = Subject(
            subject_id=sub_dir.name,
            dataset=dataset_name,
            label=label,
            raw=raw,
        )
        subjects.append(subj)
        print(f"  Loaded {subj.subject_id} ({'PD' if label else 'HC'}) — "
              f"{raw.info['sfreq']} Hz, {len(raw.ch_names)} ch")

    print(f"  {dataset_name}: {len(subjects)} subjects loaded "
          f"({sum(1 for s in subjects if s.label==1)} PD, "
          f"{sum(1 for s in subjects if s.label==0)} HC)")
    return subjects


def load_all_datasets(dataset_names=None) -> list:
    """Load subjects from multiple datasets."""
    if dataset_names is None:
        dataset_names = list(DATASETS.keys())

    all_subjects = []
    for name in dataset_names:
        print(f"\nLoading {name}...")
        subjects = load_dataset(name)
        all_subjects.extend(subjects)

    pd_count = sum(1 for s in all_subjects if s.label == 1)
    hc_count = sum(1 for s in all_subjects if s.label == 0)
    print(f"\nTotal: {len(all_subjects)} subjects "
          f"({pd_count} PD, {hc_count} HC)")
    return all_subjects


# ── Synthetic data ─────────────────────────────────────────────────────────────

def _synthetic_raw(n_channels: int, sfreq: float, duration: float,
                   label: int) -> mne.io.RawArray:
    """
    Generate plausible synthetic EEG.

    PD signals have elevated delta/theta band power (simplified biomarker).
    """
    n_times = int(sfreq * duration)
    t = np.linspace(0, duration, n_times)

    data = np.zeros((n_channels, n_times))
    rng = np.random.RandomState(abs(hash(str(label) + str(n_channels))) % (2**32))

    for ch in range(n_channels):
        # White noise baseline
        sig = rng.randn(n_times) * 10e-6

        # Oscillatory components — PD has more slow-wave activity
        if label == 1:  # PD: more delta (2 Hz) + theta (6 Hz)
            sig += rng.randn() * 15e-6 * np.sin(2 * np.pi * 2.0 * t)
            sig += rng.randn() * 10e-6 * np.sin(2 * np.pi * 6.0 * t)
            sig += rng.randn() *  5e-6 * np.sin(2 * np.pi * 10.0 * t)
        else:           # HC: more alpha (10 Hz) + beta (20 Hz)
            sig += rng.randn() *  5e-6 * np.sin(2 * np.pi * 2.0 * t)
            sig += rng.randn() * 15e-6 * np.sin(2 * np.pi * 10.0 * t)
            sig += rng.randn() * 10e-6 * np.sin(2 * np.pi * 20.0 * t)

        data[ch] = sig

    ch_names = CANONICAL_CHANNELS[:n_channels]
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg", verbose=False)
    return mne.io.RawArray(data, info, verbose=False)


def generate_synthetic_subjects(
    n_subjects: int = 10,
    n_channels: int = N_ELECTRODES,
    sfreq: float = TARGET_SFREQ,
    duration: float = 30.0,
    seed: int = 42,
) -> list:
    """
    Generate synthetic subjects for pipeline smoke-testing.

    Parameters
    ----------
    n_subjects : int — total subjects (split 50/50 PD/HC)
    n_channels : int — electrodes (default: 32)
    sfreq      : float — sampling rate
    duration   : float — seconds of EEG per subject
    seed       : int

    Returns
    -------
    subjects : list[Subject]
    """
    rng = random.Random(seed)
    subjects = []

    for i in range(n_subjects):
        label = i % 2      # alternating PD / HC
        label_str = "pd" if label else "hc"
        sid = f"syn-{label_str}-{i+1:02d}"

        raw = _synthetic_raw(n_channels, sfreq, duration, label)
        subj = Subject(
            subject_id=sid,
            dataset="Synthetic",
            label=label,
            raw=raw,
        )
        subjects.append(subj)

    pd_n = sum(1 for s in subjects if s.label == 1)
    hc_n = sum(1 for s in subjects if s.label == 0)
    print(f"Generated {n_subjects} synthetic subjects ({pd_n} PD, {hc_n} HC)")
    return subjects
