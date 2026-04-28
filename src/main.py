"""
GNN-ProtoNet — Main Pipeline Runner
====================================
Parkinson's Disease detection from EEG using Graph Attention Networks
and prototypical few-shot learning.

Based on the MCPNet preprocessing pipeline (Qiu et al., 2024) with a
GNN encoder substituting the original CNN, tested on three public OpenNeuro
EEG datasets (UC San Diego ds003490, UNM ds002778, Iowa ds004584).

Quick start
-----------
# Smoke test with synthetic data (no download needed)
python main.py --n_subjects 8 --k_shot 5 --n_epochs 3

# Full LOSO on real data
python main.py --real --k_shot 5

# Cross-dataset generalisation
python main.py --real --cross-dataset --k_shot 5

# Ablation: GAT vs GCN, calibration on/off
python main.py --real --ablation
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from config import (
    DEVICE, ENCODER_TYPE, K_SHOTS,
    N_EPOCHS, N_TRAIN_EPISODES,
)
from dataset import generate_synthetic_subjects, load_all_datasets
from evaluate import cross_dataset_evaluation, loso_evaluation
from graph_builder import build_graphs_all
from features import extract_features_all
from preprocessing import preprocess_all
from utils import ExperimentLogger, model_summary, print_header, set_seed
from models.proto_net import GNNProtoNet


def parse_args():
    p = argparse.ArgumentParser(
        description="GNN-ProtoNet: EEG-based Parkinson's Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Data
    data = p.add_argument_group("Data")
    data.add_argument("--real", action="store_true",
                      help="Use real OpenNeuro datasets (requires download)")
    data.add_argument("--datasets", nargs="+", default=["UC", "UNM", "Iowa"],
                      choices=["UC", "UNM", "Iowa"],
                      help="Which datasets to load (default: all three)")
    data.add_argument("--n_subjects", type=int, default=10,
                      help="Synthetic subject count (ignored with --real)")

    # Model
    model = p.add_argument_group("Model")
    model.add_argument("--encoder", type=str, default=ENCODER_TYPE,
                       choices=["gat", "gcn"], help="GNN encoder type")
    model.add_argument("--k_shot", type=int, default=None,
                       help="Single K-shot value (default: runs all [1,5,10,20])")
    model.add_argument("--top_k", type=int, default=8,
                       help="Graph sparsification top-k")
    model.add_argument("--no-calibration", action="store_true",
                       help="Disable prototype calibration")

    # Evaluation
    ev = p.add_argument_group("Evaluation")
    ev.add_argument("--cross-dataset", action="store_true",
                    help="Run cross-dataset generalisation")
    ev.add_argument("--ablation", action="store_true",
                    help="Run full ablation study (GAT vs GCN, cal on/off, K-shots)")

    # Training
    tr = p.add_argument_group("Training")
    tr.add_argument("--n_episodes", type=int, default=N_TRAIN_EPISODES)
    tr.add_argument("--n_epochs", type=int, default=N_EPOCHS)
    tr.add_argument("--skip-ica", action="store_true",
                    help="Skip ICA (faster preprocessing)")

    # Output
    out = p.add_argument_group("Output")
    out.add_argument("--figures", action="store_true",
                     help="Generate publication figures")
    out.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def run_pipeline(subjects, args, k_shot, encoder_type, calibrate=True):
    """Run LOSO (and optionally cross-dataset) for one configuration."""
    log = ExperimentLogger(f"loso_{encoder_type}_k{k_shot}")

    print_header(f"LOSO | encoder={encoder_type.upper()} | K={k_shot} | cal={calibrate}")

    # Summarise model
    dummy = GNNProtoNet(encoder_type=encoder_type).to(DEVICE)
    n_params = model_summary(dummy)
    del dummy

    metrics = loso_evaluation(
        subjects,
        k_shot=k_shot,
        calibrate=calibrate,
        encoder_type=encoder_type,
        n_episodes=args.n_episodes,
        n_epochs=args.n_epochs,
    )
    log.update(metrics)
    log.record("encoder", encoder_type)
    log.record("k_shot", k_shot)
    log.record("calibration", calibrate)
    log.record("n_params", n_params)
    log.save()

    if args.cross_dataset:
        cd_metrics = cross_dataset_evaluation(
            subjects,
            k_shot=k_shot,
            calibrate=calibrate,
            encoder_type=encoder_type,
            n_episodes=args.n_episodes,
            n_epochs=args.n_epochs,
        )
        cd_log = ExperimentLogger(f"cross_dataset_{encoder_type}_k{k_shot}")
        cd_log.update(cd_metrics)
        cd_log.save()

    if args.figures:
        try:
            from visualize import plot_results
            plot_results(metrics, encoder_type=encoder_type, k_shot=k_shot)
        except Exception as e:
            print(f"[WARN] Figure generation failed: {e}")

    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)

    print_header(f"GNN-ProtoNet — Parkinson's EEG Detection")
    print(f"  Device: {DEVICE}")
    print(f"  Encoder: {args.encoder.upper()}")
    print(f"  Seed: {args.seed}")

    # ── Load data ──────────────────────────────────────────────────────────────
    if args.real:
        print_header("Loading Real Datasets")
        subjects = load_all_datasets(args.datasets)
        if not subjects:
            print("[ERROR] No subjects loaded. Run download_data.py first.")
            sys.exit(1)
    else:
        print_header("Generating Synthetic Data")
        subjects = generate_synthetic_subjects(
            n_subjects=args.n_subjects, seed=args.seed
        )

    # ── Preprocess ─────────────────────────────────────────────────────────────
    subjects = preprocess_all(subjects, skip_ica=args.skip_ica)
    if not subjects:
        print("[ERROR] All subjects failed preprocessing.")
        sys.exit(1)

    # ── Feature extraction ─────────────────────────────────────────────────────
    subjects = extract_features_all(subjects)

    # ── Graph construction ─────────────────────────────────────────────────────
    subjects = build_graphs_all(subjects, k=args.top_k)

    # Filter subjects with no graphs
    subjects = [s for s in subjects if s.graphs]
    print(f"\nSubjects with graphs: {len(subjects)}")

    # ── Ablation study ─────────────────────────────────────────────────────────
    if args.ablation:
        print_header("ABLATION STUDY")
        ablation_results = []
        for enc in ["gat", "gcn"]:
            for cal in [True, False]:
                for k in K_SHOTS:
                    res = run_pipeline(subjects, args, k, enc, calibrate=cal)
                    ablation_results.append({
                        "encoder": enc, "calibration": cal, "k_shot": k,
                        "accuracy": res.get("accuracy", 0),
                        "auc_roc":  res.get("auc_roc", 0),
                    })
        # Summary table
        print_header("ABLATION SUMMARY")
        print(f"  {'Encoder':<8} {'Cal':<6} {'K':<4} {'Accuracy':<12} {'AUC-ROC'}")
        print(f"  {'-'*50}")
        for r in ablation_results:
            print(f"  {r['encoder'].upper():<8} {str(r['calibration']):<6} "
                  f"{r['k_shot']:<4} {r['accuracy']:.4f}       {r['auc_roc']:.4f}")
        return

    # ── Standard run ───────────────────────────────────────────────────────────
    k_list = [args.k_shot] if args.k_shot else K_SHOTS
    calibrate = not args.no_calibration

    for k in k_list:
        run_pipeline(subjects, args, k, args.encoder, calibrate=calibrate)


if __name__ == "__main__":
    main()
