# GNN-ProtoNet: EEG-based Parkinson's Disease Detection

Implementation of a graph neural network pipeline for early Parkinson's Disease (PD) detection from resting-state EEG, built during my research internship at Delhi Technological University under Prof. Rohan Pillai.

The pipeline follows the preprocessing design from Qiu et al. (2024) — the same paper I reproduced as part of my internship — but replaces the CNN-based encoder with a Graph Attention Network (GAT) that models EEG electrodes as nodes in a functional connectivity graph.

---

## Why GNNs for EEG?

Standard CNNs treat EEG channels as independent or spatially local. But EEG is inherently relational — what matters clinically in PD is the *synchronisation pattern* between brain regions, not just power in individual channels.

Representing the 32 electrodes as a graph (nodes = electrodes, edges = Phase Locking Value connectivity) lets the model learn which inter-regional connections discriminate PD from healthy controls, and the GAT attention weights make those connections interpretable.

## Architecture

```
Raw EEG  (3 datasets, 230 subjects)
    │
    ▼
Preprocessing  (bandpass 0.5-50 Hz · notch · ICA · 32-ch harmonisation · 1s epochs)
    │
    ▼
Node Features  (13-dim per electrode: PSD[5] + time-domain[4] + Hjorth[3] + SampEn[1])
    │
    ▼
Graph Construction  (PLV connectivity · top-k=8 sparsification)
    │
    ▼
GAT Encoder  (3 layers · multi-head attention · mean+max readout → 128-dim embedding)
    │
    ▼
Prototypical Classifier  (support prototypes · subject calibration · Euclidean distance)
    │
    ▼
PD / HC prediction
```

## Datasets

All three datasets are publicly available on [OpenNeuro](https://openneuro.org):

| Dataset | ID | Subjects | Sampling Rate |
|---|---|---|---|
| UC San Diego | [ds003490](https://openneuro.org/datasets/ds003490) | 25 PD + 25 HC | 512 Hz |
| UNM | [ds002778](https://openneuro.org/datasets/ds002778) | ~16 PD + 15 HC | 500 Hz |
| Iowa | [ds004584](https://openneuro.org/datasets/ds004584) | 100 PD + 49 HC | 500 Hz |

## Quick Start

```bash
git clone https://github.com/Rudy0169/GNN-ProtoNet-Parkinsons-EEG.git
cd GNN-ProtoNet-Parkinsons-EEG
pip install -r requirements.txt
```

**Smoke test (no data download needed):**
```bash
python src/main.py --n_subjects 8 --k_shot 5 --n_epochs 3
```

**Full LOSO on real data:**
```bash
python src/download_data.py --dataset all
python src/main.py --real --k_shot 5
```

**Cross-dataset generalisation:**
```bash
python src/main.py --real --cross-dataset --k_shot 5
```

**Full ablation (GAT vs GCN, calibration on/off, K-shots 1/5/10/20):**
```bash
python src/main.py --real --ablation
```

## Project Structure

```
GNN-ProtoNet-Parkinsons-EEG/
├── src/
│   ├── config.py           # All hyperparameters and paths
│   ├── utils.py            # Seed control, experiment logger, helpers
│   ├── dataset.py          # Subject dataclass, real + synthetic data loading
│   ├── download_data.py    # OpenNeuro dataset downloader
│   ├── preprocessing.py    # Resample · bandpass · notch · ICA · channel harmonisation
│   ├── features.py         # Node features (PSD, Hjorth, entropy) + PLV connectivity
│   ├── graph_builder.py    # PyG graph construction with top-k sparsification
│   ├── train.py            # Episodic few-shot training loop
│   ├── evaluate.py         # LOSO + cross-dataset evaluation protocols
│   ├── visualize.py        # Attention heatmaps, t-SNE, prototype distances
│   ├── main.py             # CLI pipeline runner
│   └── models/
│       ├── gat_encoder.py  # 3-layer GAT with dual mean+max readout
│       ├── gcn_encoder.py  # GCN ablation baseline
│       └── proto_net.py    # Encoder-agnostic prototypical classifier
├── data/
│   ├── raw/                # Downloaded datasets (git-ignored)
│   └── processed/          # Cached features (git-ignored)
├── results/                # JSON experiment logs (git-ignored)
├── requirements.txt
└── setup.sh
```

## Implementation Notes

**Config centralisation** — all hyperparameters live in `config.py`. Ablations are one line changes, no hunting through files.

**Experiment logger** (`utils.ExperimentLogger`) — every run dumps a timestamped JSON to `results/` automatically, so nothing is lost between sessions.

**Synthetic data mode** — `--n_subjects N` generates plausible EEG with label-dependent frequency profiles (elevated delta/theta for PD) so you can verify the full pipeline runs without downloading 30 GB of data first.

**Backwards-compat aliases** in `train.py` and `config.py` — kept old function/constant names available so any scripts written against the original structure still work.

## CLI Reference

```
python src/main.py [OPTIONS]

Data:
  --real                Use real OpenNeuro datasets
  --datasets UC UNM Iowa   Subset of datasets to load
  --n_subjects N        Synthetic subject count

Model:
  --encoder {gat,gcn}   Encoder type (default: gat)
  --k_shot K            Single K-shot value (default: all [1,5,10,20])
  --top_k K             Graph sparsification k (default: 8)
  --no-calibration      Disable prototype calibration

Evaluation:
  --cross-dataset       Cross-dataset generalisation
  --ablation            Full ablation study

Training:
  --n_episodes N        Episodes per epoch (default: 100)
  --n_epochs N          Epochs (default: 50)
  --skip-ica            Skip ICA for faster preprocessing

Output:
  --figures             Save publication figures
  --seed N              Random seed (default: 42)
```

## Requirements

Python 3.9+, PyTorch 2.0+, PyTorch Geometric 2.4+, MNE-Python 1.5+

```bash
pip install -r requirements.txt
```

## References

- Qiu et al. (2024) — Multiscale Convolutional Prototype Network for EEG-based PD detection (*IEEE*)
- Snell et al. (2017) — Prototypical Networks for Few-shot Learning (*NeurIPS*)
- Veličković et al. (2018) — Graph Attention Networks (*ICLR*)
- Lachaux et al. (1999) — Measuring phase synchrony in brain signals

## License

Academic research use only.
