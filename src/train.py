"""
Episodic Few-Shot Training for GNN-ProtoNet.

Each training episode samples K support + N query graphs per class,
computes prototypical loss, and backpropagates.
"""

import random

import numpy as np
import torch
import torch.nn.functional as F

from config import (
    DEVICE, EMBED_DIM, ENCODER_TYPE,
    GRAD_CLIP_NORM, LR, LR_GAMMA, LR_STEP,
    N_EPOCHS, N_QUERY_PER_CLASS, N_TRAIN_EPISODES,
)
from models.proto_net import GNNProtoNet
from utils import move_graphs, print_header


# ── Episode builder ────────────────────────────────────────────────────────────

def _pool_graphs(subjects: list, label: int) -> list:
    """Collect all graphs for subjects with a given label."""
    return [g for s in subjects if s.label == label for g in (s.graphs or [])]


def sample_episode(subjects: list, k_shot: int,
                   n_query: int = N_QUERY_PER_CLASS):
    """
    Sample one 2-way K-shot episode.

    Returns
    -------
    support_graphs, support_labels, query_graphs, query_labels
    """
    pd_pool = _pool_graphs(subjects, label=1)
    hc_pool = _pool_graphs(subjects, label=0)

    need = k_shot + n_query
    if len(pd_pool) < 1 or len(hc_pool) < 1:
        raise ValueError("Need at least one graph per class to build an episode")

    def draw(pool, n):
        replace = len(pool) < n
        idx = np.random.choice(len(pool), n, replace=replace)
        return [pool[i] for i in idx]

    pd_drawn = draw(pd_pool, need)
    hc_drawn = draw(hc_pool, need)

    support = hc_drawn[:k_shot] + pd_drawn[:k_shot]
    query   = hc_drawn[k_shot:k_shot + n_query] + pd_drawn[k_shot:k_shot + n_query]

    s_labels = torch.tensor([0] * k_shot + [1] * k_shot, dtype=torch.long)
    q_labels = torch.tensor([0] * n_query + [1] * n_query, dtype=torch.long)

    return support, s_labels, query, q_labels


# ── Training loop ──────────────────────────────────────────────────────────────

def train_fold(model: GNNProtoNet,
               train_subjects: list,
               k_shot: int = 5,
               n_query: int = N_QUERY_PER_CLASS,
               n_episodes: int = N_TRAIN_EPISODES,
               n_epochs: int = N_EPOCHS,
               lr: float = LR) -> tuple:
    """
    Episodic training for one LOSO fold.

    Returns
    -------
    model   : trained GNNProtoNet
    losses  : list[float] — per-epoch mean loss
    """
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimiser, step_size=LR_STEP, gamma=LR_GAMMA
    )

    model.train()
    epoch_losses = []

    for epoch in range(n_epochs):
        total_loss = 0.0
        valid_eps  = 0

        for _ in range(n_episodes):
            try:
                s_g, s_y, q_g, q_y = sample_episode(train_subjects, k_shot, n_query)
            except ValueError:
                continue

            s_g = move_graphs(s_g, DEVICE)
            q_g = move_graphs(q_g, DEVICE)
            s_y = s_y.to(DEVICE)
            q_y = q_y.to(DEVICE)

            log_probs, _ = model(s_g, s_y, q_g)
            loss = F.nll_loss(log_probs, q_y)

            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimiser.step()

            total_loss += loss.item()
            valid_eps  += 1

        scheduler.step()
        avg = total_loss / max(valid_eps, 1)
        epoch_losses.append(avg)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:>3}/{n_epochs}  loss={avg:.4f}")

    return model, epoch_losses


def new_model(encoder_type: str = ENCODER_TYPE) -> GNNProtoNet:
    """Instantiate a fresh model on DEVICE."""
    return GNNProtoNet(encoder_type=encoder_type).to(DEVICE)


# ── Backwards-compat aliases ───────────────────────────────────────────────────
def train_one_fold(model, train_subjects, k_shot=5, n_query=N_QUERY_PER_CLASS,
                   n_episodes=N_TRAIN_EPISODES, n_epochs=N_EPOCHS, lr=LR):
    return train_fold(model, train_subjects, k_shot, n_query, n_episodes, n_epochs, lr)

def create_episode(subjects, k_shot, n_query=N_QUERY_PER_CLASS):
    return sample_episode(subjects, k_shot, n_query)

def move_graphs_to_device(graphs, device):
    return move_graphs(graphs, device)

def create_fresh_model(encoder_type=ENCODER_TYPE):
    return new_model(encoder_type)
