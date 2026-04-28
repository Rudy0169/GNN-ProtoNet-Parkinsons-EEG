"""
GNNProtoNet: Encoder-agnostic Prototypical Network for EEG Classification.

Combines a GNN encoder (GAT or GCN) with prototypical few-shot learning:
  1. Encode EEG graphs → fixed-size embeddings
  2. Compute class prototypes (mean of support embeddings)
  3. Optionally calibrate prototypes with test-subject samples
  4. Classify by Euclidean distance to prototypes

Reference: Snell et al. (2017) "Prototypical Networks for Few-shot Learning"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch

from config import (
    EMBED_DIM, PROTO_CAL_WEIGHT, N_NODE_FEATURES,
    GAT_HEADS, GAT_HIDDEN_DIM, GCN_HIDDEN_DIM, DROPOUT_RATE,
)

try:
    from models.gat_encoder import GATEncoder
    from models.gcn_encoder import GCNEncoder
except ImportError:
    from .gat_encoder import GATEncoder
    from .gcn_encoder import GCNEncoder


class GNNProtoNet(nn.Module):
    """
    Prototypical Network with pluggable GNN encoder.

    Parameters
    ----------
    encoder_type : 'gat' | 'gcn'
    cal_weight   : float — α for prototype calibration (0 = no calibration)
    """

    def __init__(self, encoder_type: str = 'gat', cal_weight: float = PROTO_CAL_WEIGHT):
        super().__init__()
        self.encoder_type = encoder_type
        self.cal_weight   = cal_weight

        if encoder_type == 'gat':
            self.encoder = GATEncoder(
                in_dim=N_NODE_FEATURES,
                hidden_dim=GAT_HIDDEN_DIM,
                embed_dim=EMBED_DIM,
                heads=GAT_HEADS,
                dropout=DROPOUT_RATE,
            )
        elif encoder_type == 'gcn':
            self.encoder = GCNEncoder(
                in_dim=N_NODE_FEATURES,
                hidden_dim=GCN_HIDDEN_DIM,
                embed_dim=EMBED_DIM,
                dropout=DROPOUT_RATE,
            )
        else:
            raise ValueError(f"encoder_type must be 'gat' or 'gcn', got '{encoder_type}'")

    # ── Encoding ───────────────────────────────────────────────────────────────

    def encode(self, graphs: list) -> torch.Tensor:
        """
        Encode a list of PyG graphs into (n, EMBED_DIM) embeddings.
        """
        batch = Batch.from_data_list(graphs)
        return self.encoder(
            batch.x,
            batch.edge_index,
            edge_attr=batch.edge_attr,
            batch=batch.batch,
        )

    def encode_with_attention(self, graphs: list):
        """
        Encode with GAT attention weights returned (for visualisation).
        Only valid when encoder_type == 'gat'.
        """
        if self.encoder_type != 'gat':
            raise RuntimeError("Attention weights are only available with encoder_type='gat'")
        batch = Batch.from_data_list(graphs)
        emb, attn = self.encoder.forward_with_attention(
            batch.x, batch.edge_index,
            edge_attr=batch.edge_attr,
            batch=batch.batch,
        )
        return emb, attn

    # ── Prototype operations ───────────────────────────────────────────────────

    def build_prototypes(self, embeddings: torch.Tensor,
                         labels: torch.Tensor) -> torch.Tensor:
        """
        Compute per-class prototype as mean of support embeddings.

        Returns
        -------
        prototypes : (n_classes, EMBED_DIM)
        """
        classes = sorted(torch.unique(labels).tolist())
        return torch.stack([
            embeddings[labels == c].mean(dim=0)
            for c in classes
        ])

    def calibrate(self, prototypes: torch.Tensor,
                  cal_embeddings: torch.Tensor,
                  cal_labels: torch.Tensor) -> torch.Tensor:
        """
        Shift prototypes toward the test subject's distribution.

        calibrated[c] = α · proto[c] + (1-α) · mean(cal_embeddings[c])

        Only updates classes that appear in cal_labels.
        """
        calibrated = prototypes.clone()
        for c in sorted(torch.unique(cal_labels).tolist()):
            idx = int(c)
            if idx >= prototypes.shape[0]:
                continue
            mask = cal_labels == c
            if mask.any():
                subject_mean = cal_embeddings[mask].mean(dim=0)
                calibrated[idx] = (self.cal_weight * prototypes[idx]
                                   + (1 - self.cal_weight) * subject_mean)
        return calibrated

    def classify(self, query_emb: torch.Tensor,
                 prototypes: torch.Tensor):
        """
        Euclidean-distance classification.

        Returns
        -------
        log_probs   : (n_query, n_classes)
        predictions : (n_query,) — argmin distance
        """
        dists       = torch.cdist(query_emb, prototypes)
        log_probs   = F.log_softmax(-dists, dim=1)
        predictions = torch.argmin(dists, dim=1)
        return log_probs, predictions

    # ── Full forward ───────────────────────────────────────────────────────────

    def forward(self,
                support_graphs: list,
                support_labels: torch.Tensor,
                query_graphs:   list,
                cal_graphs:     list = None,
                cal_labels:     torch.Tensor = None):
        """
        End-to-end forward pass.

        Parameters
        ----------
        support_graphs : K·N support graphs
        support_labels : (K·N,)
        query_graphs   : query graphs
        cal_graphs     : optional calibration graphs from test subject
        cal_labels     : optional calibration labels

        Returns
        -------
        log_probs   : (n_query, n_classes)
        predictions : (n_query,)
        """
        support_emb = self.encode(support_graphs)
        query_emb   = self.encode(query_graphs)

        prototypes = self.build_prototypes(support_emb, support_labels)

        if cal_graphs is not None and cal_labels is not None:
            cal_emb    = self.encode(cal_graphs)
            prototypes = self.calibrate(prototypes, cal_emb, cal_labels)

        return self.classify(query_emb, prototypes)
