# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from config import (
    NODE_FEATURE_DIM,
    HGNN_HIDDEN_DIM,
    HGNN_NUM_LAYERS,
    HGNN_MLP_HIDDEN_DIM,
    HGNN_DROPOUT,
)

from hgnn import (
    GCNLikeLayer,
    HypergraphConvLayer,
    masked_mean_pooling,
    count_trainable_parameters,
)


# =========================================================
# Shared Base Utilities
# =========================================================

class BaseSingleBranchPredictor(nn.Module):

    def _build_regressor(
        self,
        hidden_dim,
        mlp_hidden_dim,
        dropout
    ):

        return nn.Sequential(

            nn.Linear(
                hidden_dim,
                mlp_hidden_dim
            ),

            nn.ReLU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                mlp_hidden_dim,
                1
            )
        )

    def _embed(
        self,
        node_features,
        mask
    ):

        x = self.node_embedding(
            node_features
        )

        x = (
            x
            *
            mask
            .unsqueeze(-1)
            .to(x.dtype)
        )

        return x

    def _predict(
        self,
        x,
        mask
    ):

        route_embedding = (
            masked_mean_pooling(
                x,
                mask
            )
        )

        prediction = (
            self.regressor(
                route_embedding
            )
        )

        return prediction.squeeze(-1)


# =========================================================
# 1. Graph-only Predictor
#
# Ablation meaning:
#     w/o HG
#
# Full:
#     Graph + Hypergraph + Fusion
#
# This:
#     Graph only
# =========================================================

class GraphOnlyPredictor(
    BaseSingleBranchPredictor
):

    def __init__(
        self,
        input_dim=NODE_FEATURE_DIM,
        hidden_dim=HGNN_HIDDEN_DIM,
        num_layers=HGNN_NUM_LAYERS,
        mlp_hidden_dim=HGNN_MLP_HIDDEN_DIM,
        dropout=HGNN_DROPOUT
    ):

        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.mlp_hidden_dim = mlp_hidden_dim
        self.dropout_rate = dropout

        # -------------------------------------------------
        # Same shared embedding as Full model
        # -------------------------------------------------

        self.node_embedding = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.ReLU()
        )

        # -------------------------------------------------
        # Keep Graph branch only
        # -------------------------------------------------

        self.graph_layers = nn.ModuleList(

            [
                GCNLikeLayer(
                    hidden_dim=hidden_dim,
                    dropout=dropout
                )

                for _ in range(
                    num_layers
                )
            ]
        )

        # -------------------------------------------------
        # Same route-level regressor as Full model
        # -------------------------------------------------

        self.regressor = (
            self._build_regressor(
                hidden_dim=hidden_dim,
                mlp_hidden_dim=mlp_hidden_dim,
                dropout=dropout
            )
        )

    def forward(
        self,
        node_features,
        mask
    ):

        x = self._embed(
            node_features,
            mask
        )

        for layer in self.graph_layers:

            x = layer(
                x,
                mask
            )

        return self._predict(
            x,
            mask
        )


# =========================================================
# 2. Hypergraph-only Predictor
#
# Ablation meaning:
#     w/o Graph
#
# Full:
#     Graph + Hypergraph + Fusion
#
# This:
#     Hypergraph only
# =========================================================

class HypergraphOnlyPredictor(
    BaseSingleBranchPredictor
):

    def __init__(
        self,
        input_dim=NODE_FEATURE_DIM,
        hidden_dim=HGNN_HIDDEN_DIM,
        num_layers=HGNN_NUM_LAYERS,
        mlp_hidden_dim=HGNN_MLP_HIDDEN_DIM,
        dropout=HGNN_DROPOUT
    ):

        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.mlp_hidden_dim = mlp_hidden_dim
        self.dropout_rate = dropout

        # -------------------------------------------------
        # Same shared embedding as Full model
        # -------------------------------------------------

        self.node_embedding = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.ReLU()
        )

        # -------------------------------------------------
        # Keep Hypergraph branch only
        # -------------------------------------------------

        self.hypergraph_layers = nn.ModuleList(

            [
                HypergraphConvLayer(
                    hidden_dim=hidden_dim,
                    dropout=dropout
                )

                for _ in range(
                    num_layers
                )
            ]
        )

        # -------------------------------------------------
        # Same route-level regressor as Full model
        # -------------------------------------------------

        self.regressor = (
            self._build_regressor(
                hidden_dim=hidden_dim,
                mlp_hidden_dim=mlp_hidden_dim,
                dropout=dropout
            )
        )

    def forward(
        self,
        node_features,
        mask
    ):

        x = self._embed(
            node_features,
            mask
        )

        for layer in self.hypergraph_layers:

            x = layer(
                x,
                mask
            )

        return self._predict(
            x,
            mask
        )


# =========================================================
# 3. Quick Test
# =========================================================

if __name__ == "__main__":

    batch_size = 8
    num_nodes = 12

    node_features = torch.randn(
        batch_size,
        num_nodes,
        NODE_FEATURE_DIM
    )

    mask = torch.ones(
        batch_size,
        num_nodes,
        dtype=torch.bool
    )

    models = {

        "w/o HG (Graph-only)":
            GraphOnlyPredictor(),

        "w/o Graph (Hypergraph-only)":
            HypergraphOnlyPredictor(),
    }

    print(
        "=" * 70
    )

    print(
        "Ablation Model Test"
    )

    print(
        "=" * 70
    )

    for name, model in models.items():

        model.eval()

        with torch.no_grad():

            output = model(
                node_features=node_features,
                mask=mask
            )

        print()

        print(
            name
        )

        print(
            "Parameters:",
            count_trainable_parameters(
                model
            )
        )

        print(
            "Output shape:",
            tuple(
                output.shape
            )
        )

        print(
            "Finite:",
            bool(
                torch.isfinite(
                    output
                ).all()
            )
        )

    print()

    print(
        "=" * 70
    )