# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    NODE_FEATURE_DIM,
    HGNN_HIDDEN_DIM,
    HGNN_NUM_LAYERS,
    HGNN_MLP_HIDDEN_DIM,
    HGNN_DROPOUT,
    BATCH_SIZE,
    PROBLEM_SIZES,
    GLOBAL_SEED
)


# =========================================================
# 1. Masked Mean Pooling
# =========================================================

def masked_mean_pooling(
    x,
    mask
):
    """
    Masked mean pooling.

    Parameters
    ----------
    x : torch.Tensor
        Shape:
            [B, N, D]

    mask : torch.Tensor
        Shape:
            [B, N]

        True  -> real node
        False -> padded node

    Returns
    -------
    torch.Tensor
        Shape:
            [B, D]
    """

    mask_expanded = (
        mask
        .unsqueeze(-1)
        .to(x.dtype)
    )

    x = (
        x
        *
        mask_expanded
    )

    summed = torch.sum(
        x,
        dim=1
    )

    count = torch.sum(
        mask_expanded,
        dim=1
    )

    count = torch.clamp(
        count,
        min=1.0
    )

    return (
        summed
        /
        count
    )


# =========================================================
# 2. Graph Layer
# =========================================================
class GCNLikeLayer(
    nn.Module
):
    """
    GCN-like route-sequence message-passing layer.

    The ordered route is represented as a chain:

        depot - customer1 - customer2 - ... - customerN

    Each node aggregates information from:
        self
        left neighbor
        right neighbor

    This implementation is kept consistent with the
    original CVRP50 Graph-Hypergraph experiment.
    """

    def __init__(
        self,
        hidden_dim=128,
        dropout=0.1
    ):

        super().__init__()

        # =================================================
        # Self Transformation
        # =================================================

        self.self_linear = nn.Linear(
            hidden_dim,
            hidden_dim
        )

        # =================================================
        # Neighbor Transformation
        # =================================================

        self.neighbor_linear = nn.Linear(
            hidden_dim,
            hidden_dim
        )

        # =================================================
        # Joint Update
        #
        # [self_feature || neighbor_feature]
        #          2D
        #           |
        #           v
        #           D
        # =================================================

        self.update_linear = nn.Linear(
            hidden_dim * 2,
            hidden_dim
        )

        # =================================================
        # Normalization / Dropout
        # =================================================

        self.norm = nn.LayerNorm(
            hidden_dim
        )

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(
        self,
        x,
        mask
    ):
        """
        Parameters
        ----------
        x:
            [B, N, D]

        mask:
            [B, N]

        Returns
        -------
        updated:
            [B, N, D]
        """

        mask_expanded = (
            mask
            .unsqueeze(-1)
            .to(x.dtype)
        )

        # =================================================
        # Self Feature
        # =================================================

        self_feature = (
            self.self_linear(
                x
            )
        )

        # =================================================
        # Left Neighbor
        # =================================================

        left = torch.zeros_like(
            x
        )

        left[
            :,
            1:,
            :
        ] = x[
            :,
            :-1,
            :
        ]

        # =================================================
        # Right Neighbor
        # =================================================

        right = torch.zeros_like(
            x
        )

        right[
            :,
            :-1,
            :
        ] = x[
            :,
            1:,
            :
        ]

        # =================================================
        # Neighbor Sum
        # =================================================

        neighbor_sum = (
            left
            +
            right
        )

        # =================================================
        # Left Neighbor Mask
        # =================================================

        left_mask = torch.zeros_like(
            mask
        )

        left_mask[
            :,
            1:
        ] = mask[
            :,
            :-1
        ]

        # =================================================
        # Right Neighbor Mask
        # =================================================

        right_mask = torch.zeros_like(
            mask
        )

        right_mask[
            :,
            :-1
        ] = mask[
            :,
            1:
        ]

        # =================================================
        # Number of Real Neighbors
        # =================================================

        neighbor_count = (
            left_mask
            +
            right_mask
        )

        neighbor_count = (
            torch.clamp(
                neighbor_count,
                min=1.0
            )
        )

        # =================================================
        # Mean Neighbor Representation
        # =================================================

        neighbor_mean = (

            neighbor_sum

            /

            neighbor_count
            .unsqueeze(-1)
            .to(x.dtype)
        )

        # =================================================
        # Neighbor Feature
        # =================================================

        neighbor_feature = (
            self.neighbor_linear(
                neighbor_mean
            )
        )

        # =================================================
        # Concatenate Self + Neighbor
        # =================================================

        combined = torch.cat(

            [
                self_feature,
                neighbor_feature
            ],

            dim=-1
        )

        # =================================================
        # Joint Update
        # =================================================

        updated = (
            self.update_linear(
                combined
            )
        )

        updated = F.relu(
            updated
        )

        updated = (
            self.dropout(
                updated
            )
        )

        # =================================================
        # Residual Connection
        # =================================================

        updated = (
            updated
            +
            x
        )

        # =================================================
        # Layer Normalization
        # =================================================

        updated = (
            self.norm(
                updated
            )
        )

        # =================================================
        # Remove Padded Nodes
        # =================================================

        updated = (
            updated
            *
            mask_expanded
        )

        return updated


# =========================================================
# 3. Hypergraph Convolution Layer
# =========================================================

class HypergraphConvLayer(
    nn.Module
):
    """
    Route-level hypergraph message-passing layer.

    Each route is treated as one hyperedge containing all
    real nodes belonging to that route.

    This implementation is kept consistent with the
    original CVRP50 experiment.
    """

    def __init__(
        self,
        hidden_dim=128,
        dropout=0.1
    ):

        super().__init__()

        # =================================================
        # Node Transformation
        # =================================================

        self.node_linear = nn.Linear(
            hidden_dim,
            hidden_dim
        )

        # =================================================
        # Hyperedge Transformation
        # =================================================

        self.edge_linear = nn.Linear(
            hidden_dim,
            hidden_dim
        )

        # =================================================
        # Node + Hyperedge Update
        # =================================================

        self.update_linear = nn.Linear(
            hidden_dim * 2,
            hidden_dim
        )

        # =================================================
        # Normalization / Dropout
        # =================================================

        self.norm = nn.LayerNorm(
            hidden_dim
        )

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(
        self,
        x,
        mask
    ):

        mask_expanded = (
            mask
            .unsqueeze(-1)
            .to(x.dtype)
        )

        # =================================================
        # Node Transformation
        # =================================================

        node_hidden = (
            self.node_linear(
                x
            )
        )

        node_hidden = F.relu(
            node_hidden
        )

        node_hidden = (
            node_hidden
            *
            mask_expanded
        )

        # =================================================
        # Node -> Hyperedge Aggregation
        # =================================================

        node_sum = torch.sum(
            node_hidden,
            dim=1
        )

        node_count = torch.sum(
            mask_expanded,
            dim=1
        )

        node_count = torch.clamp(
            node_count,
            min=1.0
        )

        hyperedge_embedding = (
            node_sum
            /
            node_count
        )

        # =================================================
        # Hyperedge Transformation
        # =================================================

        hyperedge_embedding = (
            self.edge_linear(
                hyperedge_embedding
            )
        )

        hyperedge_embedding = F.relu(
            hyperedge_embedding
        )

        # =================================================
        # Hyperedge -> Node Broadcast
        # =================================================

        edge_message = (
            hyperedge_embedding
            .unsqueeze(1)
            .expand(
                -1,
                x.shape[1],
                -1
            )
        )

        # =================================================
        # Node + Hyperedge Concatenation
        # =================================================

        combined = torch.cat(
            [
                x,
                edge_message
            ],
            dim=-1
        )

        # =================================================
        # Joint Update
        # =================================================

        updated = (
            self.update_linear(
                combined
            )
        )

        updated = F.relu(
            updated
        )

        updated = self.dropout(
            updated
        )

        # =================================================
        # Residual
        # =================================================

        updated = (
            updated
            +
            x
        )

        # =================================================
        # LayerNorm
        # =================================================

        updated = self.norm(
            updated
        )

        # =================================================
        # Mask Padding
        # =================================================

        updated = (
            updated
            *
            mask_expanded
        )

        return updated


# =========================================================
# 4. Graph-Hypergraph Fusion Layer
# =========================================================

class HybridFusionLayer(
    nn.Module
):
    """
    Learnable fusion of graph and hypergraph features.

    Graph branch:
        local route-sequence relationships

    Hypergraph branch:
        route-wide higher-order relationships

    A learnable gate determines the relative contribution
    of the two representations.
    """

    def __init__(
        self,
        hidden_dim=128,
        dropout=0.1
    ):

        super().__init__()

        # -------------------------------------------------
        # Learnable gate
        # -------------------------------------------------

        self.gate = nn.Sequential(

            nn.Linear(
                hidden_dim * 2,
                hidden_dim
            ),

            nn.Sigmoid()
        )

        # -------------------------------------------------
        # Additional nonlinear fusion
        # -------------------------------------------------

        self.fusion_linear = nn.Linear(
            hidden_dim * 2,
            hidden_dim
        )

        self.norm = nn.LayerNorm(
            hidden_dim
        )

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(
        self,
        graph_features,
        hypergraph_features,
        mask
    ):

        combined = torch.cat(

            [
                graph_features,
                hypergraph_features
            ],

            dim=-1
        )

        # -------------------------------------------------
        # Gated fusion
        # -------------------------------------------------

        gate = self.gate(
            combined
        )

        gated_features = (

            gate
            *
            graph_features

            +

            (1.0 - gate)
            *
            hypergraph_features
        )

        # -------------------------------------------------
        # Nonlinear fusion message
        # -------------------------------------------------

        fusion_message = (
            self.fusion_linear(
                combined
            )
        )

        fusion_message = F.relu(
            fusion_message
        )

        fusion_message = self.dropout(
            fusion_message
        )

        # -------------------------------------------------
        # Residual-style fusion
        # -------------------------------------------------

        output = (

            gated_features
            +
            fusion_message
        )

        output = self.norm(
            output
        )

        output = (
            output
            *
            mask
            .unsqueeze(-1)
            .to(output.dtype)
        )

        return output


# =========================================================
# 5. Graph-Hypergraph Route Cost Predictor
# =========================================================

class HybridGraphHypergraphPredictor(
    nn.Module
):
    """
    Graph-Hypergraph route cost predictor.

    Architecture
    ------------

                    Node Features
                         |
                  Shared Embedding
                         |
              -------------------------
              |                       |
         Graph Branch          Hypergraph Branch
              |                       |
      local adjacency          route-wide context
              |                       |
              -------- Fusion --------
                         |
                  Masked Pooling
                         |
                       MLP
                         |
                 Predicted Cost


    Input
    -----
    node_features:
        [B, N, input_dim]

    mask:
        [B, N]

    Output
    ------
    predicted_cost:
        [B]
    """

    def __init__(
        self,
        input_dim=NODE_FEATURE_DIM,
        hidden_dim=HGNN_HIDDEN_DIM,
        num_layers=HGNN_NUM_LAYERS,
        mlp_hidden_dim=HGNN_MLP_HIDDEN_DIM,
        dropout=HGNN_DROPOUT
    ):

        super().__init__()

        self.input_dim = (
            input_dim
        )

        self.hidden_dim = (
            hidden_dim
        )

        self.num_layers = (
            num_layers
        )

        self.mlp_hidden_dim = (
            mlp_hidden_dim
        )

        self.dropout_rate = (
            dropout
        )

        # =================================================
        # Shared Node Embedding
        # =================================================

        self.node_embedding = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim
            ),
            nn.ReLU()
        )

        # =================================================
        # Graph Branch
        # =================================================

        self.graph_layers = nn.ModuleList(

            [
                GCNLikeLayer(

                    hidden_dim=
                        hidden_dim,

                    dropout=
                        dropout
                )

                for _ in range(
                    num_layers
                )
            ]
        )

        # =================================================
        # Hypergraph Branch
        # =================================================

        self.hypergraph_layers = nn.ModuleList(

            [
                HypergraphConvLayer(

                    hidden_dim=
                        hidden_dim,

                    dropout=
                        dropout
                )

                for _ in range(
                    num_layers
                )
            ]
        )

        # =================================================
        # Fusion
        # =================================================

        self.fusion = (
            HybridFusionLayer(

                hidden_dim=
                    hidden_dim,

                dropout=
                    dropout
            )
        )

        # =================================================
        # Route-Level Regressor
        # =================================================

        self.regressor = nn.Sequential(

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

    def forward(
        self,
        node_features,
        mask
    ):

        # =================================================
        # Shared Initial Embedding
        # =================================================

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

        # =================================================
        # Separate Graph / Hypergraph Branches
        # =================================================

        graph_x = x

        hypergraph_x = x

        # -------------------------------------------------
        # Graph message passing
        # -------------------------------------------------

        for layer in (
            self.graph_layers
        ):

            graph_x = layer(
                graph_x,
                mask
            )

        # -------------------------------------------------
        # Hypergraph message passing
        # -------------------------------------------------

        for layer in (
            self.hypergraph_layers
        ):

            hypergraph_x = layer(
                hypergraph_x,
                mask
            )

        # =================================================
        # Graph-Hypergraph Fusion
        # =================================================

        fused_x = self.fusion(

            graph_features=
                graph_x,

            hypergraph_features=
                hypergraph_x,

            mask=
                mask
        )

        # =================================================
        # Route-Level Pooling
        # =================================================

        route_embedding = (
            masked_mean_pooling(
                fused_x,
                mask
            )
        )

        # =================================================
        # Cost Regression
        # =================================================

        prediction = (
            self.regressor(
                route_embedding
            )
        )

        return (
            prediction
            .squeeze(-1)
        )


# =========================================================
# 6. Paper Model Alias
# =========================================================

HGNNRouteCostPredictor = (
    HybridGraphHypergraphPredictor
)


# =========================================================
# 7. Parameter Count
# =========================================================

def count_trainable_parameters(
    model
):
    """
    Count trainable parameters.
    """

    return sum(

        parameter.numel()

        for parameter
        in model.parameters()

        if parameter.requires_grad
    )


# =========================================================
# 8. Model Summary
# =========================================================

def print_model_summary(
    model
):

    print(
        "=" * 70
    )

    print(
        "Unified Graph-Hypergraph Route Cost Predictor"
    )

    print(
        "=" * 70
    )

    print(
        "Input feature dimension:",
        model.input_dim
    )

    print(
        "Hidden dimension:",
        model.hidden_dim
    )

    print(
        "Graph layers:",
        model.num_layers
    )

    print(
        "Hypergraph layers:",
        model.num_layers
    )

    print(
        "MLP hidden dimension:",
        model.mlp_hidden_dim
    )

    print(
        "Dropout:",
        model.dropout_rate
    )

    print(
        "Trainable parameters:",
        count_trainable_parameters(
            model
        )
    )

    print(
        "=" * 70
    )


# =========================================================
# 9. Real Data Forward Test
# =========================================================

def test_with_real_dataset(
    num_customers
):
    """
    Test model forward pass using one real batch from
    the newly generated unified dataset.
    """

    # Local import prevents unnecessary circular imports
    from dataset_loader import (
        load_problem_data
    )

    print()

    print(
        "#" * 70
    )

    print(
        f"CVRP{num_customers} Forward Test"
    )

    print(
        "#" * 70
    )

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------

    data = (
        load_problem_data(

            num_customers=
                num_customers,

            batch_size=
                BATCH_SIZE,

            seed=
                GLOBAL_SEED,

            num_workers=
                0
        )
    )

    train_loader = (
        data[
            "train_loader"
        ]
    )

    batch = next(
        iter(
            train_loader
        )
    )

    # -----------------------------------------------------
    # Device
    # -----------------------------------------------------

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )

    node_features = (
        batch[
            "node_features"
        ]
        .to(device)
    )

    mask = (
        batch[
            "mask"
        ]
        .to(device)
    )

    # -----------------------------------------------------
    # Model
    # -----------------------------------------------------

    model = (
        HybridGraphHypergraphPredictor()
        .to(device)
    )

    model.eval()

    # -----------------------------------------------------
    # Forward pass
    # -----------------------------------------------------

    with torch.no_grad():

        output = model(

            node_features=
                node_features,

            mask=
                mask
        )

    # -----------------------------------------------------
    # Output
    # -----------------------------------------------------

    print(
        "Device:",
        device
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            )
        )

    print(
        "Input shape:",
        tuple(
            node_features.shape
        )
    )

    print(
        "Mask shape:",
        tuple(
            mask.shape
        )
    )

    print(
        "Output shape:",
        tuple(
            output.shape
        )
    )

    print(
        "Output finite:",
        bool(
            torch.isfinite(
                output
            ).all()
        )
    )

    print(
        "Contains NaN:",
        bool(
            torch.isnan(
                output
            ).any()
        )
    )

    print(
        "First 5 predictions:"
    )

    print(
        output[:5]
    )


# =========================================================
# 10. Main
# =========================================================

if __name__ == "__main__":

    # -----------------------------------------------------
    # Reproducibility
    # -----------------------------------------------------

    torch.manual_seed(
        GLOBAL_SEED
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            GLOBAL_SEED
        )

    # -----------------------------------------------------
    # Model summary
    # -----------------------------------------------------

    model = (
        HybridGraphHypergraphPredictor()
    )

    print_model_summary(
        model
    )

    # -----------------------------------------------------
    # Test CVRP20 / CVRP50 / CVRP100
    # -----------------------------------------------------

    for size in PROBLEM_SIZES:

        test_with_real_dataset(
            size
        )