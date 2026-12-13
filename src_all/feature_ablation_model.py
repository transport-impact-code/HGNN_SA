# -*- coding: utf-8 -*-

from hgnn import (
    HybridGraphHypergraphPredictor
)


class NoAuxiliaryFeaturesPredictor(
    HybridGraphHypergraphPredictor
):
    """
    Full Graph-Hypergraph model without auxiliary
    problem-specific node features.

    Original node features:
        [x, y, demand/capacity, normalized route position]

    Ablated node features:
        [x, y]

    The network architecture remains otherwise unchanged.
    """

    def __init__(
        self
    ):

        super().__init__(
            input_dim=2
        )

    def forward(
        self,
        node_features,
        mask
    ):

        # Keep geometric coordinates only:
        # feature 0 -> x
        # feature 1 -> y
        spatial_features = (
            node_features[
                ...,
                :2
            ]
        )

        return super().forward(

            node_features=
                spatial_features,

            mask=
                mask
        )