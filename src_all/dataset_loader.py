# -*- coding: utf-8 -*-

import random
from collections import defaultdict

import numpy as np
import torch

from torch.utils.data import (
    Dataset,
    DataLoader
)

from config import (
    PROBLEM_SIZES,
    GLOBAL_SEED,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    BATCH_SIZE,
    NODE_FEATURE_DIM,
    dataset_path
)

from route_dataset import (
    load_route_dataset
)


# =========================================================
# 1. Route Dataset for PyTorch
# =========================================================

class RouteCostDataset(Dataset):
    """
    PyTorch dataset for route-level cost prediction.

    Each sample contains:

        node_features:
            [num_nodes, feature_dim]

        cost:
            scalar route cost

        metadata:
            problem_size
            instance_id
            route
    """

    def __init__(
        self,
        samples
    ):

        self.samples = list(
            samples
        )

    def __len__(self):

        return len(
            self.samples
        )

    def __getitem__(
        self,
        index
    ):

        sample = (
            self.samples[
                index
            ]
        )

        node_features = torch.tensor(
            sample[
                "node_features"
            ],
            dtype=torch.float32
        )

        cost = torch.tensor(
            sample[
                "cost"
            ],
            dtype=torch.float32
        )

        return {

            "node_features":
                node_features,

            "cost":
                cost,

            "problem_size":
                int(
                    sample[
                        "problem_size"
                    ]
                ),

            "instance_id":
                int(
                    sample[
                        "instance_id"
                    ]
                ),

            "route":
                sample[
                    "route"
                ]
        }


# =========================================================
# 2. Instance-Level Split
# =========================================================

def split_samples_by_instance(
    samples,
    train_ratio=TRAIN_RATIO,
    val_ratio=VAL_RATIO,
    test_ratio=TEST_RATIO,
    seed=GLOBAL_SEED
):
    """
    Split route samples according to instance IDs.

    Important
    ---------
    All routes from the same CVRP instance remain
    in the same split.

    This prevents instance-level information leakage.

    Returns
    -------
    train_samples
    val_samples
    test_samples
    split_info
    """

    # -----------------------------------------------------
    # Check ratios
    # -----------------------------------------------------

    total_ratio = (
        train_ratio
        +
        val_ratio
        +
        test_ratio
    )

    if not np.isclose(
        total_ratio,
        1.0
    ):

        raise ValueError(
            "Train/validation/test ratios "
            "must sum to 1."
        )

    # -----------------------------------------------------
    # Group samples by instance
    # -----------------------------------------------------

    instance_to_samples = (
        defaultdict(
            list
        )
    )

    for sample in samples:

        instance_id = int(
            sample[
                "instance_id"
            ]
        )

        instance_to_samples[
            instance_id
        ].append(
            sample
        )

    instance_ids = sorted(
        instance_to_samples.keys()
    )

    num_instances = len(
        instance_ids
    )

    if num_instances < 3:

        raise ValueError(
            "At least three instances are required "
            "for train/validation/test splitting."
        )

    # -----------------------------------------------------
    # Deterministic shuffle
    # -----------------------------------------------------

    rng = random.Random(
        seed
    )

    shuffled_ids = (
        instance_ids.copy()
    )

    rng.shuffle(
        shuffled_ids
    )

    # -----------------------------------------------------
    # Number of instances per split
    # -----------------------------------------------------

    num_train = int(
        round(
            num_instances
            *
            train_ratio
        )
    )

    num_val = int(
        round(
            num_instances
            *
            val_ratio
        )
    )

    num_test = (
        num_instances
        -
        num_train
        -
        num_val
    )

    if (
        num_train <= 0
        or
        num_val <= 0
        or
        num_test <= 0
    ):

        raise ValueError(
            "Invalid split sizes."
        )

    # -----------------------------------------------------
    # Split instance IDs
    # -----------------------------------------------------

    train_ids = (
        shuffled_ids[
            :num_train
        ]
    )

    val_ids = (
        shuffled_ids[
            num_train:
            num_train + num_val
        ]
    )

    test_ids = (
        shuffled_ids[
            num_train + num_val:
        ]
    )

    # -----------------------------------------------------
    # Collect samples
    # -----------------------------------------------------

    train_samples = []

    val_samples = []

    test_samples = []

    for instance_id in train_ids:

        train_samples.extend(
            instance_to_samples[
                instance_id
            ]
        )

    for instance_id in val_ids:

        val_samples.extend(
            instance_to_samples[
                instance_id
            ]
        )

    for instance_id in test_ids:

        test_samples.extend(
            instance_to_samples[
                instance_id
            ]
        )

    # -----------------------------------------------------
    # Information
    # -----------------------------------------------------

    split_info = {

        "num_instances":
            num_instances,

        "train_instance_ids":
            train_ids,

        "val_instance_ids":
            val_ids,

        "test_instance_ids":
            test_ids,

        "num_train_instances":
            len(train_ids),

        "num_val_instances":
            len(val_ids),

        "num_test_instances":
            len(test_ids),

        "num_train_samples":
            len(train_samples),

        "num_val_samples":
            len(val_samples),

        "num_test_samples":
            len(test_samples)
    }

    return (
        train_samples,
        val_samples,
        test_samples,
        split_info
    )


# =========================================================
# 3. Padding Collate Function
# =========================================================

def route_collate_fn(
    batch
):
    """
    Pad variable-length route node sequences.

    Example
    -------
    Sample 1:
        [7 nodes, 4 features]

    Sample 2:
        [11 nodes, 4 features]

    Batched:
        node_features
            [2, 11, 4]

        mask
            [2, 11]

    mask = True for real nodes
    mask = False for padded nodes.

    Returns
    -------
    dict
    """

    batch_size = len(
        batch
    )

    if batch_size == 0:

        raise ValueError(
            "Empty batch."
        )

    # -----------------------------------------------------
    # Determine maximum number of route nodes
    # -----------------------------------------------------

    lengths = [

        item[
            "node_features"
        ].shape[0]

        for item
        in batch
    ]

    max_nodes = max(
        lengths
    )

    feature_dim = (
        batch[0][
            "node_features"
        ].shape[1]
    )

    if (
        feature_dim
        !=
        NODE_FEATURE_DIM
    ):

        raise ValueError(
            f"Expected NODE_FEATURE_DIM="
            f"{NODE_FEATURE_DIM}, "
            f"but received "
            f"{feature_dim}."
        )

    # -----------------------------------------------------
    # Allocate padded tensors
    # -----------------------------------------------------

    node_features = torch.zeros(

        (
            batch_size,
            max_nodes,
            feature_dim
        ),

        dtype=torch.float32
    )

    mask = torch.zeros(

        (
            batch_size,
            max_nodes
        ),

        dtype=torch.bool
    )

    costs = torch.zeros(

        batch_size,

        dtype=torch.float32
    )

    # -----------------------------------------------------
    # Metadata
    # -----------------------------------------------------

    instance_ids = []

    problem_sizes = []

    routes = []

    # -----------------------------------------------------
    # Fill tensors
    # -----------------------------------------------------

    for batch_idx, item in enumerate(
        batch
    ):

        features = (
            item[
                "node_features"
            ]
        )

        num_nodes = (
            features.shape[0]
        )

        node_features[
            batch_idx,
            :num_nodes,
            :
        ] = features

        mask[
            batch_idx,
            :num_nodes
        ] = True

        costs[
            batch_idx
        ] = item[
            "cost"
        ]

        instance_ids.append(
            item[
                "instance_id"
            ]
        )

        problem_sizes.append(
            item[
                "problem_size"
            ]
        )

        routes.append(
            item[
                "route"
            ]
        )

    return {

        "node_features":
            node_features,

        "mask":
            mask,

        "cost":
            costs,

        "lengths":
            torch.tensor(
                lengths,
                dtype=torch.long
            ),

        "instance_ids":
            instance_ids,

        "problem_sizes":
            problem_sizes,

        "routes":
            routes
    }


# =========================================================
# 4. Build DataLoader
# =========================================================

def build_dataloader(
    samples,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
):
    """
    Build a PyTorch DataLoader.
    """

    dataset = (
        RouteCostDataset(
            samples
        )
    )

    dataloader = DataLoader(

        dataset,

        batch_size=
            batch_size,

        shuffle=
            shuffle,

        num_workers=
            num_workers,

        collate_fn=
            route_collate_fn,

        pin_memory=
            torch.cuda.is_available()
    )

    return dataloader


# =========================================================
# 5. Load One Problem Size
# =========================================================

def load_problem_data(
    num_customers,
    batch_size=BATCH_SIZE,
    seed=GLOBAL_SEED,
    num_workers=0
):
    """
    Load one saved CVRP route dataset and create
    train/validation/test DataLoaders.

    Returns
    -------
    dict
    """

    path = (
        dataset_path(
            num_customers
        )
    )

    dataset = (
        load_route_dataset(
            path
        )
    )

    samples = (
        dataset[
            "samples"
        ]
    )

    (
        train_samples,
        val_samples,
        test_samples,
        split_info
    ) = split_samples_by_instance(

        samples=
            samples,

        train_ratio=
            TRAIN_RATIO,

        val_ratio=
            VAL_RATIO,

        test_ratio=
            TEST_RATIO,

        seed=
            seed
    )

    train_loader = (
        build_dataloader(

            samples=
                train_samples,

            batch_size=
                batch_size,

            shuffle=
                True,

            num_workers=
                num_workers
        )
    )

    val_loader = (
        build_dataloader(

            samples=
                val_samples,

            batch_size=
                batch_size,

            shuffle=
                False,

            num_workers=
                num_workers
        )
    )

    test_loader = (
        build_dataloader(

            samples=
                test_samples,

            batch_size=
                batch_size,

            shuffle=
                False,

            num_workers=
                num_workers
        )
    )

    return {

        "dataset":
            dataset,

        "train_samples":
            train_samples,

        "val_samples":
            val_samples,

        "test_samples":
            test_samples,

        "train_loader":
            train_loader,

        "val_loader":
            val_loader,

        "test_loader":
            test_loader,

        "split_info":
            split_info
    }


# =========================================================
# 6. Split Validation
# =========================================================

def validate_split(
    split_info
):
    """
    Verify that train/validation/test instance IDs
    do not overlap.
    """

    train_ids = set(
        split_info[
            "train_instance_ids"
        ]
    )

    val_ids = set(
        split_info[
            "val_instance_ids"
        ]
    )

    test_ids = set(
        split_info[
            "test_instance_ids"
        ]
    )

    train_val_overlap = (
        train_ids
        &
        val_ids
    )

    train_test_overlap = (
        train_ids
        &
        test_ids
    )

    val_test_overlap = (
        val_ids
        &
        test_ids
    )

    valid = (

        len(
            train_val_overlap
        )
        ==
        0

        and

        len(
            train_test_overlap
        )
        ==
        0

        and

        len(
            val_test_overlap
        )
        ==
        0
    )

    return valid


# =========================================================
# 7. Print Split Summary
# =========================================================

def print_split_summary(
    num_customers,
    data
):
    """
    Print information about dataset splitting and
    one DataLoader batch.
    """

    split_info = (
        data[
            "split_info"
        ]
    )

    print(
        "=" * 70
    )

    print(
        f"CVRP{num_customers} "
        f"Dataset Loader"
    )

    print(
        "=" * 70
    )

    print(
        "Total instances:",
        split_info[
            "num_instances"
        ]
    )

    print()

    print(
        "Train:"
    )

    print(
        "  Instances:",
        split_info[
            "num_train_instances"
        ]
    )

    print(
        "  Samples:",
        split_info[
            "num_train_samples"
        ]
    )

    print()

    print(
        "Validation:"
    )

    print(
        "  Instances:",
        split_info[
            "num_val_instances"
        ]
    )

    print(
        "  Samples:",
        split_info[
            "num_val_samples"
        ]
    )

    print()

    print(
        "Test:"
    )

    print(
        "  Instances:",
        split_info[
            "num_test_instances"
        ]
    )

    print(
        "  Samples:",
        split_info[
            "num_test_samples"
        ]
    )

    print()

    print(
        "Instance-level split valid:",
        validate_split(
            split_info
        )
    )

    # -----------------------------------------------------
    # Inspect one training batch
    # -----------------------------------------------------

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

    print()

    print(
        "One training batch:"
    )

    print(
        "  node_features shape:",
        tuple(
            batch[
                "node_features"
            ].shape
        )
    )

    print(
        "  mask shape:",
        tuple(
            batch[
                "mask"
            ].shape
        )
    )

    print(
        "  cost shape:",
        tuple(
            batch[
                "cost"
            ].shape
        )
    )

    print(
        "  lengths shape:",
        tuple(
            batch[
                "lengths"
            ].shape
        )
    )

    print(
        "  min route nodes:",
        int(
            batch[
                "lengths"
            ].min()
        )
    )

    print(
        "  max route nodes:",
        int(
            batch[
                "lengths"
            ].max()
        )
    )

    print(
        "  feature dimension:",
        batch[
            "node_features"
        ].shape[-1]
    )

    print(
        "=" * 70
    )


# =========================================================
# 8. Main Test
# =========================================================

if __name__ == "__main__":

    print(
        "=" * 70
    )

    print(
        "Unified Dataset Loader Test"
    )

    print(
        "=" * 70
    )

    print()

    for size in PROBLEM_SIZES:

        data = (
            load_problem_data(

                num_customers=
                    size,

                batch_size=
                    BATCH_SIZE,

                seed=
                    GLOBAL_SEED,

                num_workers=
                    0
            )
        )

        print_split_summary(
            size,
            data
        )

        print()