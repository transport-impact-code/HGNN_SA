# -*- coding: utf-8 -*-

import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from config import (
    GLOBAL_SEED,
    PROBLEM_SIZES,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    LR_DECAY,
    NUM_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    model_path,
    RESULT_DIR
)

from dataset_loader import (
    load_problem_data
)

from hgnn import (
    HybridGraphHypergraphPredictor,
    count_trainable_parameters
)


# =========================================================
# 1. Reproducibility
# =========================================================

def set_random_seed(
    seed=GLOBAL_SEED
):
    """
    Fix random seeds for reproducibility.
    """

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed(
            seed
        )

        torch.cuda.manual_seed_all(
            seed
        )


# =========================================================
# 2. Device
# =========================================================

def get_device():

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )

    return device


# =========================================================
# 3. One Training Epoch
# =========================================================

def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device
):
    """
    Train model for one epoch.

    Returns
    -------
    mean_loss : float
    """

    model.train()

    total_loss = 0.0

    total_samples = 0

    for batch in dataloader:

        node_features = (
            batch[
                "node_features"
            ]
            .to(
                device,
                non_blocking=True
            )
        )

        mask = (
            batch[
                "mask"
            ]
            .to(
                device,
                non_blocking=True
            )
        )

        targets = (
            batch[
                "cost"
            ]
            .to(
                device,
                non_blocking=True
            )
        )

        # -------------------------------------------------
        # Reset gradient
        # -------------------------------------------------

        optimizer.zero_grad(
            set_to_none=True
        )

        # -------------------------------------------------
        # Forward
        # -------------------------------------------------

        predictions = model(

            node_features=
                node_features,

            mask=
                mask
        )

        loss = criterion(
            predictions,
            targets
        )

        # -------------------------------------------------
        # Numerical check
        # -------------------------------------------------

        if not torch.isfinite(
            loss
        ):

            raise RuntimeError(
                "Non-finite training loss detected."
            )

        # -------------------------------------------------
        # Backward
        # -------------------------------------------------

        loss.backward()

        # -------------------------------------------------
        # Gradient clipping
        # -------------------------------------------------

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        # -------------------------------------------------
        # Statistics
        # -------------------------------------------------

        batch_size = (
            targets.size(0)
        )

        total_loss += (
            loss.item()
            *
            batch_size
        )

        total_samples += (
            batch_size
        )

    return (
        total_loss
        /
        total_samples
    )


# =========================================================
# 4. Validation
# =========================================================

@torch.no_grad()
def evaluate_loss(
    model,
    dataloader,
    criterion,
    device
):
    """
    Calculate average MSE over a dataset.
    """

    model.eval()

    total_loss = 0.0

    total_samples = 0

    for batch in dataloader:

        node_features = (
            batch[
                "node_features"
            ]
            .to(
                device,
                non_blocking=True
            )
        )

        mask = (
            batch[
                "mask"
            ]
            .to(
                device,
                non_blocking=True
            )
        )

        targets = (
            batch[
                "cost"
            ]
            .to(
                device,
                non_blocking=True
            )
        )

        predictions = model(

            node_features=
                node_features,

            mask=
                mask
        )

        loss = criterion(
            predictions,
            targets
        )

        if not torch.isfinite(
            loss
        ):

            raise RuntimeError(
                "Non-finite validation loss detected."
            )

        batch_size = (
            targets.size(0)
        )

        total_loss += (
            loss.item()
            *
            batch_size
        )

        total_samples += (
            batch_size
        )

    return (
        total_loss
        /
        total_samples
    )


# =========================================================
# 5. Save Training History
# =========================================================

def save_training_history(
    history,
    num_customers
):
    """
    Save epoch-level training information as CSV.
    """

    output_dir = (
        RESULT_DIR
        /
        "training"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        /
        f"training_history_cvrp{num_customers}.csv"
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "epoch",
                "train_mse",
                "val_mse",
                "learning_rate"
            ]
        )

        for row in history:

            writer.writerow(
                [
                    row[
                        "epoch"
                    ],
                    row[
                        "train_loss"
                    ],
                    row[
                        "val_loss"
                    ],
                    row[
                        "learning_rate"
                    ]
                ]
            )

    return output_path


# =========================================================
# 6. Save Checkpoint
# =========================================================

def save_checkpoint(
    model,
    optimizer,
    num_customers,
    epoch,
    val_loss
):
    """
    Save best model and relevant model settings.
    """

    path = (
        model_path(
            num_customers
        )
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {

        "problem_size":
            num_customers,

        "epoch":
            epoch,

        "val_loss":
            val_loss,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "model_class":
            "HybridGraphHypergraphPredictor",

        "model_config": {

            "input_dim":
                model.input_dim,

            "hidden_dim":
                model.hidden_dim,

            "num_layers":
                model.num_layers,

            "mlp_hidden_dim":
                model.mlp_hidden_dim,

            "dropout":
                model.dropout_rate
        }
    }

    torch.save(
        checkpoint,
        path
    )

    return path


# =========================================================
# 7. Train One Problem Size
# =========================================================

def train_problem_size(
    num_customers
):

    print()

    print(
        "=" * 78
    )

    print(
        f"Training CVRP{num_customers}"
    )

    print(
        "=" * 78
    )

    # -----------------------------------------------------
    # Reproducibility
    # -------------------------------------------------

    model_seed = (
        GLOBAL_SEED
        +
        num_customers
    )

    set_random_seed(
        model_seed
    )

    # -----------------------------------------------------
    # Device
    # -------------------------------------------------

    device = (
        get_device()
    )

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

    # -----------------------------------------------------
    # Dataset
    # -------------------------------------------------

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

    val_loader = (
        data[
            "val_loader"
        ]
    )

    test_loader = (
        data[
            "test_loader"
        ]
    )

    split_info = (
        data[
            "split_info"
        ]
    )

    print()

    print(
        "Train samples:",
        split_info[
            "num_train_samples"
        ]
    )

    print(
        "Validation samples:",
        split_info[
            "num_val_samples"
        ]
    )

    print(
        "Test samples:",
        split_info[
            "num_test_samples"
        ]
    )

    # -----------------------------------------------------
    # Model
    # -------------------------------------------------

    model = (
        HybridGraphHypergraphPredictor()
        .to(device)
    )

    print()

    print(
        "Trainable parameters:",
        count_trainable_parameters(
            model
        )
    )

    # -----------------------------------------------------
    # Loss
    # -------------------------------------------------

    criterion = nn.MSELoss()

    # -----------------------------------------------------
    # Optimizer
    # -------------------------------------------------

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=
            LEARNING_RATE,

        weight_decay=
            WEIGHT_DECAY
    )

    # -----------------------------------------------------
    # Scheduler
    # -------------------------------------------------

    scheduler = (
        torch.optim.lr_scheduler.ExponentialLR(

            optimizer,

            gamma=
                LR_DECAY
        )
    )

    # -----------------------------------------------------
    # Training state
    # -------------------------------------------------

    best_val_loss = float(
        "inf"
    )

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    best_path = None

    # =====================================================
    # Training Loop
    # =====================================================

    for epoch in range(
        1,
        NUM_EPOCHS + 1
    ):

        current_lr = (
            optimizer
            .param_groups[0][
                "lr"
            ]
        )

        # -------------------------------------------------
        # Train
        # -------------------------------------------------

        train_loss = (
            train_one_epoch(

                model=
                    model,

                dataloader=
                    train_loader,

                optimizer=
                    optimizer,

                criterion=
                    criterion,

                device=
                    device
            )
        )

        # -------------------------------------------------
        # Validation
        # -------------------------------------------------

        val_loss = (
            evaluate_loss(

                model=
                    model,

                dataloader=
                    val_loader,

                criterion=
                    criterion,

                device=
                    device
            )
        )

        # -------------------------------------------------
        # History
        # -------------------------------------------------

        history.append(

            {
                "epoch":
                    epoch,

                "train_loss":
                    train_loss,

                "val_loss":
                    val_loss,

                "learning_rate":
                    current_lr
            }
        )

        # -------------------------------------------------
        # Best model
        # -------------------------------------------------

        improved = (
            val_loss
            <
            best_val_loss
        )

        if improved:

            best_val_loss = (
                val_loss
            )

            best_epoch = (
                epoch
            )

            epochs_without_improvement = 0

            best_path = (
                save_checkpoint(

                    model=
                        model,

                    optimizer=
                        optimizer,

                    num_customers=
                        num_customers,

                    epoch=
                        epoch,

                    val_loss=
                        val_loss
                )
            )

        else:

            epochs_without_improvement += 1

        # -------------------------------------------------
        # Print
        # -------------------------------------------------

        marker = (
            " *"
            if improved
            else ""
        )

        print(

            f"Epoch "
            f"{epoch:03d}/"
            f"{NUM_EPOCHS:03d}"
            f" | "
            f"Train MSE: "
            f"{train_loss:.6f}"
            f" | "
            f"Val MSE: "
            f"{val_loss:.6f}"
            f" | "
            f"LR: "
            f"{current_lr:.8f}"
            f"{marker}"
        )

        # -------------------------------------------------
        # Scheduler step
        # -------------------------------------------------

        scheduler.step()

        # -------------------------------------------------
        # Early stopping
        # -------------------------------------------------

        if (
            epochs_without_improvement
            >=
            EARLY_STOPPING_PATIENCE
        ):

            print()

            print(
                f"Early stopping triggered "
                f"after {epoch} epochs."
            )

            break

    # =====================================================
    # Save Training History
    # =====================================================

    history_path = (
        save_training_history(

            history=
                history,

            num_customers=
                num_customers
        )
    )

    # =====================================================
    # Reload Best Model
    # =====================================================

    checkpoint = torch.load(

        best_path,

        map_location=
            device
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    # -----------------------------------------------------
    # Verify best validation loss
    # -------------------------------------------------

    verified_val_loss = (
        evaluate_loss(

            model=
                model,

            dataloader=
                val_loader,

            criterion=
                criterion,

            device=
                device
        )
    )

    # -----------------------------------------------------
    # Also calculate test MSE
    #
    # This is only a sanity check here.
    # Full evaluation metrics are calculated later in
    # evaluate_hgnn.py.
    # -------------------------------------------------

    test_mse = (
        evaluate_loss(

            model=
                model,

            dataloader=
                test_loader,

            criterion=
                criterion,

            device=
                device
        )
    )

    # =====================================================
    # Summary
    # =====================================================

    print()

    print(
        "-" * 78
    )

    print(
        f"CVRP{num_customers} "
        f"Training Complete"
    )

    print(
        "-" * 78
    )

    print(
        "Best epoch:",
        best_epoch
    )

    print(
        "Best validation MSE:",
        round(
            best_val_loss,
            8
        )
    )

    print(
        "Verified validation MSE:",
        round(
            verified_val_loss,
            8
        )
    )

    print(
        "Test MSE:",
        round(
            test_mse,
            8
        )
    )

    print(
        "Best model:",
        best_path
    )

    print(
        "Training history:",
        history_path
    )

    print(
        "-" * 78
    )

    return {

        "problem_size":
            num_customers,

        "best_epoch":
            best_epoch,

        "best_val_loss":
            best_val_loss,

        "verified_val_loss":
            verified_val_loss,

        "test_mse":
            test_mse,

        "model_path":
            best_path,

        "history_path":
            history_path
    }


# =========================================================
# 8. Main
# =========================================================

if __name__ == "__main__":

    print(
        "=" * 78
    )

    print(
        "Unified Graph-Hypergraph Training"
    )

    print(
        "=" * 78
    )

    summaries = []

    for size in PROBLEM_SIZES:

        result = (
            train_problem_size(
                size
            )
        )

        summaries.append(
            result
        )

    # =====================================================
    # Final Summary
    # =====================================================

    print()

    print(
        "=" * 78
    )

    print(
        "Final Training Summary"
    )

    print(
        "=" * 78
    )

    for result in summaries:

        print(

            f"CVRP"
            f"{result['problem_size']}"
            f" | "
            f"Best epoch: "
            f"{result['best_epoch']}"
            f" | "
            f"Best Val MSE: "
            f"{result['best_val_loss']:.6f}"
            f" | "
            f"Test MSE: "
            f"{result['test_mse']:.6f}"
        )

    print(
        "=" * 78
    )