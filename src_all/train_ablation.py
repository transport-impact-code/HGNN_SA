# -*- coding: utf-8 -*-

import csv
import random

import numpy as np
import torch
import torch.nn as nn

from config import (
    GLOBAL_SEED,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    LR_DECAY,
    NUM_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    MODEL_DIR,
    RESULT_DIR,
)

from dataset_loader import (
    load_problem_data,
)

from hgnn import (
    count_trainable_parameters,
)

from ablation_models import (
    GraphOnlyPredictor,
    HypergraphOnlyPredictor,
)


# =========================================================
# 1. Experiment Settings
# =========================================================

PROBLEM_SIZE = 50

ABLATION_MODELS = {

    "no_hg": {
        "display_name":
            "w/o HG (Graph-only)",

        "model_class":
            GraphOnlyPredictor,
    },

    "no_graph": {
        "display_name":
            "w/o Graph (Hypergraph-only)",

        "model_class":
            HypergraphOnlyPredictor,
    },
}


# =========================================================
# 2. Reproducibility
# =========================================================

def set_random_seed(
    seed
):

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
# 3. Device
# =========================================================

def get_device():

    return torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )


# =========================================================
# 4. Training Epoch
# =========================================================

def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch in dataloader:

        node_features = (
            batch["node_features"]
            .to(
                device,
                non_blocking=True
            )
        )

        mask = (
            batch["mask"]
            .to(
                device,
                non_blocking=True
            )
        )

        targets = (
            batch["cost"]
            .to(
                device,
                non_blocking=True
            )
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        predictions = model(
            node_features=node_features,
            mask=mask
        )

        loss = criterion(
            predictions,
            targets
        )

        if not torch.isfinite(
            loss
        ):

            raise RuntimeError(
                "Non-finite training loss detected."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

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
# 5. Evaluation Loss
# =========================================================

@torch.no_grad()
def evaluate_loss(
    model,
    dataloader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    for batch in dataloader:

        node_features = (
            batch["node_features"]
            .to(
                device,
                non_blocking=True
            )
        )

        mask = (
            batch["mask"]
            .to(
                device,
                non_blocking=True
            )
        )

        targets = (
            batch["cost"]
            .to(
                device,
                non_blocking=True
            )
        )

        predictions = model(
            node_features=node_features,
            mask=mask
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
# 6. Paths
# =========================================================

def get_ablation_model_path(
    variant,
    num_customers
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    return (
        MODEL_DIR
        /
        (
            f"best_ablation_"
            f"{variant}_"
            f"cvrp{num_customers}.pt"
        )
    )


def get_history_path(
    variant,
    num_customers
):

    output_dir = (
        RESULT_DIR
        /
        "ablation"
        /
        "training"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return (
        output_dir
        /
        (
            f"training_history_"
            f"{variant}_"
            f"cvrp{num_customers}.csv"
        )
    )


# =========================================================
# 7. Save History
# =========================================================

def save_training_history(
    history,
    variant,
    num_customers
):

    output_path = (
        get_history_path(
            variant,
            num_customers
        )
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
                "learning_rate",
            ]
        )

        for row in history:

            writer.writerow(
                [
                    row["epoch"],
                    row["train_loss"],
                    row["val_loss"],
                    row["learning_rate"],
                ]
            )

    return output_path


# =========================================================
# 8. Save Checkpoint
# =========================================================

def save_checkpoint(
    model,
    optimizer,
    variant,
    display_name,
    num_customers,
    epoch,
    val_loss
):

    path = (
        get_ablation_model_path(
            variant,
            num_customers
        )
    )

    checkpoint = {

        "problem_size":
            num_customers,

        "variant":
            variant,

        "display_name":
            display_name,

        "epoch":
            epoch,

        "val_loss":
            val_loss,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "model_class":
            model.__class__.__name__,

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
                model.dropout_rate,
        },
    }

    torch.save(
        checkpoint,
        path
    )

    return path


# =========================================================
# 9. Train One Variant
# =========================================================

def train_variant(
    variant,
    variant_config
):

    display_name = (
        variant_config[
            "display_name"
        ]
    )

    model_class = (
        variant_config[
            "model_class"
        ]
    )

    print()

    print(
        "=" * 78
    )

    print(
        f"Ablation Training | "
        f"CVRP{PROBLEM_SIZE} | "
        f"{display_name}"
    )

    print(
        "=" * 78
    )

    # -----------------------------------------------------
    # IMPORTANT:
    # Use exactly the same model initialization seed
    # convention as the Full model.
    # Full CVRP50 used GLOBAL_SEED + 50.
    # -----------------------------------------------------

    model_seed = (
        GLOBAL_SEED
        +
        PROBLEM_SIZE
    )

    set_random_seed(
        model_seed
    )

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
    # Same dataset and same instance-level split
    # -----------------------------------------------------

    data = (
        load_problem_data(

            num_customers=
                PROBLEM_SIZE,

            batch_size=
                BATCH_SIZE,

            seed=
                GLOBAL_SEED,

            num_workers=
                0
        )
    )

    train_loader = (
        data["train_loader"]
    )

    val_loader = (
        data["val_loader"]
    )

    test_loader = (
        data["test_loader"]
    )

    split_info = (
        data["split_info"]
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
    # -----------------------------------------------------

    model = (
        model_class()
        .to(device)
    )

    print()

    print(
        "Model:",
        model.__class__.__name__
    )

    print(
        "Trainable parameters:",
        count_trainable_parameters(
            model
        )
    )

    criterion = (
        nn.MSELoss()
    )

    optimizer = (
        torch.optim.Adam(

            model.parameters(),

            lr=
                LEARNING_RATE,

            weight_decay=
                WEIGHT_DECAY
        )
    )

    scheduler = (
        torch.optim.lr_scheduler.ExponentialLR(

            optimizer,

            gamma=
                LR_DECAY
        )
    )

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
            .param_groups[0]["lr"]
        )

        train_loss = (
            train_one_epoch(

                model=model,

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

        val_loss = (
            evaluate_loss(

                model=model,

                dataloader=
                    val_loader,

                criterion=
                    criterion,

                device=
                    device
            )
        )

        history.append(

            {
                "epoch":
                    epoch,

                "train_loss":
                    train_loss,

                "val_loss":
                    val_loss,

                "learning_rate":
                    current_lr,
            }
        )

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

                    model=model,

                    optimizer=
                        optimizer,

                    variant=
                        variant,

                    display_name=
                        display_name,

                    num_customers=
                        PROBLEM_SIZE,

                    epoch=
                        epoch,

                    val_loss=
                        val_loss
                )
            )

        else:

            epochs_without_improvement += 1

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

        scheduler.step()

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
    # Save History
    # =====================================================

    history_path = (
        save_training_history(

            history=
                history,

            variant=
                variant,

            num_customers=
                PROBLEM_SIZE
        )
    )

    # =====================================================
    # Reload Best Model
    # =====================================================

    if best_path is None:

        raise RuntimeError(
            f"No checkpoint was saved "
            f"for variant {variant}."
        )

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

    verified_val_loss = (
        evaluate_loss(

            model=model,

            dataloader=
                val_loader,

            criterion=
                criterion,

            device=
                device
        )
    )

    test_mse = (
        evaluate_loss(

            model=model,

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
        f"{display_name} Complete"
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

        "variant":
            variant,

        "display_name":
            display_name,

        "problem_size":
            PROBLEM_SIZE,

        "best_epoch":
            best_epoch,

        "best_val_loss":
            best_val_loss,

        "test_mse":
            test_mse,

        "model_path":
            str(
                best_path
            ),

        "history_path":
            str(
                history_path
            ),
    }


# =========================================================
# 10. Save Overall Summary
# =========================================================

def save_summary(
    summaries
):

    output_dir = (
        RESULT_DIR
        /
        "ablation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        /
        (
            f"ablation_training_summary_"
            f"cvrp{PROBLEM_SIZE}.csv"
        )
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
                "variant",
                "display_name",
                "problem_size",
                "best_epoch",
                "best_val_mse",
                "test_mse",
                "model_path",
                "history_path",
            ]
        )

        for result in summaries:

            writer.writerow(
                [
                    result["variant"],
                    result["display_name"],
                    result["problem_size"],
                    result["best_epoch"],
                    result["best_val_loss"],
                    result["test_mse"],
                    result["model_path"],
                    result["history_path"],
                ]
            )

    return output_path


# =========================================================
# 11. Main
# =========================================================

if __name__ == "__main__":

    print(
        "=" * 78
    )

    print(
        "Structural Ablation Training"
    )

    print(
        "Problem size:",
        f"CVRP{PROBLEM_SIZE}"
    )

    print(
        "=" * 78
    )

    summaries = []

    for (
        variant,
        variant_config
    ) in ABLATION_MODELS.items():

        result = (
            train_variant(
                variant,
                variant_config
            )
        )

        summaries.append(
            result
        )

    summary_path = (
        save_summary(
            summaries
        )
    )

    print()

    print(
        "=" * 78
    )

    print(
        "Final Structural Ablation Summary"
    )

    print(
        "=" * 78
    )

    for result in summaries:

        print(

            f"{result['display_name']}"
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

    print()

    print(
        "Summary:",
        summary_path
    )

    print(
        "=" * 78
    )