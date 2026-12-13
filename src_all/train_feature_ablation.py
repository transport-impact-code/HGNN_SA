# -*- coding: utf-8 -*-

from config import (
    GLOBAL_SEED
)

from hgnn import (
    count_trainable_parameters
)

from feature_ablation_model import (
    NoAuxiliaryFeaturesPredictor
)

# Reuse exactly the same training protocol
from train_ablation import (
    set_random_seed,
    get_device,
    train_one_epoch,
    evaluate_loss,
)

from dataset_loader import (
    load_problem_data
)

from config import (
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    LR_DECAY,
    NUM_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    MODEL_DIR,
    RESULT_DIR
)

import csv
import torch
import torch.nn as nn


# =========================================================
# Settings
# =========================================================

PROBLEM_SIZE = 50
VARIANT = "no_aux_features"
DISPLAY_NAME = "w/o auxiliary features"


# =========================================================
# Main
# =========================================================

def main():

    print(
        "=" * 78
    )

    print(
        f"Feature Ablation | "
        f"CVRP{PROBLEM_SIZE} | "
        f"{DISPLAY_NAME}"
    )

    print(
        "=" * 78
    )

    # Same seed as Full CVRP50
    set_random_seed(
        GLOBAL_SEED
        +
        PROBLEM_SIZE
    )

    device = (
        get_device()
    )

    print(
        "Device:",
        device
    )

    # -----------------------------------------------------
    # Same dataset / same split
    # -----------------------------------------------------

    data = load_problem_data(

        num_customers=
            PROBLEM_SIZE,

        batch_size=
            BATCH_SIZE,

        seed=
            GLOBAL_SEED,

        num_workers=
            0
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

    # -----------------------------------------------------
    # Model
    # -----------------------------------------------------

    model = (
        NoAuxiliaryFeaturesPredictor()
        .to(device)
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

    model_path = (
        MODEL_DIR
        /
        (
            f"best_ablation_"
            f"{VARIANT}_"
            f"cvrp{PROBLEM_SIZE}.pt"
        )
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # =====================================================
    # Training
    # =====================================================

    for epoch in range(
        1,
        NUM_EPOCHS + 1
    ):

        current_lr = (
            optimizer
            .param_groups[0]["lr"]
        )

        train_loss = train_one_epoch(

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

        val_loss = evaluate_loss(

            model=
                model,

            dataloader=
                val_loader,

            criterion=
                criterion,

            device=
                device
        )

        history.append(
            {
                "epoch":
                    epoch,

                "train_mse":
                    train_loss,

                "val_mse":
                    val_loss,

                "learning_rate":
                    current_lr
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

            torch.save(

                {
                    "problem_size":
                        PROBLEM_SIZE,

                    "variant":
                        VARIANT,

                    "display_name":
                        DISPLAY_NAME,

                    "epoch":
                        epoch,

                    "val_loss":
                        val_loss,

                    "model_class":
                        "NoAuxiliaryFeaturesPredictor",

                    "model_state_dict":
                        model.state_dict(),

                    "model_config":
                        {
                            "input_dim":
                                2,

                            "hidden_dim":
                                model.hidden_dim,

                            "num_layers":
                                model.num_layers,

                            "mlp_hidden_dim":
                                model.mlp_hidden_dim,

                            "dropout":
                                model.dropout_rate
                        }
                },

                model_path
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
                "Early stopping triggered."
            )

            break

    # =====================================================
    # Save history
    # =====================================================

    history_dir = (
        RESULT_DIR
        /
        "ablation"
        /
        "training"
    )

    history_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    history_path = (
        history_dir
        /
        (
            f"training_history_"
            f"{VARIANT}_"
            f"cvrp{PROBLEM_SIZE}.csv"
        )
    )

    with open(
        history_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=[
                "epoch",
                "train_mse",
                "val_mse",
                "learning_rate"
            ]
        )

        writer.writeheader()

        writer.writerows(
            history
        )

    # =====================================================
    # Reload Best Model
    # =====================================================

    checkpoint = torch.load(

        model_path,

        map_location=
            device
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    test_mse = evaluate_loss(

        model=
            model,

        dataloader=
            test_loader,

        criterion=
            criterion,

        device=
            device
    )

    print()

    print(
        "=" * 78
    )

    print(
        "Feature Ablation Complete"
    )

    print(
        "=" * 78
    )

    print(
        "Best epoch:",
        best_epoch
    )

    print(
        "Best Val MSE:",
        f"{best_val_loss:.6f}"
    )

    print(
        "Test MSE:",
        f"{test_mse:.6f}"
    )

    print(
        "Model:",
        model_path
    )

    print(
        "History:",
        history_path
    )

    print(
        "=" * 78
    )


if __name__ == "__main__":

    main()