# -*- coding: utf-8 -*-

import csv
import math

import numpy as np
import torch

from config import (
    GLOBAL_SEED,
    PROBLEM_SIZES,
    BATCH_SIZE,
    model_path,
    PREDICTION_RESULT_DIR
)

from dataset_loader import (
    load_problem_data
)

from hgnn import (
    HybridGraphHypergraphPredictor
)


# =========================================================
# 1. Average Rank
# =========================================================

def average_rank(
    values
):
    """
    Calculate ranks with average ranks for ties.

    Example
    -------
    values:
        [10, 20, 20, 30]

    ranks:
        [1.0, 2.5, 2.5, 4.0]

    This is the ranking convention used by Spearman
    correlation when ties are present.
    """

    values = np.asarray(
        values,
        dtype=np.float64
    )

    n = len(
        values
    )

    order = np.argsort(
        values,
        kind="mergesort"
    )

    sorted_values = (
        values[
            order
        ]
    )

    ranks = np.empty(
        n,
        dtype=np.float64
    )

    i = 0

    while i < n:

        j = i + 1

        while (
            j < n
            and
            sorted_values[j]
            ==
            sorted_values[i]
        ):

            j += 1

        # Rank starts from 1 rather than 0
        #
        # positions:
        # i ... j-1
        #
        # corresponding ranks:
        # i+1 ... j
        #
        # average =
        # ((i+1) + j) / 2
        #

        average = (
            (i + 1)
            +
            j
        ) / 2.0

        ranks[
            order[
                i:j
            ]
        ] = average

        i = j

    return ranks


# =========================================================
# 2. Pearson Correlation
# =========================================================

def pearson_correlation(
    x,
    y
):
    """
    Pearson correlation coefficient.
    """

    x = np.asarray(
        x,
        dtype=np.float64
    )

    y = np.asarray(
        y,
        dtype=np.float64
    )

    x_centered = (
        x
        -
        np.mean(
            x
        )
    )

    y_centered = (
        y
        -
        np.mean(
            y
        )
    )

    numerator = np.sum(
        x_centered
        *
        y_centered
    )

    denominator = math.sqrt(

        np.sum(
            x_centered ** 2
        )

        *

        np.sum(
            y_centered ** 2
        )
    )

    if denominator <= 1e-12:

        return float(
            "nan"
        )

    return float(
        numerator
        /
        denominator
    )


# =========================================================
# 3. Spearman Correlation
# =========================================================

def spearman_correlation(
    y_true,
    y_pred
):
    """
    Spearman rank correlation.

    Spearman is calculated as Pearson correlation
    between the rank variables.

    Average ranks are used for tied observations.
    """

    true_rank = average_rank(
        y_true
    )

    pred_rank = average_rank(
        y_pred
    )

    return pearson_correlation(
        true_rank,
        pred_rank
    )


# =========================================================
# 4. Metrics
# =========================================================

def calculate_metrics(
    y_true,
    y_pred
):

    y_true = np.asarray(
        y_true,
        dtype=np.float64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64
    )

    # -----------------------------------------------------
    # MAE
    # -----------------------------------------------------

    mae = np.mean(
        np.abs(
            y_true
            -
            y_pred
        )
    )

    # -----------------------------------------------------
    # MSE
    # -----------------------------------------------------

    mse = np.mean(
        (
            y_true
            -
            y_pred
        ) ** 2
    )

    # -----------------------------------------------------
    # RMSE
    # -----------------------------------------------------

    rmse = math.sqrt(
        mse
    )

    # -----------------------------------------------------
    # R2
    # -----------------------------------------------------

    residual_sum = np.sum(
        (
            y_true
            -
            y_pred
        ) ** 2
    )

    total_sum = np.sum(
        (
            y_true
            -
            np.mean(
                y_true
            )
        ) ** 2
    )

    if total_sum <= 1e-12:

        r2 = float(
            "nan"
        )

    else:

        r2 = (
            1.0
            -
            residual_sum
            /
            total_sum
        )

    # -----------------------------------------------------
    # Spearman
    # -----------------------------------------------------

    spearman = (
        spearman_correlation(
            y_true,
            y_pred
        )
    )

    return {

        "mae":
            float(
                mae
            ),

        "mse":
            float(
                mse
            ),

        "rmse":
            float(
                rmse
            ),

        "r2":
            float(
                r2
            ),

        "spearman":
            float(
                spearman
            )
    }


# =========================================================
# 5. Load Best Model
# =========================================================

def load_best_model(
    num_customers,
    device
):

    checkpoint_path = (
        model_path(
            num_customers
        )
    )

    print(
        "Loading model:"
    )

    print(
        checkpoint_path
    )

    checkpoint = torch.load(

        checkpoint_path,

        map_location=
            device
    )

    model_config = checkpoint.get(
        "model_config",
        {}
    )

    model = (
        HybridGraphHypergraphPredictor(

            input_dim=
                model_config.get(
                    "input_dim",
                    4
                ),

            hidden_dim=
                model_config.get(
                    "hidden_dim",
                    128
                ),

            num_layers=
                model_config.get(
                    "num_layers",
                    3
                ),

            mlp_hidden_dim=
                model_config.get(
                    "mlp_hidden_dim",
                    256
                ),

            dropout=
                model_config.get(
                    "dropout",
                    0.1
                )
        )
        .to(
            device
        )
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    return (
        model,
        checkpoint
    )


# =========================================================
# 6. Predict Test Set
# =========================================================

@torch.no_grad()
def predict_test_set(
    model,
    test_loader,
    device
):

    all_true = []

    all_pred = []

    all_instance_ids = []

    all_routes = []

    for batch in test_loader:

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

        true_cost = (
            batch[
                "cost"
            ]
            .to(
                device,
                non_blocking=True
            )
        )

        predicted_cost = model(

            node_features=
                node_features,

            mask=
                mask
        )

        all_true.extend(

            true_cost
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

        all_pred.extend(

            predicted_cost
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

        # -------------------------------------------------
        # Instance IDs
        # -------------------------------------------------

        if "instance_id" in batch:

            instance_ids = (
                batch[
                    "instance_id"
                ]
            )

            if torch.is_tensor(
                instance_ids
            ):

                instance_ids = (
                    instance_ids
                    .detach()
                    .cpu()
                    .numpy()
                    .tolist()
                )

            all_instance_ids.extend(
                instance_ids
            )

        # -------------------------------------------------
        # Routes
        # -------------------------------------------------

        if "route" in batch:

            all_routes.extend(
                batch[
                    "route"
                ]
            )

    return {

        "y_true":
            np.asarray(
                all_true,
                dtype=np.float64
            ),

        "y_pred":
            np.asarray(
                all_pred,
                dtype=np.float64
            ),

        "instance_ids":
            all_instance_ids,

        "routes":
            all_routes
    }


# =========================================================
# 7. Save Predictions
# =========================================================

def save_predictions(
    num_customers,
    prediction_data
):

    PREDICTION_RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (

        PREDICTION_RESULT_DIR
        /
        f"prediction_cvrp{num_customers}.csv"
    )

    y_true = (
        prediction_data[
            "y_true"
        ]
    )

    y_pred = (
        prediction_data[
            "y_pred"
        ]
    )

    instance_ids = (
        prediction_data[
            "instance_ids"
        ]
    )

    routes = (
        prediction_data[
            "routes"
        ]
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
                "sample_id",
                "instance_id",
                "true_cost",
                "predicted_cost",
                "absolute_error",
                "route"
            ]
        )

        for i in range(
            len(
                y_true
            )
        ):

            instance_id = (

                instance_ids[i]

                if i
                <
                len(
                    instance_ids
                )

                else ""
            )

            route = (

                routes[i]

                if i
                <
                len(
                    routes
                )

                else ""
            )

            writer.writerow(
                [
                    i,

                    instance_id,

                    y_true[i],

                    y_pred[i],

                    abs(
                        y_true[i]
                        -
                        y_pred[i]
                    ),

                    route
                ]
            )

    return output_path


# =========================================================
# 8. Evaluate One Problem Size
# =========================================================

def evaluate_problem_size(
    num_customers
):

    print()

    print(
        "=" * 78
    )

    print(
        f"Evaluating CVRP{num_customers}"
    )

    print(
        "=" * 78
    )

    # -----------------------------------------------------
    # Device
    # -----------------------------------------------------

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )

    print(
        "Device:",
        device
    )

    # -----------------------------------------------------
    # Dataset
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

    test_loader = (
        data[
            "test_loader"
        ]
    )

    # -----------------------------------------------------
    # Model
    # -----------------------------------------------------

    (
        model,
        checkpoint
    ) = load_best_model(

        num_customers=
            num_customers,

        device=
            device
    )

    # -----------------------------------------------------
    # Prediction
    # -----------------------------------------------------

    prediction_data = (
        predict_test_set(

            model=
                model,

            test_loader=
                test_loader,

            device=
                device
        )
    )

    # -----------------------------------------------------
    # Metrics
    # -----------------------------------------------------

    metrics = (
        calculate_metrics(

            y_true=
                prediction_data[
                    "y_true"
                ],

            y_pred=
                prediction_data[
                    "y_pred"
                ]
        )
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    prediction_path = (
        save_predictions(

            num_customers=
                num_customers,

            prediction_data=
                prediction_data
        )
    )

    # -----------------------------------------------------
    # Output
    # -----------------------------------------------------

    print()

    print(
        "Number of test samples:",
        len(
            prediction_data[
                "y_true"
            ]
        )
    )

    print(
        "Best epoch:",
        checkpoint.get(
            "epoch",
            "N/A"
        )
    )

    print()

    print(
        f"MAE      : "
        f"{metrics['mae']:.6f}"
    )

    print(
        f"RMSE     : "
        f"{metrics['rmse']:.6f}"
    )

    print(
        f"R²       : "
        f"{metrics['r2']:.6f}"
    )

    print(
        f"Spearman : "
        f"{metrics['spearman']:.6f}"
    )

    print()

    print(
        "Prediction file:"
    )

    print(
        prediction_path
    )

    return {

        "problem_size":
            num_customers,

        **metrics
    }


# =========================================================
# 9. Save Summary
# =========================================================

def save_summary(
    results
):

    PREDICTION_RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (

        PREDICTION_RESULT_DIR
        /
        "prediction_summary.csv"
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
                "problem_size",
                "mae",
                "rmse",
                "r2",
                "spearman"
            ]
        )

        for result in results:

            writer.writerow(
                [
                    result[
                        "problem_size"
                    ],

                    result[
                        "mae"
                    ],

                    result[
                        "rmse"
                    ],

                    result[
                        "r2"
                    ],

                    result[
                        "spearman"
                    ]
                ]
            )

    return output_path


# =========================================================
# 10. Main
# =========================================================

if __name__ == "__main__":

    results = []

    for size in PROBLEM_SIZES:

        result = (
            evaluate_problem_size(
                size
            )
        )

        results.append(
            result
        )

    summary_path = (
        save_summary(
            results
        )
    )

    print()

    print(
        "=" * 78
    )

    print(
        "Final Prediction Performance"
    )

    print(
        "=" * 78
    )

    print(
        f"{'Size':<12}"
        f"{'MAE':>12}"
        f"{'RMSE':>12}"
        f"{'R²':>12}"
        f"{'Spearman':>14}"
    )

    print(
        "-" * 62
    )

    for result in results:

        size_name = (
            f"CVRP"
            f"{result['problem_size']}"
        )

        print(

            f"{size_name:<12}"

            f"{result['mae']:>12.4f}"

            f"{result['rmse']:>12.4f}"

            f"{result['r2']:>12.4f}"

            f"{result['spearman']:>14.4f}"
        )

    print(
        "=" * 78
    )

    print()

    print(
        "Summary saved to:"
    )

    print(
        summary_path
    )