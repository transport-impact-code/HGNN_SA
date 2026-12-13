# -*- coding: utf-8 -*-

"""
============================================================
Candidate Ranking Evaluation
Unified Graph-Hypergraph Surrogate
============================================================

Paper terminology:
    HGNN surrogate

Actual model:
    HybridGraphHypergraphPredictor

Evaluation protocol:
    - same instance-level split as training
    - CVRP20 / CVRP50 / CVRP100
    - 10 test instances per size
    - 20 states per instance
    - 100 candidates per state
    - K = 1, 5, 10, 20

Metrics:
    1. Spearman rho
    2. Kendall tau-b
    3. Recall@K
    4. Best-candidate Hit@K
    5. Regret@K

State transition:
    Randomly select one candidate as the next state.

This avoids using either:
    - surrogate best candidate
    - exact best candidate

for state generation.

Therefore, offline ranking evaluation is independent
of the evaluated surrogate.

Additional output:
    Candidate-level results are saved for visualization:
        - exact cost
        - predicted cost
        - exact rank
        - predicted rank
        - neighborhood operator
        - exact Top-10 membership
        - predicted Top-10 membership
        - Top-10 overlap
============================================================
"""

import csv
import math
import random

import numpy as np
import torch

from config import (
    GLOBAL_SEED,
    PROBLEM_SIZES,
    NUM_CANDIDATES,
    STATES_PER_INSTANCE,
    TOP_K_VALUES,
    BATCH_SIZE,
    model_path,
    RANKING_RESULT_DIR
)

from generator import (
    generate_cvrp_instance,
    build_distance_matrix
)

from cvrp import (
    generate_initial_solution,
    solution_cost,
    is_solution_feasible
)

from neighborhood import (
    relocate,
    swap,
    two_opt
)

from dataset_loader import (
    load_problem_data
)

from hgnn import (
    HybridGraphHypergraphPredictor
)


# =========================================================
# 1. Reproducibility
# =========================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# =========================================================
# 2. Generate One Neighbor
# =========================================================

def generate_one_neighbor(
    solution,
    instance,
    rng
):
    """
    Randomly apply one neighborhood operator:
        relocate
        swap
        two_opt
    """

    operator = rng.choice(
        [
            "relocate",
            "swap",
            "two_opt"
        ]
    )

    if operator == "relocate":

        candidate = relocate(
            solution=solution,
            instance=instance,
            rng=rng
        )

    elif operator == "swap":

        candidate = swap(
            solution=solution,
            instance=instance,
            rng=rng
        )

    else:

        candidate = two_opt(
            solution=solution,
            instance=instance,
            rng=rng
        )

    return (
        candidate,
        operator
    )


# =========================================================
# 3. Solution Signature
# =========================================================

def solution_signature(solution):

    return tuple(
        tuple(route)
        for route in solution
    )


# =========================================================
# 4. Generate Candidate Set
# =========================================================

def generate_candidate_set(
    current_solution,
    instance,
    rng,
    num_candidates=100,
    max_attempts=10000
):
    """
    Generate independent feasible and unique candidates
    from the same current solution.
    """

    candidates = []
    operators = []

    seen = {
        solution_signature(
            current_solution
        )
    }

    attempts = 0

    while (
        len(candidates) < num_candidates
        and
        attempts < max_attempts
    ):

        attempts += 1

        candidate, operator = generate_one_neighbor(
            solution=current_solution,
            instance=instance,
            rng=rng
        )

        if candidate is None:
            continue

        # -------------------------------------------------
        # Feasibility
        # -------------------------------------------------

        if not is_solution_feasible(
            candidate,
            instance
        ):
            continue

        # -------------------------------------------------
        # Duplicate
        # -------------------------------------------------

        signature = solution_signature(
            candidate
        )

        if signature in seen:
            continue

        seen.add(signature)

        candidates.append(candidate)
        operators.append(operator)

    if len(candidates) < num_candidates:

        print(
            f"Warning: only generated "
            f"{len(candidates)} unique candidates "
            f"after {attempts} attempts."
        )

    return (
        candidates,
        operators
    )


# =========================================================
# 5. Average Rank
# =========================================================

def rankdata_average(values):
    """
    Smaller value receives smaller rank.

    Ties use average rank.

    Example
    -------
    values:
        [10, 20, 20, 30]

    ranks:
        [1.0, 2.5, 2.5, 4.0]
    """

    values = np.asarray(
        values,
        dtype=np.float64
    )

    n = len(values)

    order = np.argsort(
        values,
        kind="mergesort"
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
            abs(
                values[order[j]]
                -
                values[order[i]]
            )
            <= 1e-12
        ):

            j += 1

        average_rank = (
            (i + 1 + j)
            /
            2.0
        )

        ranks[
            order[i:j]
        ] = average_rank

        i = j

    return ranks


# =========================================================
# 6. Spearman Correlation
# =========================================================

def calculate_spearman(
    x,
    y
):

    x = np.asarray(
        x,
        dtype=np.float64
    )

    y = np.asarray(
        y,
        dtype=np.float64
    )

    if len(x) != len(y):

        raise ValueError(
            "x and y must have the same length."
        )

    if len(x) < 2:
        return 0.0

    rank_x = rankdata_average(x)
    rank_y = rankdata_average(y)

    rank_x_centered = (
        rank_x
        -
        np.mean(rank_x)
    )

    rank_y_centered = (
        rank_y
        -
        np.mean(rank_y)
    )

    numerator = np.sum(
        rank_x_centered
        *
        rank_y_centered
    )

    denominator = np.sqrt(
        np.sum(
            rank_x_centered ** 2
        )
        *
        np.sum(
            rank_y_centered ** 2
        )
    )

    if denominator <= 1e-12:
        return 0.0

    return float(
        numerator
        /
        denominator
    )


# =========================================================
# 7. Kendall Tau-b
# =========================================================

def calculate_kendall_tau_b(
    x,
    y
):

    x = np.asarray(
        x,
        dtype=np.float64
    )

    y = np.asarray(
        y,
        dtype=np.float64
    )

    if len(x) != len(y):

        raise ValueError(
            "x and y must have the same length."
        )

    n = len(x)

    if n < 2:
        return 0.0

    concordant = 0
    discordant = 0

    tie_x_only = 0
    tie_y_only = 0

    for i in range(n - 1):

        for j in range(
            i + 1,
            n
        ):

            dx = (
                x[i]
                -
                x[j]
            )

            dy = (
                y[i]
                -
                y[j]
            )

            x_tie = (
                abs(dx)
                <= 1e-12
            )

            y_tie = (
                abs(dy)
                <= 1e-12
            )

            if (
                x_tie
                and
                y_tie
            ):
                continue

            if x_tie:

                tie_x_only += 1
                continue

            if y_tie:

                tie_y_only += 1
                continue

            if dx * dy > 0:

                concordant += 1

            else:

                discordant += 1

    numerator = (
        concordant
        -
        discordant
    )

    denominator = math.sqrt(
        (
            concordant
            +
            discordant
            +
            tie_x_only
        )
        *
        (
            concordant
            +
            discordant
            +
            tie_y_only
        )
    )

    if denominator <= 1e-12:
        return 0.0

    return float(
        numerator
        /
        denominator
    )


# =========================================================
# 8. Get Test Instance IDs
# =========================================================

def get_test_instance_ids(
    num_customers
):
    """
    Directly obtain test IDs from the SAME dataloader split
    used during surrogate training.

    This avoids manually reproducing the split logic.
    """

    data = load_problem_data(
        num_customers=num_customers,
        batch_size=BATCH_SIZE,
        seed=GLOBAL_SEED,
        num_workers=0
    )

    test_loader = data[
        "test_loader"
    ]

    dataset = test_loader.dataset

    if hasattr(
        dataset,
        "samples"
    ):

        samples = dataset.samples

    else:

        raise AttributeError(
            "test_loader.dataset does not have "
            "'samples'. Please check RouteCostDataset."
        )

    test_ids = sorted(
        set(
            int(
                sample[
                    "instance_id"
                ]
            )
            for sample in samples
        )
    )

    return test_ids


# =========================================================
# 9. Reconstruct Test Instance
# =========================================================

def reconstruct_instance(
    instance_id,
    num_customers
):
    """
    Reconstruct the original CVRP instance and
    its Euclidean distance matrix.

    Dataset generation:
        instance_seed = GLOBAL_SEED + instance_id
    """

    instance_seed = (
        GLOBAL_SEED
        +
        int(instance_id)
    )

    instance = generate_cvrp_instance(
        num_customers=num_customers,
        seed=instance_seed
    )

    distance_matrix = build_distance_matrix(
        instance
    )

    return (
        instance,
        distance_matrix
    )


# =========================================================
# 10. Route Features
# =========================================================

def build_route_features(
    instance,
    route
):
    """
    Build EXACTLY the four node features used by training:

        1. x coordinate
        2. y coordinate
        3. demand / capacity
        4. normalized route position

    Exact route:
        [0, c1, c2, ..., cm, 0]

    Model representation:
        [0, c1, c2, ..., cm]

    The duplicated terminal depot is removed.
    """

    if (
        len(route) >= 2
        and
        route[0] == 0
        and
        route[-1] == 0
    ):

        model_nodes = route[:-1]

    else:

        model_nodes = list(route)

    num_nodes = len(
        model_nodes
    )

    features = np.zeros(
        (
            num_nodes,
            4
        ),
        dtype=np.float32
    )

    number_of_customers = max(
        num_nodes - 1,
        1
    )

    for position, node in enumerate(
        model_nodes
    ):

        x_coord = float(
            instance.coordinates[
                node,
                0
            ]
        )

        y_coord = float(
            instance.coordinates[
                node,
                1
            ]
        )

        normalized_demand = float(
            instance.demands[node]
            /
            instance.capacity
        )

        if position == 0:

            normalized_position = 0.0

        else:

            normalized_position = (
                position
                /
                number_of_customers
            )

        features[
            position
        ] = np.asarray(
            [
                x_coord,
                y_coord,
                normalized_demand,
                normalized_position
            ],
            dtype=np.float32
        )

    return features


# =========================================================
# 11. Build Route Batch
# =========================================================

def build_route_batch(
    route_features
):

    batch_size = len(
        route_features
    )

    max_nodes = max(
        features.shape[0]
        for features in route_features
    )

    node_features = torch.zeros(
        (
            batch_size,
            max_nodes,
            4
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

    for i, features in enumerate(
        route_features
    ):

        number_of_nodes = (
            features.shape[0]
        )

        node_features[
            i,
            :number_of_nodes,
            :
        ] = torch.from_numpy(
            features
        )

        mask[
            i,
            :number_of_nodes
        ] = True

    return (
        node_features,
        mask
    )


# =========================================================
# 12. Predict Candidate Costs
# =========================================================

@torch.no_grad()
def predict_candidate_costs(
    model,
    candidates,
    instance,
    device,
    route_batch_size=1024
):
    """
    Route surrogate predicts route cost.

    Candidate solution prediction:

        predicted solution cost
        =
        sum(predicted route costs)

    All candidate routes are flattened and evaluated
    in large GPU batches for efficiency.
    """

    all_route_features = []

    candidate_route_indices = []

    # -----------------------------------------------------
    # Flatten routes
    # -----------------------------------------------------

    for candidate in candidates:

        indices = []

        for route in candidate:

            # Empty route [0, 0]
            if len(route) <= 2:
                continue

            features = build_route_features(
                instance=instance,
                route=route
            )

            route_index = len(
                all_route_features
            )

            all_route_features.append(
                features
            )

            indices.append(
                route_index
            )

        candidate_route_indices.append(
            indices
        )

    # -----------------------------------------------------
    # Safety
    # -----------------------------------------------------

    if len(
        all_route_features
    ) == 0:

        return np.zeros(
            len(candidates),
            dtype=np.float64
        )

    # -----------------------------------------------------
    # Route Predictions
    # -----------------------------------------------------

    route_predictions = np.zeros(
        len(
            all_route_features
        ),
        dtype=np.float64
    )

    model.eval()

    for start in range(
        0,
        len(
            all_route_features
        ),
        route_batch_size
    ):

        end = min(
            start
            +
            route_batch_size,
            len(
                all_route_features
            )
        )

        batch_features = (
            all_route_features[
                start:end
            ]
        )

        (
            node_features,
            mask
        ) = build_route_batch(
            batch_features
        )

        node_features = (
            node_features.to(
                device,
                non_blocking=True
            )
        )

        mask = (
            mask.to(
                device,
                non_blocking=True
            )
        )

        predictions = model(
            node_features=node_features,
            mask=mask
        )

        route_predictions[
            start:end
        ] = (
            predictions
            .detach()
            .cpu()
            .numpy()
        )

    # -----------------------------------------------------
    # Aggregate Route -> Solution
    # -----------------------------------------------------

    solution_predictions = []

    for indices in candidate_route_indices:

        if len(indices) == 0:

            predicted_cost = 0.0

        else:

            predicted_cost = float(
                np.sum(
                    route_predictions[
                        indices
                    ]
                )
            )

        solution_predictions.append(
            predicted_cost
        )

    return np.asarray(
        solution_predictions,
        dtype=np.float64
    )


# =========================================================
# 13. Exact Candidate Costs
# =========================================================

def calculate_exact_costs(
    candidates,
    distance_matrix
):

    exact_costs = np.asarray(
        [
            solution_cost(
                candidate,
                distance_matrix
            )
            for candidate in candidates
        ],
        dtype=np.float64
    )

    return exact_costs


# =========================================================
# 14. Ranking Metrics
# =========================================================

def calculate_ranking_metrics(
    exact_costs,
    predicted_costs,
    k_values
):

    exact_costs = np.asarray(
        exact_costs,
        dtype=np.float64
    )

    predicted_costs = np.asarray(
        predicted_costs,
        dtype=np.float64
    )

    if (
        len(exact_costs)
        !=
        len(predicted_costs)
    ):

        raise ValueError(
            "exact_costs and predicted_costs "
            "have different lengths."
        )

    metrics = {}

    # -----------------------------------------------------
    # Correlation
    # -----------------------------------------------------

    metrics[
        "spearman"
    ] = calculate_spearman(
        exact_costs,
        predicted_costs
    )

    metrics[
        "kendall"
    ] = calculate_kendall_tau_b(
        exact_costs,
        predicted_costs
    )

    # -----------------------------------------------------
    # Orders
    # -----------------------------------------------------

    exact_order = np.argsort(
        exact_costs,
        kind="mergesort"
    )

    predicted_order = np.argsort(
        predicted_costs,
        kind="mergesort"
    )

    exact_best_index = int(
        exact_order[0]
    )

    exact_best_cost = float(
        exact_costs[
            exact_best_index
        ]
    )

    # -----------------------------------------------------
    # Top-K metrics
    # -----------------------------------------------------

    for k in k_values:

        actual_k = min(
            int(k),
            len(
                exact_costs
            )
        )

        exact_top_k = set(
            exact_order[
                :actual_k
            ].tolist()
        )

        predicted_top_k_indices = (
            predicted_order[
                :actual_k
            ]
        )

        predicted_top_k = set(
            predicted_top_k_indices.tolist()
        )

        # Recall@K
        overlap = len(
            exact_top_k.intersection(
                predicted_top_k
            )
        )

        recall = (
            overlap
            /
            actual_k
        )

        metrics[
            f"recall@{k}"
        ] = float(
            recall
        )

        # Best Candidate Hit@K
        best_hit = (
            1.0
            if exact_best_index
            in predicted_top_k
            else 0.0
        )

        metrics[
            f"best_hit@{k}"
        ] = float(
            best_hit
        )

        # Regret@K
        best_selected_exact_cost = float(
            np.min(
                exact_costs[
                    predicted_top_k_indices
                ]
            )
        )

        regret = (
            (
                best_selected_exact_cost
                -
                exact_best_cost
            )
            /
            max(
                abs(
                    exact_best_cost
                ),
                1e-12
            )
        )

        metrics[
            f"regret@{k}"
        ] = float(
            regret
        )

    return metrics


# =========================================================
# 15. Build Candidate-Level Records
# =========================================================

def build_candidate_records(
    num_customers,
    instance_id,
    state_index,
    state_seed,
    candidates,
    operators,
    exact_costs,
    predicted_costs,
    top_k_visual=10
):
    """
    Build candidate-level records for visualization.

    Rank 1 = best / lowest cost.

    The records do not affect the evaluation protocol.
    They only save already-computed candidate information.
    """

    exact_costs = np.asarray(
        exact_costs,
        dtype=np.float64
    )

    predicted_costs = np.asarray(
        predicted_costs,
        dtype=np.float64
    )

    if len(exact_costs) != len(predicted_costs):

        raise ValueError(
            "Candidate-level exact/predicted "
            "cost arrays have different lengths."
        )

    if len(candidates) != len(exact_costs):

        raise ValueError(
            "Number of candidates does not match "
            "number of candidate costs."
        )

    if len(operators) != len(candidates):

        raise ValueError(
            "Number of operators does not match "
            "number of candidates."
        )

    # Average ranks, consistent with Spearman evaluation
    exact_ranks = rankdata_average(
        exact_costs
    )

    predicted_ranks = rankdata_average(
        predicted_costs
    )

    actual_k = min(
        int(top_k_visual),
        len(candidates)
    )

    exact_order = np.argsort(
        exact_costs,
        kind="mergesort"
    )

    predicted_order = np.argsort(
        predicted_costs,
        kind="mergesort"
    )

    exact_top10_indices = set(
        exact_order[
            :actual_k
        ].tolist()
    )

    predicted_top10_indices = set(
        predicted_order[
            :actual_k
        ].tolist()
    )

    records = []

    for candidate_index in range(
        len(candidates)
    ):

        exact_top10 = int(
            candidate_index
            in exact_top10_indices
        )

        predicted_top10 = int(
            candidate_index
            in predicted_top10_indices
        )

        top10_overlap = int(
            exact_top10 == 1
            and
            predicted_top10 == 1
        )

        record = {

            "problem_size":
                int(
                    num_customers
                ),

            "instance_id":
                int(
                    instance_id
                ),

            "state_index":
                int(
                    state_index
                ),

            "state_seed":
                int(
                    state_seed
                ),

            "candidate_index":
                int(
                    candidate_index
                ),

            "operator":
                str(
                    operators[
                        candidate_index
                    ]
                ),

            "exact_cost":
                float(
                    exact_costs[
                        candidate_index
                    ]
                ),

            "predicted_cost":
                float(
                    predicted_costs[
                        candidate_index
                    ]
                ),

            "exact_rank":
                float(
                    exact_ranks[
                        candidate_index
                    ]
                ),

            "predicted_rank":
                float(
                    predicted_ranks[
                        candidate_index
                    ]
                ),

            "exact_top10":
                exact_top10,

            "predicted_top10":
                predicted_top10,

            "top10_overlap":
                top10_overlap
        }

        records.append(
            record
        )

    return records


# =========================================================
# 16. Load Model
# =========================================================

def load_model(
    num_customers,
    device
):

    checkpoint_path = model_path(
        num_customers
    )

    print()
    print(
        "Loading HGNN checkpoint:"
    )
    print(
        checkpoint_path
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model_config = checkpoint.get(
        "model_config",
        {}
    )

    model = HybridGraphHypergraphPredictor(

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

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model = model.to(
        device
    )

    model.eval()

    return model


# =========================================================
# 17. Aggregate Results
# =========================================================

def aggregate_results(
    state_results,
    k_values
):

    summary = {}

    metric_names = [
        "spearman",
        "kendall"
    ]

    for k in k_values:

        metric_names.extend(
            [
                f"recall@{k}",
                f"best_hit@{k}",
                f"regret@{k}"
            ]
        )

    for metric_name in metric_names:

        values = np.asarray(
            [
                result[
                    metric_name
                ]
                for result in state_results
            ],
            dtype=np.float64
        )

        summary[
            f"{metric_name}_mean"
        ] = float(
            np.mean(
                values
            )
        )

        summary[
            f"{metric_name}_std"
        ] = float(
            np.std(
                values
            )
        )

    return summary


# =========================================================
# 18. Save Candidate-Level Results
# =========================================================

def save_candidate_results(
    num_customers,
    candidate_results
):

    output_path = (
        RANKING_RESULT_DIR
        /
        f"ranking_candidate_results_cvrp"
        f"{num_customers}.csv"
    )

    fieldnames = [
        "problem_size",
        "instance_id",
        "state_index",
        "state_seed",
        "candidate_index",
        "operator",
        "exact_cost",
        "predicted_cost",
        "exact_rank",
        "predicted_rank",
        "exact_top10",
        "predicted_top10",
        "top10_overlap"
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            candidate_results
        )

    return output_path


# =========================================================
# 19. Save State Results
# =========================================================

def save_state_results(
    num_customers,
    state_results,
    k_values
):

    output_path = (
        RANKING_RESULT_DIR
        /
        f"ranking_state_results_cvrp"
        f"{num_customers}.csv"
    )

    fieldnames = [
        "problem_size",
        "instance_id",
        "state_index",
        "num_candidates",
        "spearman",
        "kendall"
    ]

    for k in k_values:

        fieldnames.extend(
            [
                f"recall@{k}",
                f"best_hit@{k}",
                f"regret@{k}",
                f"regret@{k}_pct"
            ]
        )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in state_results:

            row = {

                "problem_size":
                    num_customers,

                "instance_id":
                    result[
                        "instance_id"
                    ],

                "state_index":
                    result[
                        "state_index"
                    ],

                "num_candidates":
                    result[
                        "num_candidates"
                    ],

                "spearman":
                    result[
                        "spearman"
                    ],

                "kendall":
                    result[
                        "kendall"
                    ]
            }

            for k in k_values:

                row[
                    f"recall@{k}"
                ] = result[
                    f"recall@{k}"
                ]

                row[
                    f"best_hit@{k}"
                ] = result[
                    f"best_hit@{k}"
                ]

                row[
                    f"regret@{k}"
                ] = result[
                    f"regret@{k}"
                ]

                row[
                    f"regret@{k}_pct"
                ] = (
                    result[
                        f"regret@{k}"
                    ]
                    *
                    100.0
                )

            writer.writerow(
                row
            )

    return output_path


# =========================================================
# 20. Save Size Summary
# =========================================================

def save_size_summary(
    num_customers,
    summary,
    number_of_states,
    k_values
):

    output_path = (
        RANKING_RESULT_DIR
        /
        f"ranking_summary_cvrp"
        f"{num_customers}.csv"
    )

    row = {

        "problem_size":
            num_customers,

        "number_of_states":
            number_of_states
    }

    row.update(
        summary
    )

    for k in k_values:

        row[
            f"regret@{k}_mean_pct"
        ] = (
            summary[
                f"regret@{k}_mean"
            ]
            *
            100.0
        )

        row[
            f"regret@{k}_std_pct"
        ] = (
            summary[
                f"regret@{k}_std"
            ]
            *
            100.0
        )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                row.keys()
            )
        )

        writer.writeheader()

        writer.writerow(
            row
        )

    return output_path


# =========================================================
# 21. Print Size Summary
# =========================================================

def print_size_summary(
    num_customers,
    summary,
    number_of_states,
    k_values
):

    print()
    print(
        "=" * 100
    )

    print(
        f"CVRP{num_customers} RANKING SUMMARY"
    )

    print(
        "=" * 100
    )

    print(
        "Total evaluated states:",
        number_of_states
    )

    print()

    print(
        "Correlation Metrics"
    )

    print(
        "-" * 70
    )

    print(
        f"Spearman : "
        f"{summary['spearman_mean']:.4f}"
        f" ± "
        f"{summary['spearman_std']:.4f}"
    )

    print(
        f"Kendall  : "
        f"{summary['kendall_mean']:.4f}"
        f" ± "
        f"{summary['kendall_std']:.4f}"
    )

    print()

    print(
        "Top-K Metrics"
    )

    print(
        "-" * 100
    )

    for k in k_values:

        print(
            f"K={k:<2d}"
            f" | Recall="
            f"{summary[f'recall@{k}_mean']:.4f}"
            f" | Hit="
            f"{summary[f'best_hit@{k}_mean']:.4f}"
            f" | Regret="
            f"{summary[f'regret@{k}_mean'] * 100.0:.4f}%"
        )

    print(
        "=" * 100
    )


# =========================================================
# 22. Run One Problem Size
# =========================================================

def run_problem_size(
    num_customers,
    device
):

    print()
    print(
        "#" * 100
    )

    print(
        f"Ranking Evaluation: CVRP{num_customers}"
    )

    print(
        "#" * 100
    )

    # -----------------------------------------------------
    # Test Instance IDs
    # -----------------------------------------------------

    test_instance_ids = get_test_instance_ids(
        num_customers
    )

    print()
    print(
        "Test instance IDs:",
        test_instance_ids
    )

    print(
        "Number of test instances:",
        len(
            test_instance_ids
        )
    )

    # -----------------------------------------------------
    # Model
    # -----------------------------------------------------

    model = load_model(
        num_customers=num_customers,
        device=device
    )

    # -----------------------------------------------------
    # Results
    # -----------------------------------------------------

    state_results = []

    # NEW:
    # Every candidate from every evaluated state
    candidate_results = []

    # -----------------------------------------------------
    # Test Instance Loop
    # -----------------------------------------------------

    for (
        test_number,
        instance_id
    ) in enumerate(
        test_instance_ids,
        start=1
    ):

        print()
        print(
            "=" * 100
        )

        print(
            f"Test instance "
            f"{test_number}/"
            f"{len(test_instance_ids)} "
            f"| ID={instance_id}"
        )

        # -------------------------------------------------
        # Reconstruct exact test instance
        # -------------------------------------------------

        (
            instance,
            distance_matrix
        ) = reconstruct_instance(
            instance_id=instance_id,
            num_customers=num_customers
        )

        # -------------------------------------------------
        # Initial feasible solution
        # -------------------------------------------------

        current_solution = generate_initial_solution(
            instance=instance,
            shuffle=True,
            seed=(
                GLOBAL_SEED
                +
                int(
                    instance_id
                )
            )
        )

        if not is_solution_feasible(
            current_solution,
            instance
        ):

            raise RuntimeError(
                f"Initial solution is infeasible: "
                f"CVRP{num_customers}, "
                f"instance {instance_id}"
            )

        # -------------------------------------------------
        # State Loop
        # -------------------------------------------------

        for state_index in range(
            STATES_PER_INSTANCE
        ):

            # ---------------------------------------------
            # Independent deterministic RNG for state
            # ---------------------------------------------

            state_seed = (
                GLOBAL_SEED
                +
                num_customers
                *
                100000
                +
                int(
                    instance_id
                )
                *
                1000
                +
                state_index
            )

            rng = random.Random(
                state_seed
            )

            # ---------------------------------------------
            # Generate candidate set
            # ---------------------------------------------

            (
                candidates,
                operators
            ) = generate_candidate_set(
                current_solution=current_solution,
                instance=instance,
                rng=rng,
                num_candidates=NUM_CANDIDATES
            )

            # ---------------------------------------------
            # Candidate safety
            # ---------------------------------------------

            if len(
                candidates
            ) < 2:

                print(
                    f"State "
                    f"{state_index + 1:02d}/"
                    f"{STATES_PER_INSTANCE} "
                    f"| too few candidates; skipped."
                )

                continue

            # ---------------------------------------------
            # Exact costs
            # ---------------------------------------------

            exact_costs = calculate_exact_costs(
                candidates=candidates,
                distance_matrix=distance_matrix
            )

            # ---------------------------------------------
            # Surrogate costs
            # ---------------------------------------------

            predicted_costs = predict_candidate_costs(
                model=model,
                candidates=candidates,
                instance=instance,
                device=device,
                route_batch_size=1024
            )

            # ---------------------------------------------
            # Metrics
            # ---------------------------------------------

            metrics = calculate_ranking_metrics(
                exact_costs=exact_costs,
                predicted_costs=predicted_costs,
                k_values=TOP_K_VALUES
            )

            # =================================================
            # NEW: Candidate-Level Records
            # =================================================

            current_candidate_records = (
                build_candidate_records(
                    num_customers=
                        num_customers,

                    instance_id=
                        instance_id,

                    state_index=
                        state_index,

                    state_seed=
                        state_seed,

                    candidates=
                        candidates,

                    operators=
                        operators,

                    exact_costs=
                        exact_costs,

                    predicted_costs=
                        predicted_costs,

                    top_k_visual=
                        10
                )
            )

            candidate_results.extend(
                current_candidate_records
            )

            # ---------------------------------------------
            # State-level Record
            # ---------------------------------------------

            result = {

                "instance_id":
                    int(
                        instance_id
                    ),

                "state_index":
                    state_index,

                "num_candidates":
                    len(
                        candidates
                    ),

                **metrics
            }

            state_results.append(
                result
            )

            # ---------------------------------------------
            # Progress
            # ---------------------------------------------

            print(
                f"State "
                f"{state_index + 1:02d}/"
                f"{STATES_PER_INSTANCE}"
                f" | N="
                f"{len(candidates):3d}"
                f" | rho="
                f"{metrics['spearman']:.3f}"
                f" | tau="
                f"{metrics['kendall']:.3f}"
                f" | Recall@10="
                f"{metrics['recall@10']:.3f}"
                f" | Hit@10="
                f"{metrics['best_hit@10']:.0f}"
                f" | Regret@10="
                f"{metrics['regret@10'] * 100.0:.4f}%"
            )

            # =================================================
            # Advance Current State
            # =================================================
            #
            # Follow original experiment:
            #
            # randomly select one candidate
            # as next state.
            #
            # No HGNN selection.
            # No exact-best selection.
            # =================================================

            current_solution = rng.choice(
                candidates
            )

            # ---------------------------------------------
            # Safety
            # ---------------------------------------------

            if not is_solution_feasible(
                current_solution,
                instance
            ):

                raise RuntimeError(
                    "Randomly selected next "
                    "state is infeasible."
                )

    # =====================================================
    # Aggregate
    # =====================================================

    if len(
        state_results
    ) == 0:

        raise RuntimeError(
            f"No ranking results generated "
            f"for CVRP{num_customers}."
        )

    summary = aggregate_results(
        state_results=state_results,
        k_values=TOP_K_VALUES
    )

    # =====================================================
    # Save
    # =====================================================

    candidate_path = save_candidate_results(
        num_customers=num_customers,
        candidate_results=candidate_results
    )

    state_path = save_state_results(
        num_customers=num_customers,
        state_results=state_results,
        k_values=TOP_K_VALUES
    )

    summary_path = save_size_summary(
        num_customers=num_customers,
        summary=summary,
        number_of_states=len(
            state_results
        ),
        k_values=TOP_K_VALUES
    )

    # =====================================================
    # Print
    # =====================================================

    print_size_summary(
        num_customers=num_customers,
        summary=summary,
        number_of_states=len(
            state_results
        ),
        k_values=TOP_K_VALUES
    )

    print()

    print(
        "Candidate-level results:"
    )

    print(
        candidate_path
    )

    print(
        "Candidate-level rows:",
        len(
            candidate_results
        )
    )

    print()

    print(
        "State-level results:"
    )

    print(
        state_path
    )

    print()

    print(
        "Summary:"
    )

    print(
        summary_path
    )

    return {

        "problem_size":
            num_customers,

        "number_of_states":
            len(
                state_results
            ),

        **summary
    }


# =========================================================
# 23. Save Overall Summary
# =========================================================

def save_overall_summary(
    all_results
):

    output_path = (
        RANKING_RESULT_DIR
        /
        "ranking_summary_all.csv"
    )

    fieldnames = list(
        all_results[
            0
        ].keys()
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            all_results
        )

    return output_path


# =========================================================
# 24. Final Main Table
# =========================================================

def print_final_table(
    all_results
):

    print()
    print(
        "=" * 105
    )

    print(
        "FINAL CANDIDATE RANKING PERFORMANCE"
    )

    print(
        "=" * 105
    )

    print(
        f"{'Size':<12}"
        f"{'Spearman':>14}"
        f"{'Kendall':>14}"
        f"{'Recall@10':>14}"
        f"{'Hit@10':>12}"
        f"{'Regret@10':>16}"
    )

    print(
        "-" * 82
    )

    for result in all_results:

        size_name = (
            f"CVRP"
            f"{result['problem_size']}"
        )

        print(
            f"{size_name:<12}"
            f"{result['spearman_mean']:>14.4f}"
            f"{result['kendall_mean']:>14.4f}"
            f"{result['recall@10_mean']:>14.4f}"
            f"{result['best_hit@10_mean']:>12.4f}"
            f"{result['regret@10_mean'] * 100.0:>15.4f}%"
        )

    print(
        "=" * 105
    )


# =========================================================
# 25. Main
# =========================================================

if __name__ == "__main__":

    # -----------------------------------------------------
    # Seed
    # -----------------------------------------------------

    set_seed(
        GLOBAL_SEED
    )

    # -----------------------------------------------------
    # Output Directory
    # -----------------------------------------------------

    RANKING_RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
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
        "=" * 100
    )

    print(
        "Candidate Ranking Evaluation"
    )

    print(
        "=" * 100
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

    print(
        "Problem sizes:",
        PROBLEM_SIZES
    )

    print(
        "Candidates per state:",
        NUM_CANDIDATES
    )

    print(
        "States per test instance:",
        STATES_PER_INSTANCE
    )

    print(
        "K values:",
        TOP_K_VALUES
    )

    print()
    print(
        "Candidate-level visualization output: ENABLED"
    )

    # -----------------------------------------------------
    # Run
    # -----------------------------------------------------

    all_results = []

    for num_customers in PROBLEM_SIZES:

        result = run_problem_size(
            num_customers=num_customers,
            device=device
        )

        all_results.append(
            result
        )

    # -----------------------------------------------------
    # Overall Summary
    # -----------------------------------------------------

    overall_path = save_overall_summary(
        all_results
    )

    # -----------------------------------------------------
    # Final Main Table
    # -----------------------------------------------------

    print_final_table(
        all_results
    )

    print()

    print(
        "Overall summary saved to:"
    )

    print(
        overall_path
    )

    print()
    print(
        "=" * 100
    )

    print(
        "Candidate-level ranking data successfully generated."
    )

    print(
        "Expected output files:"
    )

    for num_customers in PROBLEM_SIZES:

        print(
            RANKING_RESULT_DIR
            /
            f"ranking_candidate_results_cvrp"
            f"{num_customers}.csv"
        )

    print(
        "=" * 100
    )