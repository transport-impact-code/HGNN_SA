# -*- coding: utf-8 -*-

"""
HGNN-Assisted Top-K Simulated Annealing for CVRP

Project directory
-----------------
src_all/

Purpose
-------
This script implements the proposed surrogate-assisted SA.

At each search iteration:

    1. Generate 100 unique and feasible neighborhood candidates.
    2. Predict the cost of all 100 candidate solutions using the
       trained Graph-Hypergraph surrogate.
    3. Rank candidates according to predicted total solution cost.
    4. Retain only the predicted Top-K candidates.
    5. Compute exact CVRP objective values only for these K candidates.
    6. Sort the retained candidates according to exact cost.
    7. Apply the same SA acceptance rule as Full-Evaluation SA.
    8. Update the current and best solutions.

Important
---------
The surrogate is used ONLY for candidate screening.

The exact CVRP objective is still used before a candidate is accepted.

This makes the comparison with Full-Evaluation SA:

Full SA:
    100 candidates
    -> 100 exact evaluations

HGNN-SA:
    100 candidates
    -> surrogate ranking
    -> Top-10
    -> 10 exact evaluations
"""

# =========================================================
# 0. Imports
# =========================================================

import csv
import random
import time
from pathlib import Path

import numpy as np
import torch


# =========================================================
# Local imports
# =========================================================

from config import (
    GLOBAL_SEED,
    PROBLEM_SIZES,
    BATCH_SIZE,
    MODEL_DIR,
    OPTIMIZATION_RESULT_DIR,
)

from cvrp import (
    generate_initial_solution,
    solution_cost,
    is_solution_feasible,
)

import hgnn as hgnn_module


# ---------------------------------------------------------
# Reuse the EXACT search protocol from sa.py
# ---------------------------------------------------------

from sa import (
    TEST_INSTANCE_IDS,
    NUM_CANDIDATES,
    SEARCH_ITERATIONS,
    INITIAL_TEMPERATURE,
    COOLING_RATE,
    RUNS_PER_INSTANCE,
    set_seed,
    reconstruct_instance,
    generate_candidate_set,
    calculate_exact_costs,
    sa_accept,
    save_results_csv,
)


# =========================================================
# 1. HGNN-SA Configuration
# =========================================================

TOP_K = 10


# =========================================================
# 2. Device
# =========================================================

def get_device():

    if torch.cuda.is_available():

        return torch.device(
            "cuda"
        )

    return torch.device(
        "cpu"
    )


# =========================================================
# 3. Checkpoint Path
# =========================================================

def get_checkpoint_path(
    num_customers
):

    return (

        Path(
            MODEL_DIR
        )

        /
        f"best_hgnn_cvrp{num_customers}.pt"
    )


# =========================================================
# 4. Load HGNN Model
# =========================================================

def load_hgnn_model(
    num_customers,
    device
):
    """
    Load the trained Graph-Hypergraph route-cost predictor.
    """

    checkpoint_path = (
        get_checkpoint_path(
            num_customers
        )
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(

            f"Checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    print()

    print(
        "Loading HGNN checkpoint:"
    )

    print(
        checkpoint_path
    )

    # -----------------------------------------------------
    # Load checkpoint
    # -----------------------------------------------------

    try:

        checkpoint = torch.load(

            checkpoint_path,

            map_location=
                device,

            weights_only=
                False,
        )

    except TypeError:

        checkpoint = torch.load(

            checkpoint_path,

            map_location=
                device,
        )

    # -----------------------------------------------------
    # Model configuration
    # -----------------------------------------------------

    model_config = (
        checkpoint.get(
            "model_config",
            {}
        )
    )

    input_dim = int(

        model_config.get(
            "input_dim",
            4
        )
    )

    hidden_dim = int(

        model_config.get(
            "hidden_dim",
            128
        )
    )

    num_layers = int(

        model_config.get(
            "num_layers",
            3
        )
    )

    mlp_hidden_dim = int(

        model_config.get(
            "mlp_hidden_dim",
            256
        )
    )

    dropout = float(

        model_config.get(
            "dropout",
            0.1
        )
    )

    # -----------------------------------------------------
    # Resolve the final model class
    # -----------------------------------------------------

    if hasattr(

        hgnn_module,

        "HybridGraphHypergraphPredictor"

    ):

        model_class = (
            hgnn_module
            .HybridGraphHypergraphPredictor
        )

    else:

        raise RuntimeError(

            "HybridGraphHypergraphPredictor "
            "was not found in src_all/hgnn.py.\n"
            "The final unified model should be the "
            "Graph-Hypergraph dual-branch predictor."
        )

    # -----------------------------------------------------
    # Instantiate
    # -----------------------------------------------------

    model = model_class(

        input_dim=
            input_dim,

        hidden_dim=
            hidden_dim,

        num_layers=
            num_layers,

        mlp_hidden_dim=
            mlp_hidden_dim,

        dropout=
            dropout,
    )

    # -----------------------------------------------------
    # Load weights
    # -----------------------------------------------------

    if (
        isinstance(
            checkpoint,
            dict
        )
        and
        "model_state_dict"
        in checkpoint
    ):

        state_dict = (
            checkpoint[
                "model_state_dict"
            ]
        )

    else:

        state_dict = (
            checkpoint
        )

    model.load_state_dict(
        state_dict
    )

    model.to(
        device
    )

    model.eval()

    print()

    print(
        "Model configuration:"
    )

    print(
        f"  input_dim      = {input_dim}"
    )

    print(
        f"  hidden_dim     = {hidden_dim}"
    )

    print(
        f"  num_layers     = {num_layers}"
    )

    print(
        f"  mlp_hidden_dim = {mlp_hidden_dim}"
    )

    print(
        f"  dropout        = {dropout}"
    )

    return model


# =========================================================
# 5. Route -> Model Node Features
# =========================================================

def route_to_node_features(
    route,
    instance
):
    """
    Convert one exact CVRP route into the same 4-dimensional
    node representation used during surrogate training.

    Exact route:
        [0, c1, c2, ..., cm, 0]

    Model nodes:
        [0, c1, c2, ..., cm]

    The duplicated terminal depot is removed from model input,
    while the exact objective still includes the return-to-depot
    edge.

    Features:
        0: x coordinate
        1: y coordinate
        2: normalized demand = demand / capacity
        3: normalized route position

    Position:
        depot = 0
        final customer = 1
    """

    # -----------------------------------------------------
    # Remove duplicated terminal depot
    # -----------------------------------------------------

    if (
        len(route) >= 2
        and
        route[0] == 0
        and
        route[-1] == 0
    ):

        model_nodes = (
            route[:-1]
        )

    else:

        model_nodes = (
            list(
                route
            )
        )

    num_nodes = len(
        model_nodes
    )

    if num_nodes == 0:

        raise ValueError(
            "Empty route encountered."
        )

    features = np.zeros(

        (
            num_nodes,
            4
        ),

        dtype=np.float32,
    )

    # -----------------------------------------------------
    # Number of customers represented in this route
    # -----------------------------------------------------

    num_customers_in_route = max(

        num_nodes - 1,

        0,
    )

    # -----------------------------------------------------
    # Features
    # -----------------------------------------------------

    for local_index, node_id in enumerate(
        model_nodes
    ):

        node_id = int(
            node_id
        )

        # x
        features[
            local_index,
            0
        ] = float(

            instance.coordinates[
                node_id,
                0
            ]
        )

        # y
        features[
            local_index,
            1
        ] = float(

            instance.coordinates[
                node_id,
                1
            ]
        )

        # normalized demand
        features[
            local_index,
            2
        ] = float(

            instance.demands[
                node_id
            ]
            /
            instance.capacity
        )

        # normalized route position
        if local_index == 0:

            position = 0.0

        elif num_customers_in_route > 0:

            position = (

                local_index
                /
                num_customers_in_route
            )

        else:

            position = 0.0

        features[
            local_index,
            3
        ] = float(
            position
        )

    return features


# =========================================================
# 6. Flatten Candidate Solutions into Routes
# =========================================================

def flatten_candidate_routes(
    candidates,
    instance
):
    """
    Flatten all routes from all candidate solutions.

    Returns
    -------
    route_features:
        list of [L,4] arrays

    route_to_candidate:
        candidate index corresponding to each route
    """

    route_features = []

    route_to_candidate = []

    for candidate_index, solution in enumerate(
        candidates
    ):

        for route in solution:

            # Empty route protection
            if len(route) <= 2:

                continue

            features = (
                route_to_node_features(

                    route=
                        route,

                    instance=
                        instance,
                )
            )

            route_features.append(
                features
            )

            route_to_candidate.append(
                candidate_index
            )

    return (
        route_features,
        route_to_candidate,
    )


# =========================================================
# 7. Pad Route Batch
# =========================================================

def build_route_batch(
    route_features,
    device
):
    """
    Pad variable-length route feature arrays into:

        node_features:
            [B, Lmax, 4]

        mask:
            [B, Lmax]
    """

    if len(
        route_features
    ) == 0:

        raise RuntimeError(

            "No valid routes found "
            "for surrogate prediction."
        )

    batch_size = len(
        route_features
    )

    max_nodes = max(

        features.shape[0]

        for features
        in route_features
    )

    feature_dim = int(

        route_features[
            0
        ].shape[1]
    )

    node_features = np.zeros(

        (
            batch_size,
            max_nodes,
            feature_dim
        ),

        dtype=np.float32,
    )

    mask = np.zeros(

        (
            batch_size,
            max_nodes
        ),

        dtype=np.bool_,
    )

    for i, features in enumerate(
        route_features
    ):

        length = int(
            features.shape[0]
        )

        node_features[
            i,
            :length,
            :
        ] = features

        mask[
            i,
            :length
        ] = True

    node_features = torch.from_numpy(
        node_features
    ).to(
        device
    )

    mask = torch.from_numpy(
        mask
    ).to(
        device
    )

    return (
        node_features,
        mask,
    )


# =========================================================
# 8. Predict Candidate Solution Costs
# =========================================================

@torch.no_grad()
def predict_candidate_costs(
    model,
    candidates,
    instance,
    device,
    route_batch_size=BATCH_SIZE
):
    """
    Predict total solution cost for every candidate.

    Candidate predicted cost:

        C_hat(S)
        =
        sum_j C_hat(R_j)

    where all route costs are predicted by the learned
    Graph-Hypergraph surrogate.
    """

    num_candidates = len(
        candidates
    )

    if num_candidates == 0:

        return np.asarray(
            [],
            dtype=np.float64
        )

    (
        route_features,
        route_to_candidate,
    ) = flatten_candidate_routes(

        candidates=
            candidates,

        instance=
            instance,
    )

    candidate_predictions = np.zeros(

        num_candidates,

        dtype=np.float64,
    )

    # -----------------------------------------------------
    # Predict routes in batches
    # -----------------------------------------------------

    total_routes = len(
        route_features
    )

    for start in range(
        0,
        total_routes,
        route_batch_size
    ):

        end = min(

            start
            +
            route_batch_size,

            total_routes
        )

        batch_features = (
            route_features[
                start:end
            ]
        )

        (
            node_features,
            mask,
        ) = build_route_batch(

            route_features=
                batch_features,

            device=
                device,
        )

        # -------------------------------------------------
        # Positional model call is intentional.
        # -------------------------------------------------

        predictions = model(

            node_features,

            mask
        )

        predictions = (

            predictions
            .reshape(-1)
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        # -------------------------------------------------
        # Sum route predictions to solution prediction
        # -------------------------------------------------

        for local_index, prediction in enumerate(
            predictions
        ):

            global_route_index = (

                start
                +
                local_index
            )

            candidate_index = int(

                route_to_candidate[
                    global_route_index
                ]
            )

            candidate_predictions[
                candidate_index
            ] += float(
                prediction
            )

    # -----------------------------------------------------
    # Safety
    # -----------------------------------------------------

    if not np.all(
        np.isfinite(
            candidate_predictions
        )
    ):

        raise RuntimeError(

            "Non-finite surrogate candidate "
            "predictions detected."
        )

    return candidate_predictions


# =========================================================
# 9. Run HGNN-Assisted SA
# =========================================================

def run_hgnn_sa(
    instance,
    distance_matrix,
    initial_solution,
    model,
    device,
    num_candidates=NUM_CANDIDATES,
    top_k=TOP_K,
    iterations=SEARCH_ITERATIONS,
    initial_temperature=INITIAL_TEMPERATURE,
    cooling_rate=COOLING_RATE,
    verbose=False
):
    """
    HGNN-assisted Top-K SA.

    Difference from Full SA
    -----------------------
    Full SA:
        exact-evaluate all N candidates

    HGNN-SA:
        surrogate-rank all N candidates
        exact-evaluate only Top-K
    """

    # =====================================================
    # Initial state
    # =====================================================

    current_solution = [

        list(route)

        for route
        in initial_solution
    ]

    current_cost = float(

        solution_cost(

            current_solution,

            distance_matrix,
        )
    )

    best_solution = [

        list(route)

        for route
        in current_solution
    ]

    best_cost = float(
        current_cost
    )

    initial_cost = float(
        current_cost
    )

    temperature = float(
        initial_temperature
    )

    # =====================================================
    # Counters
    # =====================================================

    exact_evaluations = 0

    surrogate_evaluations = 0

    accepted_moves = 0

    improving_accepted_moves = 0

    worsening_accepted_moves = 0

    failed_neighborhoods = 0

    total_candidates_generated = 0

    total_generation_attempts = 0

    best_iteration = 0

    # -----------------------------------------------------
    # Timing components
    # -----------------------------------------------------

    total_surrogate_time = 0.0

    total_exact_time = 0.0

    total_candidate_generation_time = 0.0

    # -----------------------------------------------------
    # Search history
    # -----------------------------------------------------

    history = []

    search_start_time = (
        time.perf_counter()
    )

    # =====================================================
    # Main Search
    # =====================================================

    for iteration in range(
        1,
        iterations + 1
    ):

        # =================================================
        # 1. Generate candidates
        # =================================================

        generation_start = (
            time.perf_counter()
        )

        (
            candidates,
            operators,
            attempts,
        ) = generate_candidate_set(

            current_solution=
                current_solution,

            instance=
                instance,

            num_candidates=
                num_candidates,
        )

        total_candidate_generation_time += (

            time.perf_counter()
            -
            generation_start
        )

        total_generation_attempts += (
            attempts
        )

        total_candidates_generated += (
            len(
                candidates
            )
        )

        if len(
            candidates
        ) == 0:

            failed_neighborhoods += 1

            temperature *= (
                cooling_rate
            )

            continue

        # =================================================
        # 2. Surrogate prediction for ALL candidates
        # =================================================

        surrogate_start = (
            time.perf_counter()
        )

        predicted_costs = (
            predict_candidate_costs(

                model=
                    model,

                candidates=
                    candidates,

                instance=
                    instance,

                device=
                    device,
            )
        )

        # CUDA synchronization for fair timing
        if (
            device.type
            ==
            "cuda"
        ):

            torch.cuda.synchronize()

        surrogate_elapsed = (

            time.perf_counter()
            -
            surrogate_start
        )

        total_surrogate_time += (
            surrogate_elapsed
        )

        surrogate_evaluations += (
            len(
                candidates
            )
        )

        # =================================================
        # 3. Select predicted Top-K
        # =================================================

        actual_k = min(

            int(
                top_k
            ),

            len(
                candidates
            )
        )

        predicted_order = np.argsort(
            predicted_costs
        )

        retained_indices = (

            predicted_order[
                :actual_k
            ]
        )

        retained_candidates = [

            candidates[
                int(index)
            ]

            for index
            in retained_indices
        ]

        retained_predicted_costs = np.asarray(

            [
                predicted_costs[
                    int(index)
                ]

                for index
                in retained_indices
            ],

            dtype=np.float64,
        )

        # =================================================
        # 4. Exact evaluation ONLY for Top-K
        # =================================================

        exact_start = (
            time.perf_counter()
        )

        exact_costs = (
            calculate_exact_costs(

                candidates=
                    retained_candidates,

                distance_matrix=
                    distance_matrix,
            )
        )

        total_exact_time += (

            time.perf_counter()
            -
            exact_start
        )

        exact_evaluations += (
            len(
                retained_candidates
            )
        )

        # =================================================
        # 5. Order retained candidates by EXACT cost
        # =================================================

        exact_order = np.argsort(
            exact_costs
        )

        accepted = False

        accepted_cost = float(
            current_cost
        )

        accepted_local_index = None

        accepted_original_index = None

        # =================================================
        # 6. Same SA acceptance as Full SA
        # =================================================

        for local_index in exact_order:

            local_index = int(
                local_index
            )

            candidate_cost = float(

                exact_costs[
                    local_index
                ]
            )

            if sa_accept(

                current_cost=
                    current_cost,

                candidate_cost=
                    candidate_cost,

                temperature=
                    temperature,
            ):

                delta = (

                    candidate_cost
                    -
                    current_cost
                )

                current_solution = [

                    list(route)

                    for route
                    in retained_candidates[
                        local_index
                    ]
                ]

                current_cost = float(
                    candidate_cost
                )

                accepted_cost = float(
                    candidate_cost
                )

                accepted_local_index = (
                    local_index
                )

                accepted_original_index = int(

                    retained_indices[
                        local_index
                    ]
                )

                accepted_moves += 1

                if delta <= 0.0:

                    improving_accepted_moves += 1

                else:

                    worsening_accepted_moves += 1

                accepted = True

                break

        # =================================================
        # 7. Best-so-far
        # =================================================

        if (
            accepted
            and
            current_cost
            <
            best_cost
        ):

            best_cost = float(
                current_cost
            )

            best_solution = [

                list(route)

                for route
                in current_solution
            ]

            best_iteration = (
                iteration
            )

        # =================================================
        # 8. Diagnostic values
        # =================================================

        retained_best_exact = float(

            np.min(
                exact_costs
            )
        )

        retained_best_predicted = float(

            np.min(
                retained_predicted_costs
            )
        )

        # =================================================
        # 9. History
        # =================================================

        history.append(
            {
                "iteration":
                    iteration,

                "temperature":
                    temperature,

                "num_candidates":
                    len(
                        candidates
                    ),

                "top_k":
                    actual_k,

                "current_cost":
                    current_cost,

                "best_cost":
                    best_cost,

                "retained_best_exact_cost":
                    retained_best_exact,

                "retained_best_predicted_cost":
                    retained_best_predicted,

                "accepted":
                    int(
                        accepted
                    ),

                "accepted_local_index":
                    (
                        accepted_local_index

                        if
                        accepted_local_index
                        is not None

                        else -1
                    ),

                "accepted_original_index":
                    (
                        accepted_original_index

                        if
                        accepted_original_index
                        is not None

                        else -1
                    ),

                "accepted_cost":
                    accepted_cost,

                "surrogate_evaluations_cumulative":
                    surrogate_evaluations,

                "exact_evaluations_cumulative":
                    exact_evaluations,
            }
        )

        # =================================================
        # 10. Cooling
        # =================================================

        temperature *= (
            cooling_rate
        )

        # =================================================
        # Progress
        # =================================================

        if (
            verbose
            and
            (
                iteration == 1
                or
                iteration % 50 == 0
                or
                iteration == iterations
            )
        ):

            print(

                f"Iteration "
                f"{iteration:4d}/"
                f"{iterations} | "

                f"T="
                f"{temperature:.6f} | "

                f"Current="
                f"{current_cost:.6f} | "

                f"Best="
                f"{best_cost:.6f} | "

                f"Surrogate="
                f"{surrogate_evaluations} | "

                f"Exact="
                f"{exact_evaluations}"
            )

    # =====================================================
    # 11. Runtime
    # =====================================================

    if (
        device.type
        ==
        "cuda"
    ):

        torch.cuda.synchronize()

    runtime_seconds = (

        time.perf_counter()
        -
        search_start_time
    )

    # =====================================================
    # 12. Improvement
    # =====================================================

    improvement = (

        initial_cost
        -
        best_cost
    )

    improvement_pct = (

        improvement
        /
        max(
            abs(
                initial_cost
            ),
            1e-12
        )
        *
        100.0
    )

    # =====================================================
    # 13. Exact evaluation reduction
    # =====================================================

    full_exact_reference = (

        iterations
        *
        num_candidates
    )

    exact_reduction_pct = (

        1.0
        -
        exact_evaluations
        /
        max(
            full_exact_reference,
            1
        )
    ) * 100.0

    # =====================================================
    # Result
    # =====================================================

    result = {

        "initial_cost":
            float(
                initial_cost
            ),

        "best_cost":
            float(
                best_cost
            ),

        "improvement":
            float(
                improvement
            ),

        "improvement_pct":
            float(
                improvement_pct
            ),

        "runtime_seconds":
            float(
                runtime_seconds
            ),

        "candidate_generation_time":
            float(
                total_candidate_generation_time
            ),

        "surrogate_time":
            float(
                total_surrogate_time
            ),

        "exact_time":
            float(
                total_exact_time
            ),

        "surrogate_evaluations":
            int(
                surrogate_evaluations
            ),

        "exact_evaluations":
            int(
                exact_evaluations
            ),

        "initial_exact_evaluations":
            1,

        "total_exact_evaluations":
            int(
                exact_evaluations
                +
                1
            ),

        "full_exact_reference":
            int(
                full_exact_reference
            ),

        "exact_reduction_pct":
            float(
                exact_reduction_pct
            ),

        "accepted_moves":
            int(
                accepted_moves
            ),

        "improving_accepted_moves":
            int(
                improving_accepted_moves
            ),

        "worsening_accepted_moves":
            int(
                worsening_accepted_moves
            ),

        "failed_neighborhoods":
            int(
                failed_neighborhoods
            ),

        "total_candidates_generated":
            int(
                total_candidates_generated
            ),

        "total_generation_attempts":
            int(
                total_generation_attempts
            ),

        "best_iteration":
            int(
                best_iteration
            ),

        "final_temperature":
            float(
                temperature
            ),

        "best_solution":
            best_solution,

        "history":
            history,
    }

    return result


# =========================================================
# 10. Run One Problem Size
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

        f"HGNN-ASSISTED TOP-{TOP_K} SA | "
        f"CVRP{num_customers}"
    )

    print(
        "#" * 100
    )

    print(
        "Candidates per iteration:",
        NUM_CANDIDATES,
    )

    print(
        "Top-K:",
        TOP_K,
    )

    print(
        "Iterations:",
        SEARCH_ITERATIONS,
    )

    print(
        "Full-SA exact evaluations/run:",
        NUM_CANDIDATES
        *
        SEARCH_ITERATIONS,
    )

    print(
        "HGNN-SA exact evaluations/run:",
        TOP_K
        *
        SEARCH_ITERATIONS,
    )

    print(
        "Theoretical reduction:",
        f"{(1 - TOP_K / NUM_CANDIDATES) * 100:.1f}%"
    )

    # =====================================================
    # Load model once per problem size
    # =====================================================

    model = (
        load_hgnn_model(

            num_customers=
                num_customers,

            device=
                device,
        )
    )

    rows = []

    # =====================================================
    # Test instances
    # =====================================================

    for test_index, instance_id in enumerate(

        TEST_INSTANCE_IDS,

        start=1,
    ):

        print()

        print(
            "=" * 100
        )

        print(

            f"Test instance "
            f"{test_index}/"
            f"{len(TEST_INSTANCE_IDS)} "
            f"| ID={instance_id}"
        )

        (
            instance,
            distance_matrix,
        ) = reconstruct_instance(

            instance_id=
                instance_id,

            num_customers=
                num_customers,
        )

        # =================================================
        # Repeated runs
        # =================================================

        for run_id in range(
            RUNS_PER_INSTANCE
        ):

            # -------------------------------------------------
            # EXACT SAME seed formula as Full SA
            # -------------------------------------------------

            run_seed = (

                GLOBAL_SEED
                +
                num_customers * 100000
                +
                instance_id * 1000
                +
                run_id
            )

            set_seed(
                run_seed
            )

            # -------------------------------------------------
            # Same initial solution
            # -------------------------------------------------

            initial_solution = (
                generate_initial_solution(

                    instance=
                        instance,

                    shuffle=
                        True,

                    seed=
                        run_seed,
                )
            )

            if not is_solution_feasible(

                initial_solution,

                instance,
            ):

                raise RuntimeError(

                    "Generated initial solution "
                    "is infeasible."
                )

            initial_cost_check = (
                solution_cost(

                    initial_solution,

                    distance_matrix,
                )
            )

            print()

            print(

                f"Run "
                f"{run_id + 1}/"
                f"{RUNS_PER_INSTANCE} "
                f"| seed={run_seed} "
                f"| initial="
                f"{initial_cost_check:.6f}"
            )

            # =================================================
            # Run HGNN-SA
            # =================================================

            result = (
                run_hgnn_sa(

                    instance=
                        instance,

                    distance_matrix=
                        distance_matrix,

                    initial_solution=
                        initial_solution,

                    model=
                        model,

                    device=
                        device,

                    verbose=
                        True,
                )
            )

            # =================================================
            # Store
            # =================================================

            row = {

                "problem_size":
                    num_customers,

                "instance_id":
                    instance_id,

                "run_id":
                    run_id,

                "seed":
                    run_seed,

                "method":
                    f"HGNN Top-{TOP_K} SA",

                "num_candidates":
                    NUM_CANDIDATES,

                "top_k":
                    TOP_K,

                "iterations":
                    SEARCH_ITERATIONS,

                "initial_temperature":
                    INITIAL_TEMPERATURE,

                "cooling_rate":
                    COOLING_RATE,

                "initial_cost":
                    result[
                        "initial_cost"
                    ],

                "best_cost":
                    result[
                        "best_cost"
                    ],

                "improvement":
                    result[
                        "improvement"
                    ],

                "improvement_pct":
                    result[
                        "improvement_pct"
                    ],

                "runtime_seconds":
                    result[
                        "runtime_seconds"
                    ],

                "candidate_generation_time":
                    result[
                        "candidate_generation_time"
                    ],

                "surrogate_time":
                    result[
                        "surrogate_time"
                    ],

                "exact_time":
                    result[
                        "exact_time"
                    ],

                "surrogate_evaluations":
                    result[
                        "surrogate_evaluations"
                    ],

                "exact_evaluations":
                    result[
                        "exact_evaluations"
                    ],

                "total_exact_evaluations":
                    result[
                        "total_exact_evaluations"
                    ],

                "full_exact_reference":
                    result[
                        "full_exact_reference"
                    ],

                "exact_reduction_pct":
                    result[
                        "exact_reduction_pct"
                    ],

                "accepted_moves":
                    result[
                        "accepted_moves"
                    ],

                "improving_accepted_moves":
                    result[
                        "improving_accepted_moves"
                    ],

                "worsening_accepted_moves":
                    result[
                        "worsening_accepted_moves"
                    ],

                "best_iteration":
                    result[
                        "best_iteration"
                    ],
            }

            rows.append(
                row
            )

            # =================================================
            # Run Summary
            # =================================================

            print()

            print(
                f"Initial cost       : "
                f"{result['initial_cost']:.6f}"
            )

            print(
                f"Best cost          : "
                f"{result['best_cost']:.6f}"
            )

            print(
                f"Improvement        : "
                f"{result['improvement_pct']:.4f}%"
            )

            print(
                f"Surrogate evals    : "
                f"{result['surrogate_evaluations']}"
            )

            print(
                f"Exact evaluations  : "
                f"{result['exact_evaluations']}"
            )

            print(
                f"Exact reduction    : "
                f"{result['exact_reduction_pct']:.2f}%"
            )

            print(
                f"Runtime            : "
                f"{result['runtime_seconds']:.4f} s"
            )

            print(
                f"  Generation time  : "
                f"{result['candidate_generation_time']:.4f} s"
            )

            print(
                f"  Surrogate time   : "
                f"{result['surrogate_time']:.4f} s"
            )

            print(
                f"  Exact eval time  : "
                f"{result['exact_time']:.4f} s"
            )

    # =====================================================
    # Save
    # =====================================================

    output_path = (

        Path(
            OPTIMIZATION_RESULT_DIR
        )

        /
        f"hgnn_top{TOP_K}_sa_cvrp"
        f"{num_customers}.csv"
    )

    save_results_csv(

        rows=
            rows,

        path=
            output_path,
    )

    # =====================================================
    # Summary arrays
    # =====================================================

    best_costs = np.asarray(

        [
            row[
                "best_cost"
            ]

            for row
            in rows
        ],

        dtype=np.float64,
    )

    runtimes = np.asarray(

        [
            row[
                "runtime_seconds"
            ]

            for row
            in rows
        ],

        dtype=np.float64,
    )

    exact_counts = np.asarray(

        [
            row[
                "exact_evaluations"
            ]

            for row
            in rows
        ],

        dtype=np.float64,
    )

    reduction_pcts = np.asarray(

        [
            row[
                "exact_reduction_pct"
            ]

            for row
            in rows
        ],

        dtype=np.float64,
    )

    improvement_pcts = np.asarray(

        [
            row[
                "improvement_pct"
            ]

            for row
            in rows
        ],

        dtype=np.float64,
    )

    surrogate_times = np.asarray(

        [
            row[
                "surrogate_time"
            ]

            for row
            in rows
        ],

        dtype=np.float64,
    )

    # =====================================================
    # Print size summary
    # =====================================================

    print()

    print(
        "=" * 100
    )

    print(
        f"CVRP{num_customers} "
        f"HGNN TOP-{TOP_K} SA SUMMARY"
    )

    print(
        "=" * 100
    )

    print(

        f"Best cost     : "
        f"{best_costs.mean():.6f} "
        f"± "
        f"{best_costs.std():.6f}"
    )

    print(

        f"Improvement   : "
        f"{improvement_pcts.mean():.4f}% "
        f"± "
        f"{improvement_pcts.std():.4f}%"
    )

    print(

        f"Exact evals   : "
        f"{exact_counts.mean():.1f} "
        f"± "
        f"{exact_counts.std():.1f}"
    )

    print(

        f"Exact reduction: "
        f"{reduction_pcts.mean():.2f}%"
    )

    print(

        f"Runtime       : "
        f"{runtimes.mean():.4f} "
        f"± "
        f"{runtimes.std():.4f} s"
    )

    print(

        f"Surrogate time: "
        f"{surrogate_times.mean():.4f} "
        f"± "
        f"{surrogate_times.std():.4f} s"
    )

    print()

    print(
        "Saved to:"
    )

    print(
        output_path
    )

    return rows


# =========================================================
# 11. Main
# =========================================================

def main():

    print(
        "=" * 100
    )

    print(
        f"HGNN-ASSISTED TOP-{TOP_K} "
        f"SIMULATED ANNEALING"
    )

    print(
        "=" * 100
    )

    device = (
        get_device()
    )

    print(
        "Source directory:"
    )

    print(
        Path(
            __file__
        ).resolve().parent
    )

    print()

    print(
        "Device:",
        device
    )

    if (
        device.type
        ==
        "cuda"
    ):

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            )
        )

    print()

    print(
        "Problem sizes:",
        PROBLEM_SIZES
    )

    print(
        "Test instance IDs:",
        TEST_INSTANCE_IDS
    )

    print(
        "Candidates per iteration:",
        NUM_CANDIDATES
    )

    print(
        "Top-K:",
        TOP_K
    )

    print(
        "Search iterations:",
        SEARCH_ITERATIONS
    )

    print()

    print(
        "Full-SA exact evaluations/run:",
        NUM_CANDIDATES
        *
        SEARCH_ITERATIONS
    )

    print(
        "HGNN-SA exact evaluations/run:",
        TOP_K
        *
        SEARCH_ITERATIONS
    )

    print(
        "Theoretical exact-evaluation reduction:",
        f"{(1 - TOP_K / NUM_CANDIDATES) * 100:.1f}%"
    )

    # =====================================================
    # Run all scales
    # =====================================================

    all_rows = []

    for num_customers in PROBLEM_SIZES:

        rows = (
            run_problem_size(

                num_customers=
                    num_customers,

                device=
                    device,
            )
        )

        all_rows.extend(
            rows
        )

    # =====================================================
    # Save combined
    # =====================================================

    combined_path = (

        Path(
            OPTIMIZATION_RESULT_DIR
        )

        /
        f"hgnn_top{TOP_K}_sa_all_sizes.csv"
    )

    save_results_csv(

        rows=
            all_rows,

        path=
            combined_path,
    )

    # =====================================================
    # Final comparison-ready summary
    # =====================================================

    print()

    print(
        "=" * 100
    )

    print(
        "HGNN-SA FINISHED"
    )

    print(
        "=" * 100
    )

    print()

    print(
        "Combined results:"
    )

    print(
        combined_path
    )


# =========================================================
# 12. Entry
# =========================================================

if __name__ == "__main__":

    main()