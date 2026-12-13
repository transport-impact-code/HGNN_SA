# -*- coding: utf-8 -*-

"""
Structural Ablation Study for Surrogate-Assisted SA

Project
-------
src_all/

Purpose
-------
Evaluate the optimization-level contribution of the two
structural branches of the proposed Graph-Hypergraph
surrogate.

Variants
--------
1. w/o HG
   Graph-only surrogate

2. w/o Graph
   Hypergraph-only surrogate

Search protocol
---------------
The search protocol is IDENTICAL to the formal HGNN Top-10 SA:

    current solution
        ->
    generate 100 feasible unique candidates
        ->
    surrogate ranks all 100 candidates
        ->
    retain predicted Top-10
        ->
    exact-evaluate Top-10
        ->
    sort retained candidates by exact cost
        ->
    same SA acceptance rule

Only the surrogate architecture changes.

Experiment
----------
CVRP50
10 held-out test instances
5 repeated runs per instance
500 iterations per run
100 candidates per iteration
Top-K = 10

Therefore:

    50 runs per variant
    5,000 exact candidate evaluations per run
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
# Local Imports
# =========================================================

from config import (
    GLOBAL_SEED,
    BATCH_SIZE,
    MODEL_DIR,
    RESULT_DIR,
)

from cvrp import (
    generate_initial_solution,
    solution_cost,
    is_solution_feasible,
)

from ablation_models import (
    GraphOnlyPredictor,
    HypergraphOnlyPredictor,
)

# ---------------------------------------------------------
# Reuse EXACTLY the same search protocol as formal SA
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
)


# =========================================================
# 1. Experiment Configuration
# =========================================================

PROBLEM_SIZE = 50

TOP_K = 10


ABLATION_VARIANTS = {

    "no_hg": {

        "display_name":
            "w/o HG (Graph-only)",

        "method_name":
            "Graph-only Top-10 SA",

        "model_class":
            GraphOnlyPredictor,

        "checkpoint":
            (
                Path(MODEL_DIR)
                /
                "best_ablation_no_hg_cvrp50.pt"
            ),
    },

    "no_graph": {

        "display_name":
            "w/o Graph (Hypergraph-only)",

        "method_name":
            "Hypergraph-only Top-10 SA",

        "model_class":
            HypergraphOnlyPredictor,

        "checkpoint":
            (
                Path(MODEL_DIR)
                /
                "best_ablation_no_graph_cvrp50.pt"
            ),
    },
}


# =========================================================
# 2. Output Directory
# =========================================================

ABLATION_RESULT_DIR = (
    Path(RESULT_DIR)
    /
    "ablation"
    /
    "optimization"
)

ABLATION_RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# 3. Device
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
# 4. Load Ablation Model
# =========================================================

def load_ablation_model(
    variant_config,
    device
):
    """
    Load one trained structural ablation model.
    """

    checkpoint_path = (
        variant_config[
            "checkpoint"
        ]
    )

    model_class = (
        variant_config[
            "model_class"
        ]
    )

    display_name = (
        variant_config[
            "display_name"
        ]
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(

            f"Checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    print()

    print(
        "Loading ablation model:"
    )

    print(
        display_name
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
    # Configuration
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
    # Instantiate corresponding ablation model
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

        state_dict = checkpoint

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
        f"  class          = "
        f"{model.__class__.__name__}"
    )

    print(
        f"  input_dim      = "
        f"{input_dim}"
    )

    print(
        f"  hidden_dim     = "
        f"{hidden_dim}"
    )

    print(
        f"  num_layers     = "
        f"{num_layers}"
    )

    print(
        f"  mlp_hidden_dim = "
        f"{mlp_hidden_dim}"
    )

    print(
        f"  dropout        = "
        f"{dropout}"
    )

    return model


# =========================================================
# 5. Route -> Node Features
# =========================================================

def route_to_node_features(
    route,
    instance
):
    """
    Convert an exact CVRP route to the same node features
    used during surrogate training.

    Exact route:
        [0, c1, c2, ..., cm, 0]

    Model input:
        [0, c1, c2, ..., cm]

    Features:
        0: x coordinate
        1: y coordinate
        2: demand / capacity
        3: normalized route position
    """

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
            list(route)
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

    num_customers_in_route = max(

        num_nodes - 1,

        0,
    )

    for (
        local_index,
        node_id
    ) in enumerate(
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

        elif (
            num_customers_in_route
            >
            0
        ):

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
# 6. Flatten Candidate Routes
# =========================================================

def flatten_candidate_routes(
    candidates,
    instance
):

    route_features = []

    route_to_candidate = []

    for (
        candidate_index,
        solution
    ) in enumerate(
        candidates
    ):

        for route in solution:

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
# 7. Build Padded Route Batch
# =========================================================

def build_route_batch(
    route_features,
    device
):

    if len(
        route_features
    ) == 0:

        raise RuntimeError(
            "No valid routes found."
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

    node_features = (
        torch.from_numpy(
            node_features
        )
        .to(device)
    )

    mask = (
        torch.from_numpy(
            mask
        )
        .to(device)
    )

    return (
        node_features,
        mask,
    )


# =========================================================
# 8. Predict Candidate Costs
# =========================================================

@torch.no_grad()
def predict_candidate_costs(
    model,
    candidates,
    instance,
    device,
    route_batch_size=BATCH_SIZE
):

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

        for (
            local_index,
            prediction
        ) in enumerate(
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

    if not np.all(
        np.isfinite(
            candidate_predictions
        )
    ):

        raise RuntimeError(
            "Non-finite surrogate predictions detected."
        )

    return candidate_predictions


# =========================================================
# 9. Run One Ablation SA Search
# =========================================================

def run_ablation_sa(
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

    # =====================================================
    # Initial State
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
    # Timing
    # -----------------------------------------------------

    total_surrogate_time = 0.0

    total_exact_time = 0.0

    total_candidate_generation_time = 0.0

    search_start_time = (
        time.perf_counter()
    )

    # =====================================================
    # Search
    # =====================================================

    for iteration in range(
        1,
        iterations + 1
    ):

        # -------------------------------------------------
        # 1. Generate the same candidate neighborhood
        # -------------------------------------------------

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
            len(candidates)
        )

        if len(
            candidates
        ) == 0:

            failed_neighborhoods += 1

            temperature *= (
                cooling_rate
            )

            continue

        # -------------------------------------------------
        # 2. Predict all candidates
        # -------------------------------------------------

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

        if device.type == "cuda":

            torch.cuda.synchronize()

        total_surrogate_time += (

            time.perf_counter()
            -
            surrogate_start
        )

        surrogate_evaluations += (
            len(candidates)
        )

        # -------------------------------------------------
        # 3. Top-K according to surrogate
        # -------------------------------------------------

        actual_k = min(

            int(top_k),

            len(candidates)
        )

        predicted_order = (
            np.argsort(
                predicted_costs
            )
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

        # -------------------------------------------------
        # 4. Exact evaluation only for retained candidates
        # -------------------------------------------------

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

        # -------------------------------------------------
        # 5. Same exact-cost ordering
        # -------------------------------------------------

        exact_order = (
            np.argsort(
                exact_costs
            )
        )

        accepted = False

        # -------------------------------------------------
        # 6. Same SA acceptance
        # -------------------------------------------------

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

                accepted_moves += 1

                if delta <= 0.0:

                    improving_accepted_moves += 1

                else:

                    worsening_accepted_moves += 1

                accepted = True

                break

        # -------------------------------------------------
        # 7. Best-so-far
        # -------------------------------------------------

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

        # -------------------------------------------------
        # 8. Cooling
        # -------------------------------------------------

        temperature *= (
            cooling_rate
        )

        # -------------------------------------------------
        # Progress
        # -------------------------------------------------

        if (
            verbose
            and
            (
                iteration == 1
                or
                iteration % 100 == 0
                or
                iteration == iterations
            )
        ):

            print(

                f"Iteration "
                f"{iteration:4d}/"
                f"{iterations}"
                f" | "
                f"Current="
                f"{current_cost:.6f}"
                f" | "
                f"Best="
                f"{best_cost:.6f}"
                f" | "
                f"Exact="
                f"{exact_evaluations}"
            )

    # =====================================================
    # Runtime
    # =====================================================

    if device.type == "cuda":

        torch.cuda.synchronize()

    runtime_seconds = (

        time.perf_counter()
        -
        search_start_time
    )

    # =====================================================
    # Summary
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
            abs(initial_cost),
            1e-12
        )
        *
        100.0
    )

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

    return {

        "initial_cost":
            initial_cost,

        "best_cost":
            best_cost,

        "improvement":
            improvement,

        "improvement_pct":
            improvement_pct,

        "runtime_seconds":
            runtime_seconds,

        "candidate_generation_time":
            total_candidate_generation_time,

        "surrogate_time":
            total_surrogate_time,

        "exact_time":
            total_exact_time,

        "surrogate_evaluations":
            surrogate_evaluations,

        "exact_evaluations":
            exact_evaluations,

        "total_exact_evaluations":
            exact_evaluations + 1,

        "full_exact_reference":
            full_exact_reference,

        "exact_reduction_pct":
            exact_reduction_pct,

        "accepted_moves":
            accepted_moves,

        "improving_accepted_moves":
            improving_accepted_moves,

        "worsening_accepted_moves":
            worsening_accepted_moves,

        "failed_neighborhoods":
            failed_neighborhoods,

        "total_candidates_generated":
            total_candidates_generated,

        "total_generation_attempts":
            total_generation_attempts,

        "best_iteration":
            best_iteration,

        "final_temperature":
            temperature,

        "best_solution":
            best_solution,
    }


# =========================================================
# 10. Run One Variant
# =========================================================

def run_variant(
    variant,
    variant_config,
    device
):

    display_name = (
        variant_config[
            "display_name"
        ]
    )

    method_name = (
        variant_config[
            "method_name"
        ]
    )

    print()

    print(
        "#" * 100
    )

    print(
        f"STRUCTURAL ABLATION | "
        f"CVRP{PROBLEM_SIZE} | "
        f"{display_name}"
    )

    print(
        "#" * 100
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
        "Iterations:",
        SEARCH_ITERATIONS
    )

    print(
        "Runs per instance:",
        RUNS_PER_INSTANCE
    )

    print(
        "Number of test instances:",
        len(TEST_INSTANCE_IDS)
    )

    print(
        "Exact evaluations/run:",
        TOP_K
        *
        SEARCH_ITERATIONS
    )

    print(
        "Exact-evaluation reduction:",
        f"{(1 - TOP_K / NUM_CANDIDATES) * 100:.1f}%"
    )

    # -----------------------------------------------------
    # Load surrogate once
    # -----------------------------------------------------

    model = (
        load_ablation_model(

            variant_config=
                variant_config,

            device=
                device,
        )
    )

    rows = []

    # =====================================================
    # Instances
    # =====================================================

    for (
        test_index,
        instance_id
    ) in enumerate(

        TEST_INSTANCE_IDS,

        start=1,
    ):

        print()

        print(
            "=" * 100
        )

        print(

            f"{display_name} | "
            f"Instance "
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
                PROBLEM_SIZE,
        )

        # =================================================
        # Repeated runs
        # =================================================

        for run_id in range(
            RUNS_PER_INSTANCE
        ):

            # -------------------------------------------------
            # IDENTICAL seed formula to Full SA and HGNN-SA
            # -------------------------------------------------

            run_seed = (

                GLOBAL_SEED
                +
                PROBLEM_SIZE * 100000
                +
                instance_id * 1000
                +
                run_id
            )

            set_seed(
                run_seed
            )

            # -------------------------------------------------
            # IDENTICAL initial solution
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
                    "Initial solution is infeasible."
                )

            initial_cost_check = float(

                solution_cost(

                    initial_solution,

                    distance_matrix,
                )
            )

            print()

            print(

                f"Run "
                f"{run_id + 1}/"
                f"{RUNS_PER_INSTANCE}"
                f" | "
                f"seed="
                f"{run_seed}"
                f" | "
                f"initial="
                f"{initial_cost_check:.6f}"
            )

            # -------------------------------------------------
            # Run search
            # -------------------------------------------------

            result = (
                run_ablation_sa(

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
                        False,
                )
            )

            # -------------------------------------------------
            # Save row
            # -------------------------------------------------

            row = {

                "problem_size":
                    PROBLEM_SIZE,

                "instance_id":
                    instance_id,

                "run_id":
                    run_id,

                "seed":
                    run_seed,

                "variant":
                    variant,

                "method":
                    method_name,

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

            print(

                f"  Best="
                f"{result['best_cost']:.6f}"
                f" | "
                f"Improve="
                f"{result['improvement_pct']:.4f}%"
                f" | "
                f"Exact="
                f"{result['exact_evaluations']}"
                f" | "
                f"Runtime="
                f"{result['runtime_seconds']:.3f}s"
            )

    # =====================================================
    # Save Raw Results
    # =====================================================

    output_path = (

        ABLATION_RESULT_DIR

        /

        f"ablation_{variant}_"
        f"top{TOP_K}_sa_"
        f"cvrp{PROBLEM_SIZE}.csv"
    )

    save_csv(
        rows,
        output_path
    )

    # =====================================================
    # Variant Summary
    # =====================================================

    best_costs = np.asarray(

        [
            row["best_cost"]

            for row in rows
        ],

        dtype=np.float64
    )

    runtimes = np.asarray(

        [
            row["runtime_seconds"]

            for row in rows
        ],

        dtype=np.float64
    )

    exact_evals = np.asarray(

        [
            row["exact_evaluations"]

            for row in rows
        ],

        dtype=np.float64
    )

    improvements = np.asarray(

        [
            row["improvement_pct"]

            for row in rows
        ],

        dtype=np.float64
    )

    print()

    print(
        "=" * 100
    )

    print(
        f"{display_name} SUMMARY"
    )

    print(
        "=" * 100
    )

    print(

        f"Best cost       : "
        f"{best_costs.mean():.6f}"
        f" ± "
        f"{best_costs.std(ddof=1):.6f}"
    )

    print(

        f"Improvement     : "
        f"{improvements.mean():.4f}%"
        f" ± "
        f"{improvements.std(ddof=1):.4f}%"
    )

    print(

        f"Exact evals     : "
        f"{exact_evals.mean():.1f}"
    )

    print(

        f"Runtime         : "
        f"{runtimes.mean():.4f}"
        f" ± "
        f"{runtimes.std(ddof=1):.4f} s"
    )

    print(
        "Saved:"
    )

    print(
        output_path
    )

    return rows


# =========================================================
# 11. CSV Saver
# =========================================================

def save_csv(
    rows,
    path
):

    path = Path(
        path
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if len(rows) == 0:

        raise ValueError(
            "No rows to save."
        )

    fieldnames = list(
        rows[0].keys()
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=
                fieldnames
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# =========================================================
# 12. Save Combined Results
# =========================================================

def save_combined_summary(
    all_rows
):

    # -----------------------------------------------------
    # Raw combined results
    # -----------------------------------------------------

    combined_path = (

        ABLATION_RESULT_DIR

        /

        f"structural_ablation_"
        f"cvrp{PROBLEM_SIZE}.csv"
    )

    save_csv(
        all_rows,
        combined_path
    )

    # -----------------------------------------------------
    # Aggregate summary
    # -----------------------------------------------------

    summary_rows = []

    for (
        variant,
        variant_config
    ) in ABLATION_VARIANTS.items():

        variant_rows = [

            row

            for row
            in all_rows

            if row["variant"]
            ==
            variant
        ]

        best_costs = np.asarray(

            [
                row["best_cost"]

                for row
                in variant_rows
            ],

            dtype=np.float64
        )

        runtimes = np.asarray(

            [
                row["runtime_seconds"]

                for row
                in variant_rows
            ],

            dtype=np.float64
        )

        exact_evals = np.asarray(

            [
                row["exact_evaluations"]

                for row
                in variant_rows
            ],

            dtype=np.float64
        )

        improvement_pcts = np.asarray(

            [
                row["improvement_pct"]

                for row
                in variant_rows
            ],

            dtype=np.float64
        )

        summary_rows.append(
            {
                "variant":
                    variant,

                "display_name":
                    variant_config[
                        "display_name"
                    ],

                "num_runs":
                    len(
                        variant_rows
                    ),

                "best_cost_mean":
                    best_costs.mean(),

                "best_cost_std":
                    best_costs.std(
                        ddof=1
                    ),

                "improvement_pct_mean":
                    improvement_pcts.mean(),

                "improvement_pct_std":
                    improvement_pcts.std(
                        ddof=1
                    ),

                "exact_evaluations_mean":
                    exact_evals.mean(),

                "runtime_mean":
                    runtimes.mean(),

                "runtime_std":
                    runtimes.std(
                        ddof=1
                    ),
            }
        )

    summary_path = (

        ABLATION_RESULT_DIR

        /

        f"structural_ablation_summary_"
        f"cvrp{PROBLEM_SIZE}.csv"
    )

    save_csv(
        summary_rows,
        summary_path
    )

    return (
        combined_path,
        summary_path
    )


# =========================================================
# 13. Main
# =========================================================

def main():

    print(
        "=" * 100
    )

    print(
        "STRUCTURAL ABLATION STUDY"
    )

    print(
        "=" * 100
    )

    print(
        "Problem size:",
        f"CVRP{PROBLEM_SIZE}"
    )

    print(
        "Test instances:",
        TEST_INSTANCE_IDS
    )

    print(
        "Runs per instance:",
        RUNS_PER_INSTANCE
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
        "Iterations:",
        SEARCH_ITERATIONS
    )

    print(
        "Exact evaluations/run:",
        TOP_K
        *
        SEARCH_ITERATIONS
    )

    print(
        "Full-SA reference:",
        NUM_CANDIDATES
        *
        SEARCH_ITERATIONS
    )

    print(
        "Exact-evaluation reduction:",
        f"{(1 - TOP_K / NUM_CANDIDATES) * 100:.1f}%"
    )

    device = (
        get_device()
    )

    print(
        "Device:",
        device
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            )
        )

    all_rows = []

    # =====================================================
    # Run both structural variants
    # =====================================================

    for (
        variant,
        variant_config
    ) in ABLATION_VARIANTS.items():

        rows = (
            run_variant(

                variant=
                    variant,

                variant_config=
                    variant_config,

                device=
                    device,
            )
        )

        all_rows.extend(
            rows
        )

    # =====================================================
    # Save
    # =====================================================

    (
        combined_path,
        summary_path
    ) = save_combined_summary(
        all_rows
    )

    # =====================================================
    # Final Summary
    # =====================================================

    print()

    print(
        "=" * 100
    )

    print(
        "FINAL STRUCTURAL ABLATION RESULTS"
    )

    print(
        "=" * 100
    )

    for (
        variant,
        variant_config
    ) in ABLATION_VARIANTS.items():

        variant_rows = [

            row

            for row
            in all_rows

            if row["variant"]
            ==
            variant
        ]

        best_costs = np.asarray(

            [
                row["best_cost"]

                for row
                in variant_rows
            ],

            dtype=np.float64
        )

        print(

            f"{variant_config['display_name']:<32}"
            f" | "
            f"Best cost = "
            f"{best_costs.mean():.6f}"
            f" ± "
            f"{best_costs.std(ddof=1):.6f}"
        )

    print()

    print(
        "Combined results:"
    )

    print(
        combined_path
    )

    print()

    print(
        "Summary:"
    )

    print(
        summary_path
    )

    print(
        "=" * 100
    )


# =========================================================
# 14. Entry
# =========================================================

if __name__ == "__main__":

    main()