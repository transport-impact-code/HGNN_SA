# -*- coding: utf-8 -*-

"""
Full-Evaluation Simulated Annealing for CVRP

Project:
    src_all/

Purpose
-------
This script implements the Full-Evaluation SA baseline used for
comparison with:

    1. Random Top-K SA
    2. HGNN-assisted Top-K SA

At each iteration:

    1. Generate N unique feasible neighborhood candidates.
    2. Compute exact CVRP costs for ALL candidates.
    3. Sort candidates according to exact cost.
    4. Apply the standard SA acceptance rule sequentially.
    5. Accept the first candidate satisfying the SA criterion.
    6. Update the best-so-far solution.
    7. Cool the temperature.

The same candidate-generation and SA-update protocol will later
be reused in hgnn_sa.py so that the only major difference is
candidate screening.
"""

# =========================================================
# 0. Imports
# =========================================================

import csv
import math
import random
import time

from pathlib import Path

import numpy as np


# =========================================================
# Local imports
# =========================================================

from config import (
    GLOBAL_SEED,
    PROBLEM_SIZES,
    VEHICLE_CAPACITY,
    DEMAND_LOW,
    DEMAND_HIGH,
    SA_INITIAL_TEMPERATURE,
    SA_COOLING_RATE,
    RUNS_PER_INSTANCE,
    OPTIMIZATION_RESULT_DIR,
)

from generator import (
    generate_cvrp_instance,
    build_distance_matrix,
)

from cvrp import (
    generate_initial_solution,
    solution_cost,
    is_solution_feasible,
)

from neighborhood import (
    relocate,
    swap,
    two_opt,
)


# =========================================================
# 1. Experiment Configuration
# =========================================================

# ---------------------------------------------------------
# Optimization protocol
# ---------------------------------------------------------

NUM_CANDIDATES = 100

# IMPORTANT:
# Here one search iteration contains 100 neighborhood
# candidates. Therefore 500 iterations correspond to
# approximately 50,000 exact neighborhood evaluations
# for Full-Evaluation SA.
SEARCH_ITERATIONS = 500

INITIAL_TEMPERATURE = (
    SA_INITIAL_TEMPERATURE
)

COOLING_RATE = (
    SA_COOLING_RATE
)



# =========================================================
# Test-instance split
# =========================================================
#
# This must match the held-out instances already used by
# dataset_loader.py and ranking_evaluate.py.
#
# Under seed = 42, current test IDs are:
#
# [3, 13, 14, 17, 28, 31, 35, 81, 86, 94]
#
# We explicitly lock them here so that:
#
#     CVRP20
#     CVRP50
#     CVRP100
#
# are evaluated on corresponding instance IDs.
# =========================================================

TEST_INSTANCE_IDS = [
    3,
    13,
    14,
    17,
    28,
    31,
    35,
    81,
    86,
    94,
]


# =========================================================
# 2. Reproducibility
# =========================================================

def set_seed(
    seed
):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )


# =========================================================
# 3. Reconstruct Instance
# =========================================================

def reconstruct_instance(
    instance_id,
    num_customers,
):
    """
    Reconstruct exactly the synthetic CVRP instance used
    during dataset generation.

    Dataset convention:

        instance_seed
        =
        GLOBAL_SEED + instance_id
    """

    instance_seed = (
        GLOBAL_SEED
        +
        int(
            instance_id
        )
    )

    instance = (
        generate_cvrp_instance(

            num_customers=
                num_customers,

            capacity=
                VEHICLE_CAPACITY,

            demand_low=
                DEMAND_LOW,

            demand_high=
                DEMAND_HIGH,

            seed=
                instance_seed,
        )
    )

    distance_matrix = (
        build_distance_matrix(
            instance
        )
    )

    return (
        instance,
        distance_matrix,
    )


# =========================================================
# 4. Solution Signature
# =========================================================

def solution_signature(
    solution
):
    """
    Convert a CVRP solution into a hashable representation.

    Route order and customer order are preserved.
    """

    return tuple(

        tuple(
            route
        )

        for route
        in solution
    )


# =========================================================
# 5. Generate One Neighbor
# =========================================================

def generate_one_neighbor(
    solution,
    instance,
):
    """
    Randomly select one neighborhood operator:

        relocate
        swap
        two_opt
    """

    operator = (
        random.choice(
            [
                "relocate",
                "swap",
                "two_opt",
            ]
        )
    )

    if operator == "relocate":

        candidate = (
            relocate(
                solution,
                instance,
            )
        )

    elif operator == "swap":

        candidate = (
            swap(
                solution,
                instance,
            )
        )

    else:

        candidate = (
            two_opt(
                solution,
                instance,
            )
        )

    return (
        candidate,
        operator,
    )


# =========================================================
# 6. Generate Candidate Set
# =========================================================

def generate_candidate_set(
    current_solution,
    instance,
    num_candidates=100,
    max_attempts=10000,
):
    """
    Generate N unique and feasible candidates from the same
    current solution.

    Requirements
    ------------
    1. Candidate must be feasible.
    2. Candidate must be unique within the neighborhood.
    3. Candidate must not equal current solution.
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
        len(
            candidates
        )
        <
        num_candidates
    ):

        attempts += 1

        if attempts > max_attempts:

            break

        (
            candidate,
            operator,
        ) = generate_one_neighbor(

            current_solution,

            instance,
        )

        if candidate is None:

            continue

        # -------------------------------------------------
        # Feasibility
        # -------------------------------------------------

        if not is_solution_feasible(

            candidate,

            instance,
        ):

            continue

        # -------------------------------------------------
        # Duplicate
        # -------------------------------------------------

        signature = (
            solution_signature(
                candidate
            )
        )

        if signature in seen:

            continue

        seen.add(
            signature
        )

        candidates.append(
            candidate
        )

        operators.append(
            operator
        )

    return (
        candidates,
        operators,
        attempts,
    )


# =========================================================
# 7. Exact Candidate Costs
# =========================================================

def calculate_exact_costs(
    candidates,
    distance_matrix,
):
    """
    Exact objective evaluation for all candidates.
    """

    return np.asarray(

        [
            solution_cost(

                candidate,

                distance_matrix,
            )

            for candidate
            in candidates
        ],

        dtype=np.float64,
    )


# =========================================================
# 8. SA Acceptance Criterion
# =========================================================

def sa_accept(
    current_cost,
    candidate_cost,
    temperature,
):
    """
    Standard simulated-annealing acceptance rule.

    Improving or equal moves:
        always accepted.

    Worsening moves:
        accepted with probability exp(-delta / T).
    """

    delta = (
        candidate_cost
        -
        current_cost
    )

    if delta <= 0.0:

        return True

    safe_temperature = max(

        float(
            temperature
        ),

        1e-12,
    )

    probability = math.exp(

        -delta
        /
        safe_temperature
    )

    return (
        random.random()
        <
        probability
    )


# =========================================================
# 9. Full-Evaluation SA
# =========================================================

def run_full_sa(
    instance,
    distance_matrix,
    initial_solution,
    num_candidates=NUM_CANDIDATES,
    iterations=SEARCH_ITERATIONS,
    initial_temperature=INITIAL_TEMPERATURE,
    cooling_rate=COOLING_RATE,
    verbose=False,
):
    """
    Full-Evaluation SA baseline.

    Every candidate in every generated neighborhood receives
    an exact CVRP objective evaluation.

    Candidate processing
    --------------------
    The candidates are sorted by their exact objective value.

    Starting from the lowest-cost candidate, the standard SA
    acceptance criterion is applied.

    The first accepted candidate becomes the next current
    solution.

    If no candidate is accepted, the current solution is
    retained.
    """

    # -----------------------------------------------------
    # Initial state
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # Counters
    # -----------------------------------------------------

    exact_evaluations = 0

    accepted_moves = 0

    improving_accepted_moves = 0

    worsening_accepted_moves = 0

    failed_neighborhoods = 0

    total_candidates_generated = 0

    total_generation_attempts = 0

    best_iteration = 0

    # -----------------------------------------------------
    # History
    # -----------------------------------------------------

    history = []

    start_time = (
        time.perf_counter()
    )

    # =====================================================
    # Search
    # =====================================================

    for iteration in range(
        1,
        iterations + 1,
    ):

        # -------------------------------------------------
        # Candidate generation
        # -------------------------------------------------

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

        total_generation_attempts += (
            attempts
        )

        total_candidates_generated += (
            len(
                candidates
            )
        )

        # -------------------------------------------------
        # Empty neighborhood protection
        # -------------------------------------------------

        if len(
            candidates
        ) == 0:

            failed_neighborhoods += 1

            temperature *= (
                cooling_rate
            )

            continue

        # -------------------------------------------------
        # Exact evaluation of ALL candidates
        # -------------------------------------------------

        exact_costs = (
            calculate_exact_costs(

                candidates=
                    candidates,

                distance_matrix=
                    distance_matrix,
            )
        )

        exact_evaluations += (
            len(
                candidates
            )
        )

        # -------------------------------------------------
        # Full-evaluation ordering
        # -------------------------------------------------

        order = np.argsort(
            exact_costs
        )

        accepted = False

        accepted_cost = (
            current_cost
        )

        accepted_index = None

        # -------------------------------------------------
        # Sequential SA acceptance
        # -------------------------------------------------

        for candidate_index in order:

            candidate_index = int(
                candidate_index
            )

            candidate_cost = float(

                exact_costs[
                    candidate_index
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
                    in candidates[
                        candidate_index
                    ]
                ]

                current_cost = float(
                    candidate_cost
                )

                accepted_cost = float(
                    candidate_cost
                )

                accepted_index = int(
                    candidate_index
                )

                accepted_moves += 1

                if delta <= 0.0:

                    improving_accepted_moves += 1

                else:

                    worsening_accepted_moves += 1

                accepted = True

                break

        # -------------------------------------------------
        # Best-so-far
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
        # Record history
        # -------------------------------------------------

        neighborhood_best_cost = float(

            np.min(
                exact_costs
            )
        )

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

                "current_cost":
                    current_cost,

                "best_cost":
                    best_cost,

                "neighborhood_best_cost":
                    neighborhood_best_cost,

                "accepted":
                    int(
                        accepted
                    ),

                "accepted_candidate_index":
                    (
                        accepted_index

                        if accepted_index is not None

                        else -1
                    ),

                "accepted_cost":
                    accepted_cost,

                "exact_evaluations_cumulative":
                    exact_evaluations,
            }
        )

        # -------------------------------------------------
        # Cooling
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

                f"Exact="
                f"{exact_evaluations}"
            )

    # =====================================================
    # Runtime
    # =====================================================

    runtime_seconds = (

        time.perf_counter()
        -
        start_time
    )

    # =====================================================
    # Improvement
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
            1e-12,
        )
        *
        100.0
    )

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

        "exact_evaluations":
            int(
                exact_evaluations
            ),

        "initial_exact_evaluations":
            1,

        "total_exact_evaluations":
            int(
                exact_evaluations + 1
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
# 10. Save CSV
# =========================================================

def save_results_csv(
    rows,
    path,
):

    if len(
        rows
    ) == 0:

        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(
        rows[0].keys()
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=
                fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# =========================================================
# 11. Run One Problem Size
# =========================================================

def run_problem_size(
    num_customers,
):

    print()

    print(
        "#" * 100
    )

    print(
        f"FULL-EVALUATION SA | "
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
        "Iterations:",
        SEARCH_ITERATIONS,
    )

    print(
        "Expected maximum exact candidate evaluations/run:",
        NUM_CANDIDATES
        *
        SEARCH_ITERATIONS,
    )

    print(
        "Initial temperature:",
        INITIAL_TEMPERATURE,
    )

    print(
        "Cooling rate:",
        COOLING_RATE,
    )

    print(
        "Runs per instance:",
        RUNS_PER_INSTANCE,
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

        # -------------------------------------------------
        # Reconstruct instance
        # -------------------------------------------------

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

            # ---------------------------------------------
            # Initial solution
            # ---------------------------------------------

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

            # ---------------------------------------------
            # Run Full SA
            # ---------------------------------------------

            print()

            print(

                f"Run "
                f"{run_id + 1}/"
                f"{RUNS_PER_INSTANCE} "
                f"| seed={run_seed}"
            )

            result = (
                run_full_sa(

                    instance=
                        instance,

                    distance_matrix=
                        distance_matrix,

                    initial_solution=
                        initial_solution,

                    verbose=
                        True,
                )
            )

            # ---------------------------------------------
            # Store
            # ---------------------------------------------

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
                    "Full-Eval SA",

                "num_candidates":
                    NUM_CANDIDATES,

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

                "exact_evaluations":
                    result[
                        "exact_evaluations"
                    ],

                "total_exact_evaluations":
                    result[
                        "total_exact_evaluations"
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
                f"Exact evaluations  : "
                f"{result['exact_evaluations']}"
            )

            print(
                f"Runtime            : "
                f"{result['runtime_seconds']:.4f} s"
            )

    # =====================================================
    # Save size-level results
    # =====================================================

    output_path = (

        Path(
            OPTIMIZATION_RESULT_DIR
        )

        /
        f"full_sa_cvrp{num_customers}.csv"
    )

    save_results_csv(

        rows=
            rows,

        path=
            output_path,
    )

    # =====================================================
    # Summary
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

    print()

    print(
        "=" * 100
    )

    print(
        f"CVRP{num_customers} SUMMARY"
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

        f"Runtime       : "
        f"{runtimes.mean():.4f} "
        f"± "
        f"{runtimes.std():.4f} s"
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
# 12. Main
# =========================================================

def main():

    print(
        "=" * 100
    )

    print(
        "FULL-EVALUATION SIMULATED ANNEALING"
    )

    print(
        "=" * 100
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
        "Problem sizes:",
        PROBLEM_SIZES,
    )

    print(
        "Test instance IDs:",
        TEST_INSTANCE_IDS,
    )

    print(
        "Candidates per iteration:",
        NUM_CANDIDATES,
    )

    print(
        "Search iterations:",
        SEARCH_ITERATIONS,
    )

    print()

    all_rows = []

    for num_customers in PROBLEM_SIZES:

        rows = (
            run_problem_size(
                num_customers
            )
        )

        all_rows.extend(
            rows
        )

    # =====================================================
    # Combined file
    # =====================================================

    combined_path = (

        Path(
            OPTIMIZATION_RESULT_DIR
        )

        /
        "full_sa_all_sizes.csv"
    )

    save_results_csv(

        rows=
            all_rows,

        path=
            combined_path,
    )

    print()

    print(
        "=" * 100
    )

    print(
        "FULL-EVALUATION SA FINISHED"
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
# 13. Entry
# =========================================================

if __name__ == "__main__":

    main()