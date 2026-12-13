# -*- coding: utf-8 -*-

"""
Random Top-K Simulated Annealing for CVRP

Project:
    src_all/

Purpose
-------
Random Top-K SA is the control method for HGNN-assisted Top-K SA.

At every iteration:

    1. Generate N feasible and unique neighborhood candidates.
    2. Randomly retain K candidates.
    3. Compute exact objective values only for the retained candidates.
    4. Sort retained candidates by exact objective value.
    5. Apply exactly the same SA acceptance rule used by Full SA
       and HGNN-assisted SA.

Therefore:

Full SA:
    N candidates -> exact evaluation of N candidates

Random Top-K SA:
    N candidates -> random Top-K -> exact evaluation of K candidates

HGNN Top-K SA:
    N candidates -> learned ranking -> predicted Top-K
                 -> exact evaluation of K candidates

Random Top-K and HGNN Top-K have the same exact-evaluation budget.
"""

# =========================================================
# 0. Imports
# =========================================================

import csv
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
    OPTIMIZATION_RESULT_DIR,
)

from cvrp import (
    generate_initial_solution,
    solution_cost,
    is_solution_feasible,
)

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
# 1. Configuration
# =========================================================

TOP_K = 10


# =========================================================
# 2. Random Top-K SA
# =========================================================

def run_random_topk_sa(
    instance,
    distance_matrix,
    initial_solution,
    num_candidates=NUM_CANDIDATES,
    top_k=TOP_K,
    iterations=SEARCH_ITERATIONS,
    initial_temperature=INITIAL_TEMPERATURE,
    cooling_rate=COOLING_RATE,
    verbose=False,
):
    """
    Random Top-K SA.

    The only screening operation is uniform random selection.

    All retained candidates are then evaluated using the exact
    CVRP objective before the SA acceptance rule is applied.
    """

    # -----------------------------------------------------
    # Initial state
    # -----------------------------------------------------

    current_solution = [
        list(route)
        for route in initial_solution
    ]

    current_cost = float(
        solution_cost(
            current_solution,
            distance_matrix,
        )
    )

    best_solution = [
        list(route)
        for route in current_solution
    ]

    best_cost = float(current_cost)
    initial_cost = float(current_cost)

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
    # Timing
    # -----------------------------------------------------

    total_candidate_generation_time = 0.0
    total_screening_time = 0.0
    total_exact_time = 0.0

    # -----------------------------------------------------
    # History
    # -----------------------------------------------------

    history = []

    search_start_time = time.perf_counter()

    # =====================================================
    # Main search
    # =====================================================

    for iteration in range(
        1,
        iterations + 1,
    ):

        # =================================================
        # 1. Generate the SAME N-candidate neighborhood
        # =================================================

        generation_start = (
            time.perf_counter()
        )

        (
            candidates,
            operators,
            attempts,
        ) = generate_candidate_set(
            current_solution=current_solution,
            instance=instance,
            num_candidates=num_candidates,
        )

        total_candidate_generation_time += (
            time.perf_counter()
            - generation_start
        )

        total_generation_attempts += attempts

        total_candidates_generated += len(
            candidates
        )

        if len(candidates) == 0:

            failed_neighborhoods += 1

            temperature *= cooling_rate

            continue

        # =================================================
        # 2. Randomly retain K candidates
        # =================================================

        screening_start = (
            time.perf_counter()
        )

        actual_k = min(
            int(top_k),
            len(candidates),
        )

        retained_indices = random.sample(
            range(len(candidates)),
            actual_k,
        )

        retained_candidates = [
            candidates[index]
            for index in retained_indices
        ]

        total_screening_time += (
            time.perf_counter()
            - screening_start
        )

        # =================================================
        # 3. Exact evaluation ONLY for retained K
        # =================================================

        exact_start = time.perf_counter()

        exact_costs = calculate_exact_costs(
            candidates=retained_candidates,
            distance_matrix=distance_matrix,
        )

        total_exact_time += (
            time.perf_counter()
            - exact_start
        )

        exact_evaluations += len(
            retained_candidates
        )

        # =================================================
        # 4. Sort retained candidates by exact cost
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
        # 5. SAME SA acceptance rule
        # =================================================

        for local_index in exact_order:

            local_index = int(
                local_index
            )

            candidate_cost = float(
                exact_costs[local_index]
            )

            if sa_accept(
                current_cost=current_cost,
                candidate_cost=candidate_cost,
                temperature=temperature,
            ):

                delta = (
                    candidate_cost
                    - current_cost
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
        # 6. Best-so-far
        # =================================================

        if (
            accepted
            and current_cost < best_cost
        ):

            best_cost = float(
                current_cost
            )

            best_solution = [
                list(route)
                for route in current_solution
            ]

            best_iteration = iteration

        # =================================================
        # 7. Diagnostics
        # =================================================

        retained_best_exact = float(
            np.min(exact_costs)
        )

        # =================================================
        # 8. History
        # =================================================

        history.append(
            {
                "iteration":
                    iteration,

                "temperature":
                    temperature,

                "num_candidates":
                    len(candidates),

                "top_k":
                    actual_k,

                "current_cost":
                    current_cost,

                "best_cost":
                    best_cost,

                "retained_best_exact_cost":
                    retained_best_exact,

                "accepted":
                    int(accepted),

                "accepted_local_index":
                    (
                        accepted_local_index
                        if accepted_local_index
                        is not None
                        else -1
                    ),

                "accepted_original_index":
                    (
                        accepted_original_index
                        if accepted_original_index
                        is not None
                        else -1
                    ),

                "accepted_cost":
                    accepted_cost,

                "exact_evaluations_cumulative":
                    exact_evaluations,
            }
        )

        # =================================================
        # 9. Cooling
        # =================================================

        temperature *= cooling_rate

        # =================================================
        # Progress
        # =================================================

        if (
            verbose
            and (
                iteration == 1
                or iteration % 50 == 0
                or iteration == iterations
            )
        ):

            print(
                f"Iteration "
                f"{iteration:4d}/"
                f"{iterations} | "
                f"T={temperature:.6f} | "
                f"Current={current_cost:.6f} | "
                f"Best={best_cost:.6f} | "
                f"Exact={exact_evaluations}"
            )

    # =====================================================
    # Runtime
    # =====================================================

    runtime_seconds = (
        time.perf_counter()
        - search_start_time
    )

    # =====================================================
    # Improvement
    # =====================================================

    improvement = (
        initial_cost
        - best_cost
    )

    improvement_pct = (
        improvement
        / max(
            abs(initial_cost),
            1e-12,
        )
        * 100.0
    )

    # =====================================================
    # Exact-evaluation reduction
    # =====================================================

    full_exact_reference = (
        iterations
        * num_candidates
    )

    exact_reduction_pct = (
        1.0
        - exact_evaluations
        / max(
            full_exact_reference,
            1,
        )
    ) * 100.0

    # =====================================================
    # Result
    # =====================================================

    return {
        "initial_cost":
            float(initial_cost),

        "best_cost":
            float(best_cost),

        "improvement":
            float(improvement),

        "improvement_pct":
            float(improvement_pct),

        "runtime_seconds":
            float(runtime_seconds),

        "candidate_generation_time":
            float(
                total_candidate_generation_time
            ),

        "screening_time":
            float(
                total_screening_time
            ),

        "exact_time":
            float(
                total_exact_time
            ),

        "exact_evaluations":
            int(exact_evaluations),

        "initial_exact_evaluations":
            1,

        "total_exact_evaluations":
            int(
                exact_evaluations + 1
            ),

        "full_exact_reference":
            int(full_exact_reference),

        "exact_reduction_pct":
            float(
                exact_reduction_pct
            ),

        "accepted_moves":
            int(accepted_moves),

        "improving_accepted_moves":
            int(
                improving_accepted_moves
            ),

        "worsening_accepted_moves":
            int(
                worsening_accepted_moves
            ),

        "failed_neighborhoods":
            int(failed_neighborhoods),

        "total_candidates_generated":
            int(
                total_candidates_generated
            ),

        "total_generation_attempts":
            int(
                total_generation_attempts
            ),

        "best_iteration":
            int(best_iteration),

        "final_temperature":
            float(temperature),

        "best_solution":
            best_solution,

        "history":
            history,
    }


# =========================================================
# 3. Run one problem size
# =========================================================

def run_problem_size(
    num_customers,
):

    print()

    print("#" * 100)

    print(
        f"RANDOM TOP-{TOP_K} SA | "
        f"CVRP{num_customers}"
    )

    print("#" * 100)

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
        * SEARCH_ITERATIONS,
    )

    print(
        "Random Top-K exact evaluations/run:",
        TOP_K
        * SEARCH_ITERATIONS,
    )

    print(
        "Theoretical reduction:",
        f"{(1 - TOP_K / NUM_CANDIDATES) * 100:.1f}%"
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

        print("=" * 100)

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
            instance_id=instance_id,
            num_customers=num_customers,
        )

        # =================================================
        # Repeated runs
        # =================================================

        for run_id in range(
            RUNS_PER_INSTANCE
        ):

            # -------------------------------------------------
            # SAME run seed as Full SA and HGNN-SA
            # -------------------------------------------------

            run_seed = (
                GLOBAL_SEED
                + num_customers * 100000
                + instance_id * 1000
                + run_id
            )

            set_seed(
                run_seed
            )

            # -------------------------------------------------
            # SAME initial solution
            # -------------------------------------------------

            initial_solution = (
                generate_initial_solution(
                    instance=instance,
                    shuffle=True,
                    seed=run_seed,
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
            # Run Random Top-K SA
            # =================================================

            result = (
                run_random_topk_sa(
                    instance=instance,
                    distance_matrix=distance_matrix,
                    initial_solution=initial_solution,
                    verbose=True,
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
                    f"Random Top-{TOP_K} SA",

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

                "screening_time":
                    result[
                        "screening_time"
                    ],

                "exact_time":
                    result[
                        "exact_time"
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

            rows.append(row)

            # =================================================
            # Run summary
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
                f"  Random screening : "
                f"{result['screening_time']:.4f} s"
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
        f"random_top{TOP_K}_sa_cvrp"
        f"{num_customers}.csv"
    )

    save_results_csv(
        rows=rows,
        path=output_path,
    )

    # =====================================================
    # Summary
    # =====================================================

    best_costs = np.asarray(
        [
            row["best_cost"]
            for row in rows
        ],
        dtype=np.float64,
    )

    improvement_pcts = np.asarray(
        [
            row["improvement_pct"]
            for row in rows
        ],
        dtype=np.float64,
    )

    exact_counts = np.asarray(
        [
            row["exact_evaluations"]
            for row in rows
        ],
        dtype=np.float64,
    )

    runtimes = np.asarray(
        [
            row["runtime_seconds"]
            for row in rows
        ],
        dtype=np.float64,
    )

    print()

    print("=" * 100)

    print(
        f"CVRP{num_customers} "
        f"RANDOM TOP-{TOP_K} SA SUMMARY"
    )

    print("=" * 100)

    print(
        f"Best cost     : "
        f"{best_costs.mean():.6f} "
        f"± {best_costs.std():.6f}"
    )

    print(
        f"Improvement   : "
        f"{improvement_pcts.mean():.4f}% "
        f"± {improvement_pcts.std():.4f}%"
    )

    print(
        f"Exact evals   : "
        f"{exact_counts.mean():.1f} "
        f"± {exact_counts.std():.1f}"
    )

    print(
        f"Exact reduction: "
        f"{(1 - TOP_K / NUM_CANDIDATES) * 100:.2f}%"
    )

    print(
        f"Runtime       : "
        f"{runtimes.mean():.4f} "
        f"± {runtimes.std():.4f} s"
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
# 4. Main
# =========================================================

def main():

    print("=" * 100)

    print(
        f"RANDOM TOP-{TOP_K} "
        f"SIMULATED ANNEALING"
    )

    print("=" * 100)

    print(
        "Source directory:"
    )

    print(
        Path(__file__).resolve().parent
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
        "Top-K:",
        TOP_K,
    )

    print(
        "Search iterations:",
        SEARCH_ITERATIONS,
    )

    print()

    all_rows = []

    for num_customers in PROBLEM_SIZES:

        rows = run_problem_size(
            num_customers
        )

        all_rows.extend(rows)

    # =====================================================
    # Combined CSV
    # =====================================================

    combined_path = (
        Path(
            OPTIMIZATION_RESULT_DIR
        )
        /
        f"random_top{TOP_K}_sa_all_sizes.csv"
    )

    save_results_csv(
        rows=all_rows,
        path=combined_path,
    )

    print()

    print("=" * 100)

    print(
        "RANDOM TOP-K SA FINISHED"
    )

    print("=" * 100)

    print()

    print(
        "Combined results:"
    )

    print(
        combined_path
    )


# =========================================================
# 5. Entry
# =========================================================

if __name__ == "__main__":

    main()