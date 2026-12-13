# -*- coding: utf-8 -*-

import copy
import random

from config import (
    PROBLEM_SIZES,
    VEHICLE_CAPACITY,
    DEMAND_LOW,
    DEMAND_HIGH,
    GLOBAL_SEED
)

from generator import (
    build_cvrp_problem
)

from cvrp import (
    route_demand,
    solution_cost,
    is_solution_feasible,
    generate_initial_solution
)


# =========================================================
# 1. Utility: Deep Copy Solution
# =========================================================

def copy_solution(
    solution
):
    """
    Return a deep copy of a CVRP solution.
    """

    return [
        route.copy()
        for route in solution
    ]


# =========================================================
# 2. Utility: Remove Empty Routes
# =========================================================

def remove_empty_routes(
    solution,
    depot=0
):
    """
    Remove routes that contain no customer.

    Empty route examples:

        [0, 0]

    Parameters
    ----------
    solution : list[list[int]]

    depot : int

    Returns
    -------
    list[list[int]]
    """

    cleaned_solution = []

    for route in solution:

        customers = [
            node
            for node in route
            if node != depot
        ]

        if len(customers) == 0:
            continue

        cleaned_solution.append(
            route
        )

    return cleaned_solution


# =========================================================
# 3. Relocate Operator
# =========================================================

def relocate(
    solution,
    instance,
    rng=None
):
    """
    Relocate one customer from one route to another route.

    A customer is randomly removed from a source route
    and inserted into a randomly selected position of
    another destination route.

    Capacity feasibility is checked before returning.

    Parameters
    ----------
    solution : list[list[int]]

    instance : CVRPInstance

    rng : random.Random or None

    Returns
    -------
    new_solution : list[list[int]] or None

        Returns None if no feasible relocate move
        can be generated.
    """

    if rng is None:

        rng = random.Random()

    # -----------------------------------------------------
    # Need at least two routes
    # -----------------------------------------------------

    if len(solution) < 2:

        return None

    # -----------------------------------------------------
    # Candidate source routes
    # -----------------------------------------------------

    source_routes = [

        i
        for i, route in enumerate(
            solution
        )
        if len(route) > 2
    ]

    if not source_routes:

        return None

    # -----------------------------------------------------
    # Multiple attempts
    # -----------------------------------------------------

    max_attempts = 50

    for _ in range(
        max_attempts
    ):

        new_solution = (
            copy_solution(
                solution
            )
        )

        # -------------------------------------------------
        # Select source route
        # -------------------------------------------------

        source_idx = (
            rng.choice(
                source_routes
            )
        )

        source_route = (
            new_solution[
                source_idx
            ]
        )

        # -------------------------------------------------
        # Select customer position
        #
        # Exclude depot at both ends.
        # -------------------------------------------------

        source_pos = (
            rng.randrange(
                1,
                len(source_route) - 1
            )
        )

        customer = (
            source_route[
                source_pos
            ]
        )

        customer_demand = int(
            instance.demands[
                customer
            ]
        )

        # -------------------------------------------------
        # Destination route
        # -------------------------------------------------

        destination_candidates = [

            i
            for i in range(
                len(new_solution)
            )
            if i != source_idx
        ]

        if not destination_candidates:

            continue

        destination_idx = (
            rng.choice(
                destination_candidates
            )
        )

        destination_route = (
            new_solution[
                destination_idx
            ]
        )

        # -------------------------------------------------
        # Capacity check
        # -------------------------------------------------

        destination_load = (
            route_demand(
                destination_route,
                instance
            )
        )

        if (
            destination_load
            +
            customer_demand
            >
            instance.capacity
        ):

            continue

        # -------------------------------------------------
        # Perform relocate
        # -------------------------------------------------

        source_route.pop(
            source_pos
        )

        insert_pos = (
            rng.randrange(
                1,
                len(destination_route)
            )
        )

        destination_route.insert(
            insert_pos,
            customer
        )

        # -------------------------------------------------
        # Remove empty source route
        # -------------------------------------------------

        new_solution = (
            remove_empty_routes(
                new_solution,
                depot=
                    instance.depot
            )
        )

        # -------------------------------------------------
        # Final validation
        # -------------------------------------------------

        if is_solution_feasible(
            new_solution,
            instance
        ):

            return new_solution

    return None


# =========================================================
# 4. Swap Operator
# =========================================================

def swap(
    solution,
    instance,
    rng=None
):
    """
    Swap two customers.

    Customers may come from:
    - the same route, or
    - two different routes.

    Capacity feasibility is checked automatically.

    Parameters
    ----------
    solution : list[list[int]]

    instance : CVRPInstance

    rng : random.Random or None

    Returns
    -------
    new_solution : list[list[int]] or None
    """

    if rng is None:

        rng = random.Random()

    # -----------------------------------------------------
    # Gather all customer positions
    # -----------------------------------------------------

    customer_positions = []

    for route_idx, route in enumerate(
        solution
    ):

        for pos in range(
            1,
            len(route) - 1
        ):

            customer_positions.append(
                (
                    route_idx,
                    pos
                )
            )

    if (
        len(customer_positions)
        <
        2
    ):

        return None

    max_attempts = 50

    for _ in range(
        max_attempts
    ):

        (
            position_a,
            position_b
        ) = rng.sample(
            customer_positions,
            2
        )

        route_a_idx, pos_a = (
            position_a
        )

        route_b_idx, pos_b = (
            position_b
        )

        new_solution = (
            copy_solution(
                solution
            )
        )

        route_a = (
            new_solution[
                route_a_idx
            ]
        )

        route_b = (
            new_solution[
                route_b_idx
            ]
        )

        customer_a = (
            route_a[
                pos_a
            ]
        )

        customer_b = (
            route_b[
                pos_b
            ]
        )

        # -------------------------------------------------
        # Same route:
        # capacity unchanged
        # -------------------------------------------------

        if (
            route_a_idx
            ==
            route_b_idx
        ):

            route_a[pos_a], route_a[pos_b] = (
                route_a[pos_b],
                route_a[pos_a]
            )

        # -------------------------------------------------
        # Different routes:
        # check capacities
        # -------------------------------------------------

        else:

            load_a = (
                route_demand(
                    route_a,
                    instance
                )
            )

            load_b = (
                route_demand(
                    route_b,
                    instance
                )
            )

            demand_a = int(
                instance.demands[
                    customer_a
                ]
            )

            demand_b = int(
                instance.demands[
                    customer_b
                ]
            )

            new_load_a = (
                load_a
                -
                demand_a
                +
                demand_b
            )

            new_load_b = (
                load_b
                -
                demand_b
                +
                demand_a
            )

            if (
                new_load_a
                >
                instance.capacity
            ):

                continue

            if (
                new_load_b
                >
                instance.capacity
            ):

                continue

            route_a[
                pos_a
            ] = customer_b

            route_b[
                pos_b
            ] = customer_a

        # -------------------------------------------------
        # Final validation
        # -------------------------------------------------

        if is_solution_feasible(
            new_solution,
            instance
        ):

            return new_solution

    return None


# =========================================================
# 5. 2-opt Operator
# =========================================================

def two_opt(
    solution,
    instance,
    rng=None
):
    """
    Apply a standard intra-route 2-opt move.

    Two positions inside one route are selected and
    the customer subsequence between them is reversed.

    Depot positions are never modified.

    Parameters
    ----------
    solution : list[list[int]]

    instance : CVRPInstance

    rng : random.Random or None

    Returns
    -------
    new_solution : list[list[int]] or None
    """

    if rng is None:

        rng = random.Random()

    # -----------------------------------------------------
    # Need a route with at least 2 customers
    #
    # [0, a, b, 0]
    # length = 4
    # -----------------------------------------------------

    candidate_routes = [

        i
        for i, route in enumerate(
            solution
        )
        if len(route) >= 4
    ]

    if not candidate_routes:

        return None

    max_attempts = 50

    for _ in range(
        max_attempts
    ):

        new_solution = (
            copy_solution(
                solution
            )
        )

        route_idx = (
            rng.choice(
                candidate_routes
            )
        )

        route = (
            new_solution[
                route_idx
            ]
        )

        # -------------------------------------------------
        # Select two customer positions
        # -------------------------------------------------

        customer_positions = list(
            range(
                1,
                len(route) - 1
            )
        )

        if (
            len(customer_positions)
            <
            2
        ):

            continue

        i, j = sorted(
            rng.sample(
                customer_positions,
                2
            )
        )

        # -------------------------------------------------
        # Reverse subsequence
        # -------------------------------------------------

        route[
            i:j + 1
        ] = reversed(
            route[
                i:j + 1
            ]
        )

        # -------------------------------------------------
        # Feasibility unchanged in principle,
        # but validate for safety.
        # -------------------------------------------------

        if is_solution_feasible(
            new_solution,
            instance
        ):

            return new_solution

    return None


# =========================================================
# 6. Unified Random Neighborhood Move
# =========================================================

def random_neighbor(
    solution,
    instance,
    rng=None
):
    """
    Generate one feasible neighbor using one of:

        relocate
        swap
        two_opt

    The operator is sampled uniformly.

    Returns
    -------
    new_solution : list[list[int]] or None

    operator_name : str or None
    """

    if rng is None:

        rng = random.Random()

    operators = [

        (
            "relocate",
            relocate
        ),

        (
            "swap",
            swap
        ),

        (
            "two_opt",
            two_opt
        )
    ]

    # -----------------------------------------------------
    # Random operator order
    #
    # If the first operator fails to generate a feasible
    # move, try the remaining operators.
    # -----------------------------------------------------

    shuffled_operators = (
        operators.copy()
    )

    rng.shuffle(
        shuffled_operators
    )

    for (
        operator_name,
        operator_function
    ) in shuffled_operators:

        new_solution = (
            operator_function(
                solution=
                    solution,
                instance=
                    instance,
                rng=
                    rng
            )
        )

        if new_solution is None:

            continue

        return (
            new_solution,
            operator_name
        )

    return (
        None,
        None
    )


# =========================================================
# 7. Solution Signature
# =========================================================

def solution_signature(
    solution
):
    """
    Convert a solution into a hashable representation.

    Route ordering is retained.

    This function is useful for detecting duplicate
    neighborhood candidates.

    Example
    -------
    [
        [0, 1, 2, 0],
        [0, 3, 4, 0]
    ]

    becomes

    (
        (0, 1, 2, 0),
        (0, 3, 4, 0)
    )
    """

    return tuple(
        tuple(route)
        for route in solution
    )


# =========================================================
# 8. Generate Unique Neighborhood Candidates
# =========================================================

def generate_candidates(
    solution,
    instance,
    num_candidates,
    rng=None,
    max_attempt_factor=50
):
    """
    Generate multiple unique feasible neighborhood
    candidates.

    Parameters
    ----------
    solution : list[list[int]]

    instance : CVRPInstance

    num_candidates : int
        Desired number of unique candidates.

    rng : random.Random or None

    max_attempt_factor : int
        Maximum attempts =
        num_candidates * max_attempt_factor.

    Returns
    -------
    candidates : list[list[list[int]]]

    operators : list[str]
        Operator used to produce each candidate.
    """

    if rng is None:

        rng = random.Random()

    if num_candidates <= 0:

        raise ValueError(
            "num_candidates must be positive."
        )

    candidates = []

    operators = []

    seen = {
        solution_signature(
            solution
        )
    }

    max_attempts = (
        num_candidates
        *
        max_attempt_factor
    )

    attempts = 0

    while (
        len(candidates)
        <
        num_candidates
        and
        attempts
        <
        max_attempts
    ):

        attempts += 1

        (
            candidate,
            operator_name
        ) = random_neighbor(
            solution=
                solution,
            instance=
                instance,
            rng=
                rng
        )

        if candidate is None:

            continue

        signature = (
            solution_signature(
                candidate
            )
        )

        if signature in seen:

            continue

        if not is_solution_feasible(
            candidate,
            instance
        ):

            continue

        seen.add(
            signature
        )

        candidates.append(
            candidate
        )

        operators.append(
            operator_name
        )

    return (
        candidates,
        operators
    )


# =========================================================
# 9. Test
# =========================================================

if __name__ == "__main__":

    print(
        "=" * 70
    )

    print(
        "Unified Neighborhood Operators Test"
    )

    print(
        "=" * 70
    )

    print()

    for size in PROBLEM_SIZES:

        # -------------------------------------------------
        # Problem
        # -------------------------------------------------

        (
            instance,
            distance_matrix
        ) = build_cvrp_problem(

            num_customers=size,

            capacity=
                VEHICLE_CAPACITY,

            demand_low=
                DEMAND_LOW,

            demand_high=
                DEMAND_HIGH,

            seed=
                GLOBAL_SEED + size
        )

        # -------------------------------------------------
        # Initial solution
        # -------------------------------------------------

        solution = (
            generate_initial_solution(

                instance=
                    instance,

                shuffle=
                    True,

                seed=
                    GLOBAL_SEED + size
            )
        )

        initial_cost = (
            solution_cost(
                solution,
                distance_matrix
            )
        )

        rng = (
            random.Random(
                GLOBAL_SEED + size
            )
        )

        print(
            f"CVRP{size}"
        )

        print(
            "-" * 70
        )

        print(
            "Initial cost:",
            round(
                initial_cost,
                4
            )
        )

        print(
            "Initial feasible:",
            is_solution_feasible(
                solution,
                instance
            )
        )

        # -------------------------------------------------
        # Relocate
        # -------------------------------------------------

        relocated = (
            relocate(
                solution=
                    solution,
                instance=
                    instance,
                rng=
                    rng
            )
        )

        print(
            "Relocate feasible:",
            (
                relocated is not None
                and
                is_solution_feasible(
                    relocated,
                    instance
                )
            )
        )

        # -------------------------------------------------
        # Swap
        # -------------------------------------------------

        swapped = (
            swap(
                solution=
                    solution,
                instance=
                    instance,
                rng=
                    rng
            )
        )

        print(
            "Swap feasible:",
            (
                swapped is not None
                and
                is_solution_feasible(
                    swapped,
                    instance
                )
            )
        )

        # -------------------------------------------------
        # 2-opt
        # -------------------------------------------------

        optimized = (
            two_opt(
                solution=
                    solution,
                instance=
                    instance,
                rng=
                    rng
            )
        )

        print(
            "2-opt feasible:",
            (
                optimized is not None
                and
                is_solution_feasible(
                    optimized,
                    instance
                )
            )
        )

        # -------------------------------------------------
        # Generate 100 candidates
        # -------------------------------------------------

        (
            candidates,
            operator_names
        ) = generate_candidates(

            solution=
                solution,

            instance=
                instance,

            num_candidates=
                100,

            rng=
                rng
        )

        unique_signatures = {
            solution_signature(
                candidate
            )
            for candidate in candidates
        }

        print(
            "Generated candidates:",
            len(candidates)
        )

        print(
            "Unique candidates:",
            len(
                unique_signatures
            )
        )

        print(
            "All candidates feasible:",
            all(
                is_solution_feasible(
                    candidate,
                    instance
                )
                for candidate
                in candidates
            )
        )

        print(
            "Relocate count:",
            operator_names.count(
                "relocate"
            )
        )

        print(
            "Swap count:",
            operator_names.count(
                "swap"
            )
        )

        print(
            "2-opt count:",
            operator_names.count(
                "two_opt"
            )
        )

        print()