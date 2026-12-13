# -*- coding: utf-8 -*-

import numpy as np

from config import (
    PROBLEM_SIZES,
    VEHICLE_CAPACITY,
    DEMAND_LOW,
    DEMAND_HIGH,
    GLOBAL_SEED
)

from generator import (
    CVRPInstance,
    build_cvrp_problem
)


# =========================================================
# 1. Route Demand
# =========================================================

def route_demand(
    route,
    instance
):
    """
    Calculate the total customer demand of one route.

    Parameters
    ----------
    route : list[int]
        Example:
        [0, 3, 5, 8, 0]

    instance : CVRPInstance

    Returns
    -------
    int
        Total demand of all customers in the route.
    """

    total_demand = 0

    for node in route:

        # Depot has zero demand
        if node == instance.depot:
            continue

        total_demand += int(
            instance.demands[node]
        )

    return total_demand


# =========================================================
# 2. Route Cost
# =========================================================

def route_cost(
    route,
    distance_matrix
):
    """
    Calculate the exact travel cost of one ordered route.

    Parameters
    ----------
    route : list[int]
        Example:
        [0, 3, 5, 8, 0]

    distance_matrix : np.ndarray

    Returns
    -------
    float
        Total Euclidean travel distance.
    """

    if len(route) < 2:
        return 0.0

    total_cost = 0.0

    for i in range(
        len(route) - 1
    ):

        node_i = route[i]

        node_j = route[i + 1]

        total_cost += float(
            distance_matrix[
                node_i,
                node_j
            ]
        )

    return total_cost


# =========================================================
# 3. Route Feasibility
# =========================================================

def is_route_feasible(
    route,
    instance
):
    """
    Check whether one route is feasible.

    Conditions:
    1. Route starts at the depot.
    2. Route ends at the depot.
    3. All node indices are valid.
    4. No customer appears more than once within the route.
    5. Total customer demand does not exceed vehicle capacity.
    """

    # -----------------------------------------------------
    # Basic route structure
    # -----------------------------------------------------

    if len(route) < 2:
        return False

    if (
        route[0]
        !=
        instance.depot
    ):
        return False

    if (
        route[-1]
        !=
        instance.depot
    ):
        return False

    # -----------------------------------------------------
    # Node index validity
    # -----------------------------------------------------

    valid_min = 0

    valid_max = (
        instance.num_customers
    )

    for node in route:

        if (
            node < valid_min
            or
            node > valid_max
        ):
            return False

    # -----------------------------------------------------
    # Customer duplication inside one route
    # -----------------------------------------------------

    customers = [
        node
        for node in route
        if node != instance.depot
    ]

    if (
        len(customers)
        !=
        len(set(customers))
    ):
        return False

    # -----------------------------------------------------
    # Capacity constraint
    # -----------------------------------------------------

    total_demand = (
        route_demand(
            route,
            instance
        )
    )

    if (
        total_demand
        >
        instance.capacity
    ):
        return False

    return True


# =========================================================
# 4. Solution Cost
# =========================================================

def solution_cost(
    solution,
    distance_matrix
):
    """
    Calculate the total exact cost of one CVRP solution.

    Parameters
    ----------
    solution : list[list[int]]

        Example:

        [
            [0, 1, 2, 0],
            [0, 3, 4, 5, 0]
        ]

    distance_matrix : np.ndarray

    Returns
    -------
    float
    """

    total_cost = 0.0

    for route in solution:

        total_cost += route_cost(
            route,
            distance_matrix
        )

    return float(
        total_cost
    )


# =========================================================
# 5. Solution Feasibility
# =========================================================

def is_solution_feasible(
    solution,
    instance
):
    """
    Check whether a complete CVRP solution is feasible.

    Conditions:
    1. Solution contains at least one route.
    2. Every route is feasible.
    3. Every customer appears exactly once.
    4. No customer is omitted.
    5. No customer is duplicated.
    """

    if not solution:
        return False

    visited_customers = []

    # -----------------------------------------------------
    # Check every route
    # -----------------------------------------------------

    for route in solution:

        if not is_route_feasible(
            route,
            instance
        ):
            return False

        for node in route:

            if (
                node
                ==
                instance.depot
            ):
                continue

            visited_customers.append(
                node
            )

    # -----------------------------------------------------
    # Expected customer set
    # -----------------------------------------------------

    expected_customers = list(
        range(
            1,
            instance.num_customers + 1
        )
    )

    # -----------------------------------------------------
    # Must match exactly
    # -----------------------------------------------------

    if (
        sorted(
            visited_customers
        )
        !=
        expected_customers
    ):
        return False

    return True


# =========================================================
# 6. Generate Initial Feasible Solution
# =========================================================

def generate_initial_solution(
    instance,
    shuffle=False,
    seed=None
):
    """
    Generate an initial feasible CVRP solution using
    a simple sequential capacity-packing strategy.

    Customers are considered one by one.

    If the next customer can be inserted into the current
    vehicle without violating capacity, it is appended.

    Otherwise, the current route is closed and a new route
    is started.

    Parameters
    ----------
    instance : CVRPInstance

    shuffle : bool
        Whether to shuffle the customer order before packing.

    seed : int or None
        Random seed used when shuffle=True.

    Returns
    -------
    solution : list[list[int]]
    """

    customers = list(
        range(
            1,
            instance.num_customers + 1
        )
    )

    # -----------------------------------------------------
    # Optional random order
    # -----------------------------------------------------

    if shuffle:

        rng = (
            np.random.default_rng(
                seed
            )
        )

        rng.shuffle(
            customers
        )

    solution = []

    current_route = [
        instance.depot
    ]

    current_load = 0

    # -----------------------------------------------------
    # Sequential packing
    # -----------------------------------------------------

    for customer in customers:

        customer_demand = int(
            instance.demands[
                customer
            ]
        )

        # -------------------------------------------------
        # Safety check
        # -------------------------------------------------

        if (
            customer_demand
            >
            instance.capacity
        ):

            raise ValueError(
                f"Customer {customer} demand "
                f"{customer_demand} exceeds "
                f"vehicle capacity "
                f"{instance.capacity}."
            )

        # -------------------------------------------------
        # Append to current route if capacity allows
        # -------------------------------------------------

        if (
            current_load
            +
            customer_demand
            <=
            instance.capacity
        ):

            current_route.append(
                customer
            )

            current_load += (
                customer_demand
            )

        # -------------------------------------------------
        # Otherwise close current route
        # -------------------------------------------------

        else:

            current_route.append(
                instance.depot
            )

            solution.append(
                current_route
            )

            current_route = [
                instance.depot,
                customer
            ]

            current_load = (
                customer_demand
            )

    # -----------------------------------------------------
    # Close final route
    # -----------------------------------------------------

    if (
        len(current_route)
        >
        1
    ):

        current_route.append(
            instance.depot
        )

        solution.append(
            current_route
        )

    # -----------------------------------------------------
    # Final safety validation
    # -----------------------------------------------------

    if not is_solution_feasible(
        solution,
        instance
    ):

        raise RuntimeError(
            "Generated initial solution is infeasible."
        )

    return solution


# =========================================================
# 7. Solution Summary
# =========================================================

def print_solution(
    solution,
    instance,
    distance_matrix
):
    """
    Print detailed information of one CVRP solution.
    """

    print(
        "=" * 70
    )

    print(
        f"CVRP{instance.num_customers} Solution"
    )

    print(
        "=" * 70
    )

    print(
        "Number of customers:",
        instance.num_customers
    )

    print(
        "Vehicle capacity:",
        instance.capacity
    )

    print(
        "Number of routes:",
        len(solution)
    )

    print()

    # -----------------------------------------------------
    # Print every route
    # -----------------------------------------------------

    for (
        route_id,
        route
    ) in enumerate(
        solution,
        start=1
    ):

        demand = (
            route_demand(
                route,
                instance
            )
        )

        cost = (
            route_cost(
                route,
                distance_matrix
            )
        )

        feasible = (
            is_route_feasible(
                route,
                instance
            )
        )

        print(
            f"Route {route_id}:"
        )

        print(
            "  Path:",
            route
        )

        print(
            "  Customers:",
            len(route) - 2
        )

        print(
            "  Demand:",
            demand,
            "/",
            instance.capacity
        )

        print(
            "  Cost:",
            round(
                cost,
                4
            )
        )

        print(
            "  Feasible:",
            feasible
        )

        print()

    # -----------------------------------------------------
    # Solution totals
    # -----------------------------------------------------

    total_cost = (
        solution_cost(
            solution,
            distance_matrix
        )
    )

    feasible = (
        is_solution_feasible(
            solution,
            instance
        )
    )

    print(
        "-" * 70
    )

    print(
        "Total cost:",
        round(
            total_cost,
            4
        )
    )

    print(
        "Solution feasible:",
        feasible
    )

    print(
        "=" * 70
    )


# =========================================================
# 8. Compact Solution Statistics
# =========================================================

def solution_statistics(
    solution,
    instance,
    distance_matrix
):
    """
    Return compact numerical statistics for a solution.

    Returns
    -------
    dict
    """

    route_demands = [
        route_demand(
            route,
            instance
        )
        for route in solution
    ]

    route_costs = [
        route_cost(
            route,
            distance_matrix
        )
        for route in solution
    ]

    route_customer_counts = [
        len(route) - 2
        for route in solution
    ]

    stats = {

        "num_customers":
            instance.num_customers,

        "num_routes":
            len(solution),

        "total_cost":
            solution_cost(
                solution,
                distance_matrix
            ),

        "mean_route_cost":
            float(
                np.mean(
                    route_costs
                )
            ),

        "mean_route_demand":
            float(
                np.mean(
                    route_demands
                )
            ),

        "mean_customers_per_route":
            float(
                np.mean(
                    route_customer_counts
                )
            ),

        "max_route_demand":
            int(
                np.max(
                    route_demands
                )
            ),

        "feasible":
            is_solution_feasible(
                solution,
                instance
            )
    }

    return stats


# =========================================================
# 9. Unified Test
# =========================================================

if __name__ == "__main__":

    print(
        "=" * 70
    )

    print(
        "Unified CVRP Core Functions Test"
    )

    print(
        "=" * 70
    )

    print()

    for size in PROBLEM_SIZES:

        # -------------------------------------------------
        # Build problem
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
        # Initial feasible solution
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

        # -------------------------------------------------
        # Compact output
        # -------------------------------------------------

        stats = (
            solution_statistics(

                solution,

                instance,

                distance_matrix
            )
        )

        print(
            f"CVRP{size}"
        )

        print(
            "-" * 70
        )

        print(
            "Number of routes:",
            stats[
                "num_routes"
            ]
        )

        print(
            "Total cost:",
            round(
                stats[
                    "total_cost"
                ],
                4
            )
        )

        print(
            "Mean route cost:",
            round(
                stats[
                    "mean_route_cost"
                ],
                4
            )
        )

        print(
            "Mean route demand:",
            round(
                stats[
                    "mean_route_demand"
                ],
                4
            )
        )

        print(
            "Mean customers per route:",
            round(
                stats[
                    "mean_customers_per_route"
                ],
                4
            )
        )

        print(
            "Maximum route demand:",
            stats[
                "max_route_demand"
            ]
        )

        print(
            "Solution feasible:",
            stats[
                "feasible"
            ]
        )

        print()