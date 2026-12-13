# -*- coding: utf-8 -*-

"""
check.py

Simple CVRPLib adapter sanity check.

This version intentionally avoids OR-Tools / CP-SAT.

Benchmark subset:
    A-n32-k5
    B-n50-k7
    E-n76-k14
    P-n101-k4
    F-n135-k7
    M-n200-k17

Main checks:
1. Load CVRPLib instance
2. Parse required vehicle count k
3. Normalize coordinates for HGNN input
4. Generate exactly k feasible routes
5. Check customer coverage and capacity feasibility

IMPORTANT:
- Original CVRPLib coordinates are preserved for exact objective calculation.
- Normalized coordinates are only for HGNN input.
"""

from pathlib import Path
from dataclasses import dataclass
import re
import numpy as np

from cvrplib_loader import (
    load_cvrplib_instance,
)


# ============================================================
# Configuration
# ============================================================

ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

DATA_DIR = (
    ROOT
    /
    "data_all"
    /
    "cvrplib"
)

INSTANCE_NAMES = [
    "A-n32-k5",
    "B-n50-k7",
    "E-n76-k14",
    "P-n101-k4",
    "F-n135-k7",
    "M-n200-k17",
]

BASE_SEED = 20260914


# ============================================================
# Parse k
# ============================================================

def parse_vehicle_count(
    instance_name,
):
    """
    Parse the required vehicle count k from names such as:

        A-n32-k5
        B-n50-k7
        M-n200-k17
    """

    match = re.search(
        r"-k(\d+)$",
        instance_name,
        flags=re.IGNORECASE,
    )

    if match is None:

        raise ValueError(
            f"Cannot parse vehicle count from: "
            f"{instance_name}"
        )

    return int(
        match.group(1)
    )


# ============================================================
# Coordinate normalization
# ============================================================

def normalize_coordinates_isotropic(
    coordinates,
):
    """
    Translate coordinates to zero origin and divide both
    x and y by one common scale.

    This preserves the geometric aspect ratio.

    The maximum spatial span becomes 1.

    IMPORTANT:
    These coordinates are only intended for HGNN input.
    Exact CVRPLib objective values must still use original
    coordinates / integer EUC_2D distances.
    """

    coordinates = np.asarray(
        coordinates,
        dtype=np.float64,
    )

    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
    ):

        raise ValueError(
            "coordinates must have shape (N, 2)"
        )

    mins = coordinates.min(
        axis=0
    )

    shifted = (
        coordinates
        -
        mins
    )

    spans = shifted.max(
        axis=0
    )

    scale = float(
        np.max(
            spans
        )
    )

    if scale < 1e-12:
        scale = 1.0

    normalized = (
        shifted
        /
        scale
    )

    return normalized


# ============================================================
# Object-style adapter
# ============================================================

@dataclass
class CVRPLibInstanceAdapter:

    name: str

    dimension: int

    capacity: float

    depot: int

    coordinates: np.ndarray

    raw_coordinates: np.ndarray

    demands: np.ndarray

    num_vehicles: int


def build_cvrplib_adapter(
    instance_dict,
):
    """
    Convert dictionary-style CVRPLib data into an object
    compatible with existing HGNN code.
    """

    name = instance_dict[
        "name"
    ]

    raw_coordinates = np.asarray(
        instance_dict[
            "coordinates"
        ],
        dtype=np.float64,
    )

    demands = np.asarray(
        instance_dict[
            "demands"
        ],
        dtype=np.float64,
    )

    num_vehicles = (
        parse_vehicle_count(
            name
        )
    )

    hgnn_coordinates = (
        normalize_coordinates_isotropic(
            raw_coordinates
        )
    )

    return CVRPLibInstanceAdapter(

        name=name,

        dimension=int(
            instance_dict[
                "dimension"
            ]
        ),

        capacity=float(
            instance_dict[
                "capacity"
            ]
        ),

        depot=int(
            instance_dict[
                "depot"
            ]
        ),

        coordinates=
            hgnn_coordinates,

        raw_coordinates=
            raw_coordinates,

        demands=
            demands,

        num_vehicles=
            num_vehicles,
    )


# ============================================================
# Route utilities
# ============================================================

def route_load(
    route,
    demands,
):

    return float(
        sum(
            demands[node]
            for node in route
        )
    )


# ============================================================
# Strict feasibility check
# ============================================================

def is_cvrplib_solution_feasible(
    solution,
    instance,
    require_exact_vehicle_count=True,
):
    """
    Check:

    1. Exactly k routes if requested
    2. No empty route
    3. Depot is not inside customer routes
    4. Every customer appears exactly once
    5. Every route satisfies capacity
    """

    n = instance.dimension

    capacity = instance.capacity

    demands = instance.demands

    k = instance.num_vehicles

    # --------------------------------------------------------
    # Exact route count
    # --------------------------------------------------------

    if require_exact_vehicle_count:

        if len(solution) != k:
            return False

    # --------------------------------------------------------
    # No empty routes
    # --------------------------------------------------------

    for route in solution:

        if len(route) == 0:
            return False

    # --------------------------------------------------------
    # Collect customers
    # --------------------------------------------------------

    visited = []

    for route in solution:

        for node in route:

            if node == 0:
                return False

            if (
                node < 1
                or
                node >= n
            ):
                return False

            visited.append(
                node
            )

    expected = list(
        range(
            1,
            n,
        )
    )

    if (
        sorted(
            visited
        )
        !=
        expected
    ):
        return False

    # --------------------------------------------------------
    # Capacity
    # --------------------------------------------------------

    for route in solution:

        load = route_load(
            route,
            demands,
        )

        if (
            load
            >
            capacity + 1e-9
        ):
            return False

    return True


# ============================================================
# Simple randomized initial solution
# ============================================================

def generate_cvrplib_initial_solution(
    instance,
    seed=None,
):
    """
    Generate exactly k feasible routes.

    Strategy:
    ---------
    1. Sort customers primarily by descending demand.
    2. Use randomized best-fit insertion.
    3. If fewer than k routes are produced, split existing routes.
    4. Repeat if more than k routes are required.

    This is intentionally simple and does not use route distance.
    """

    rng = np.random.default_rng(
        seed
    )

    n = instance.dimension

    k = instance.num_vehicles

    capacity = float(
        instance.capacity
    )

    demands = instance.demands

    customers = list(
        range(
            1,
            n,
        )
    )

    # ========================================================
    # Basic checks
    # ========================================================

    total_demand = float(
        sum(
            demands[c]
            for c in customers
        )
    )

    total_capacity = (
        k
        *
        capacity
    )

    if (
        total_demand
        >
        total_capacity + 1e-9
    ):

        raise RuntimeError(
            f"{instance.name}: "
            f"total demand={total_demand:.2f} "
            f"> fleet capacity={total_capacity:.2f}"
        )

    if len(customers) < k:

        raise RuntimeError(
            f"{instance.name}: fewer customers "
            f"than required vehicles."
        )

    for c in customers:

        if (
            demands[c]
            >
            capacity + 1e-9
        ):

            raise RuntimeError(
                f"{instance.name}: "
                f"customer {c} demand "
                f"{demands[c]} exceeds "
                f"capacity {capacity}."
            )

    # ========================================================
    # Randomized attempts
    # ========================================================

    max_attempts = 1000

    best_route_count = float(
        "inf"
    )

    best_routes = None

    for _ in range(
        max_attempts
    ):

        # ----------------------------------------------------
        # Random tie-breaking
        # ----------------------------------------------------

        random_keys = {
            c: float(
                rng.random()
            )
            for c in customers
        }

        order = sorted(
            customers,
            key=lambda c: (
                -float(
                    demands[c]
                ),
                random_keys[c],
            ),
        )

        routes = []

        loads = []

        # ====================================================
        # Randomized best-fit
        # ====================================================

        for customer in order:

            demand = float(
                demands[
                    customer
                ]
            )

            feasible_routes = []

            for route_idx in range(
                len(
                    routes
                )
            ):

                new_load = (
                    loads[
                        route_idx
                    ]
                    +
                    demand
                )

                if (
                    new_load
                    <=
                    capacity + 1e-9
                ):

                    residual = (
                        capacity
                        -
                        new_load
                    )

                    feasible_routes.append(
                        (
                            residual,
                            route_idx,
                        )
                    )

            # ------------------------------------------------
            # Fit into existing route
            # ------------------------------------------------

            if feasible_routes:

                feasible_routes.sort(
                    key=lambda item:
                        item[0]
                )

                # Use the best or second-best fit
                top_n = min(
                    2,
                    len(
                        feasible_routes
                    ),
                )

                chosen_position = int(
                    rng.integers(
                        0,
                        top_n,
                    )
                )

                target_route = (
                    feasible_routes[
                        chosen_position
                    ][1]
                )

                insert_position = int(
                    rng.integers(
                        0,
                        len(
                            routes[
                                target_route
                            ]
                        )
                        + 1,
                    )
                )

                routes[
                    target_route
                ].insert(
                    insert_position,
                    customer,
                )

                loads[
                    target_route
                ] += demand

            # ------------------------------------------------
            # New route
            # ------------------------------------------------

            else:

                routes.append(
                    [
                        customer
                    ]
                )

                loads.append(
                    demand
                )

        # ----------------------------------------------------
        # Keep diagnostics
        # ----------------------------------------------------

        if (
            len(routes)
            <
            best_route_count
        ):

            best_route_count = (
                len(routes)
            )

            best_routes = [
                route.copy()
                for route in routes
            ]

        # More routes than allowed
        if len(routes) > k:
            continue

        # ====================================================
        # Split until exactly k routes
        # ====================================================

        while (
            len(routes)
            <
            k
        ):

            splittable = [
                idx
                for idx, route
                in enumerate(
                    routes
                )
                if len(route) >= 2
            ]

            if not splittable:
                break

            # Prefer a long route
            longest_length = max(
                len(
                    routes[
                        idx
                    ]
                )
                for idx
                in splittable
            )

            candidates = [
                idx
                for idx
                in splittable
                if (
                    len(
                        routes[
                            idx
                        ]
                    )
                    ==
                    longest_length
                )
            ]

            source_idx = int(
                rng.choice(
                    candidates
                )
            )

            source_route = (
                routes[
                    source_idx
                ]
            )

            split_point = int(
                rng.integers(
                    1,
                    len(
                        source_route
                    ),
                )
            )

            route_a = (
                source_route[
                    :split_point
                ]
            )

            route_b = (
                source_route[
                    split_point:
                ]
            )

            routes[
                source_idx
            ] = route_a

            routes.append(
                route_b
            )

        # ====================================================
        # Final validation
        # ====================================================

        if (
            len(routes) == k
            and
            is_cvrplib_solution_feasible(
                routes,
                instance,
                require_exact_vehicle_count=True,
            )
        ):

            # Randomize route order
            permutation = (
                rng.permutation(
                    k
                )
            )

            routes = [
                routes[
                    int(i)
                ]
                for i
                in permutation
            ]

            return routes

    # ========================================================
    # Failure
    # ========================================================

    raise RuntimeError(
        f"{instance.name}: failed to "
        f"construct exactly {k} feasible "
        f"routes after {max_attempts} attempts. "
        f"Best route count found="
        f"{best_route_count}."
    )


# ============================================================
# Print summary
# ============================================================

def print_instance_summary(
    instance,
):

    raw = (
        instance.raw_coordinates
    )

    normalized = (
        instance.coordinates
    )

    print()

    print(
        "=" * 70
    )

    print(
        f"Instance       : "
        f"{instance.name}"
    )

    print(
        f"Nodes          : "
        f"{instance.dimension}"
    )

    print(
        f"Vehicles       : "
        f"{instance.num_vehicles}"
    )

    print(
        f"Capacity       : "
        f"{instance.capacity}"
    )

    print(
        f"Raw x range    : "
        f"["
        f"{raw[:, 0].min():.3f}, "
        f"{raw[:, 0].max():.3f}"
        f"]"
    )

    print(
        f"Raw y range    : "
        f"["
        f"{raw[:, 1].min():.3f}, "
        f"{raw[:, 1].max():.3f}"
        f"]"
    )

    print(
        f"HGNN x range   : "
        f"["
        f"{normalized[:, 0].min():.6f}, "
        f"{normalized[:, 0].max():.6f}"
        f"]"
    )

    print(
        f"HGNN y range   : "
        f"["
        f"{normalized[:, 1].min():.6f}, "
        f"{normalized[:, 1].max():.6f}"
        f"]"
    )

    print(
        "=" * 70
    )


# ============================================================
# Main
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "CVRPLib adapter sanity check"
    )

    print(
        "=" * 70
    )

    success_count = 0

    for index, name in enumerate(
        INSTANCE_NAMES
    ):

        instance_path = (
            DATA_DIR
            /
            f"{name}.vrp"
        )

        if not instance_path.exists():

            print()

            print(
                f"[ERROR] Missing file: "
                f"{instance_path}"
            )

            continue

        # ----------------------------------------------------
        # Load raw instance
        # ----------------------------------------------------

        raw_instance = (
            load_cvrplib_instance(
                instance_path
            )
        )

        # ----------------------------------------------------
        # Build adapter
        # ----------------------------------------------------

        instance = (
            build_cvrplib_adapter(
                raw_instance
            )
        )

        # ----------------------------------------------------
        # Print metadata
        # ----------------------------------------------------

        print_instance_summary(
            instance
        )

        # ----------------------------------------------------
        # Generate initial solution
        # ----------------------------------------------------

        seed = (
            BASE_SEED
            +
            index
        )

        solution = (
            generate_cvrplib_initial_solution(
                instance,
                seed=seed,
            )
        )

        loads = [
            route_load(
                route,
                instance.demands,
            )
            for route
            in solution
        ]

        feasible = (
            is_cvrplib_solution_feasible(
                solution,
                instance,
                require_exact_vehicle_count=True,
            )
        )

        print(
            f"Initial routes : "
            f"{len(solution)}"
        )

        print(
            "Route loads    : "
            +
            str(
                [
                    round(
                        x,
                        2,
                    )
                    for x
                    in loads
                ]
            )
        )

        print(
            f"Feasible       : "
            f"{feasible}"
        )

        print(
            "-" * 70
        )

        if feasible:
            success_count += 1

    # ========================================================
    # Final summary
    # ========================================================

    print()

    print(
        "=" * 70
    )

    print(
        "Final summary"
    )

    print(
        "=" * 70
    )

    print(
        f"Passed instances : "
        f"{success_count}"
        f"/"
        f"{len(INSTANCE_NAMES)}"
    )

    if (
        success_count
        ==
        len(
            INSTANCE_NAMES
        )
    ):

        print(
            "Status           : "
            "ALL PASSED"
        )

    else:

        print(
            "Status           : "
            "CHECK FAILED INSTANCES"
        )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()