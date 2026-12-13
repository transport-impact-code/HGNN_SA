# -*- coding: utf-8 -*-

from dataclasses import dataclass

import numpy as np

from config import (
    PROBLEM_SIZES,
    VEHICLE_CAPACITY,
    DEMAND_LOW,
    DEMAND_HIGH,
    GLOBAL_SEED
)


# =========================================================
# 1. CVRP Instance Definition
# =========================================================

@dataclass
class CVRPInstance:
    """
    Data container for one CVRP instance.

    Attributes
    ----------
    num_customers : int
        Number of customer nodes.

    coordinates : np.ndarray
        Node coordinates with shape:
        [num_customers + 1, 2]

        Node 0 is the depot.

    demands : np.ndarray
        Demand vector with shape:
        [num_customers + 1]

        demands[0] = 0 for the depot.

    capacity : int
        Vehicle capacity.

    depot : int
        Depot node index.
    """

    num_customers: int

    coordinates: np.ndarray

    demands: np.ndarray

    capacity: int

    depot: int = 0


# =========================================================
# 2. Generate CVRP Instance
# =========================================================

def generate_cvrp_instance(
    num_customers,
    capacity=VEHICLE_CAPACITY,
    demand_low=DEMAND_LOW,
    demand_high=DEMAND_HIGH,
    seed=GLOBAL_SEED
):
    """
    Generate one synthetic CVRP instance.

    Node coordinates are sampled independently from:

        Uniform([0, 1]^2)

    Customer demands are sampled as integers from:

        {demand_low, ..., demand_high}

    Depot demand is fixed to zero.

    Parameters
    ----------
    num_customers : int
        Number of customers.

    capacity : int
        Vehicle capacity.

    demand_low : int
        Minimum customer demand.

    demand_high : int
        Maximum customer demand.

    seed : int
        Random seed.

    Returns
    -------
    CVRPInstance
    """

    # -----------------------------------------------------
    # Input checks
    # -----------------------------------------------------

    if num_customers <= 0:
        raise ValueError(
            "num_customers must be positive."
        )

    if capacity <= 0:
        raise ValueError(
            "capacity must be positive."
        )

    if demand_low <= 0:
        raise ValueError(
            "demand_low must be positive."
        )

    if demand_high < demand_low:
        raise ValueError(
            "demand_high must be >= demand_low."
        )

    if demand_high > capacity:
        raise ValueError(
            "Maximum customer demand cannot exceed "
            "vehicle capacity."
        )

    # -----------------------------------------------------
    # Random generator
    # -----------------------------------------------------

    rng = np.random.default_rng(
        seed
    )

    # -----------------------------------------------------
    # Coordinates
    #
    # Node 0:
    # depot
    #
    # Nodes 1 ... n:
    # customers
    # -----------------------------------------------------

    coordinates = rng.uniform(
        low=0.0,
        high=1.0,
        size=(
            num_customers + 1,
            2
        )
    ).astype(
        np.float64
    )

    # -----------------------------------------------------
    # Customer demands
    # -----------------------------------------------------

    demands = np.zeros(
        num_customers + 1,
        dtype=np.int64
    )

    demands[1:] = rng.integers(
        low=demand_low,
        high=demand_high + 1,
        size=num_customers
    )

    # -----------------------------------------------------
    # Build instance
    # -----------------------------------------------------

    instance = CVRPInstance(
        num_customers=num_customers,
        coordinates=coordinates,
        demands=demands,
        capacity=capacity,
        depot=0
    )

    return instance


# =========================================================
# 3. Build Euclidean Distance Matrix
# =========================================================

def build_distance_matrix(
    instance
):
    """
    Construct the full Euclidean distance matrix.

    Parameters
    ----------
    instance : CVRPInstance

    Returns
    -------
    np.ndarray
        Distance matrix with shape:

        [num_nodes, num_nodes]
    """

    coordinates = (
        instance.coordinates
    )

    # -----------------------------------------------------
    # Pairwise coordinate differences
    # -----------------------------------------------------

    diff = (
        coordinates[:, None, :]
        -
        coordinates[None, :, :]
    )

    # -----------------------------------------------------
    # Euclidean distance
    # -----------------------------------------------------

    distance_matrix = np.sqrt(
        np.sum(
            diff ** 2,
            axis=2
        )
    )

    return distance_matrix.astype(
        np.float64
    )


# =========================================================
# 4. Validate CVRP Instance
# =========================================================

def validate_instance(
    instance
):
    """
    Validate basic consistency of a CVRP instance.

    Returns
    -------
    bool
    """

    expected_nodes = (
        instance.num_customers + 1
    )

    # -----------------------------------------------------
    # Coordinates
    # -----------------------------------------------------

    if (
        instance.coordinates.shape
        !=
        (
            expected_nodes,
            2
        )
    ):
        return False

    # -----------------------------------------------------
    # Demands
    # -----------------------------------------------------

    if (
        instance.demands.shape
        !=
        (
            expected_nodes,
        )
    ):
        return False

    # -----------------------------------------------------
    # Depot
    # -----------------------------------------------------

    if (
        instance.depot
        !=
        0
    ):
        return False

    if (
        instance.demands[
            instance.depot
        ]
        !=
        0
    ):
        return False

    # -----------------------------------------------------
    # Customer demands
    # -----------------------------------------------------

    if np.any(
        instance.demands[1:]
        <=
        0
    ):
        return False

    if np.any(
        instance.demands[1:]
        >
        instance.capacity
    ):
        return False

    # -----------------------------------------------------
    # Coordinates inside [0, 1]
    # -----------------------------------------------------

    if np.any(
        instance.coordinates
        <
        0.0
    ):
        return False

    if np.any(
        instance.coordinates
        >
        1.0
    ):
        return False

    return True


# =========================================================
# 5. Instance Summary
# =========================================================

def print_instance_summary(
    instance
):
    """
    Print basic statistics of one CVRP instance.
    """

    total_demand = int(
        np.sum(
            instance.demands
        )
    )

    mean_demand = float(
        np.mean(
            instance.demands[1:]
        )
    )

    minimum_vehicles = int(
        np.ceil(
            total_demand
            /
            instance.capacity
        )
    )

    print(
        "=" * 70
    )

    print(
        f"CVRP{instance.num_customers} Instance"
    )

    print(
        "=" * 70
    )

    print(
        "Number of customers:",
        instance.num_customers
    )

    print(
        "Number of nodes:",
        instance.num_customers + 1
    )

    print(
        "Depot index:",
        instance.depot
    )

    print(
        "Vehicle capacity:",
        instance.capacity
    )

    print(
        "Total customer demand:",
        total_demand
    )

    print(
        "Mean customer demand:",
        round(
            mean_demand,
            4
        )
    )

    print(
        "Minimum vehicles by capacity:",
        minimum_vehicles
    )

    print(
        "Coordinate range:"
    )

    print(
        "  x:",
        round(
            float(
                np.min(
                    instance.coordinates[:, 0]
                )
            ),
            4
        ),
        "to",
        round(
            float(
                np.max(
                    instance.coordinates[:, 0]
                )
            ),
            4
        )
    )

    print(
        "  y:",
        round(
            float(
                np.min(
                    instance.coordinates[:, 1]
                )
            ),
            4
        ),
        "to",
        round(
            float(
                np.max(
                    instance.coordinates[:, 1]
                )
            ),
            4
        )
    )

    print(
        "Valid instance:",
        validate_instance(
            instance
        )
    )

    print(
        "=" * 70
    )


# =========================================================
# 6. Unified Problem Builder
# =========================================================

def build_cvrp_problem(
    num_customers,
    capacity=VEHICLE_CAPACITY,
    demand_low=DEMAND_LOW,
    demand_high=DEMAND_HIGH,
    seed=GLOBAL_SEED
):
    """
    Generate one CVRP instance together with
    its Euclidean distance matrix.

    Returns
    -------
    instance : CVRPInstance

    distance_matrix : np.ndarray
    """

    instance = (
        generate_cvrp_instance(
            num_customers=
                num_customers,
            capacity=
                capacity,
            demand_low=
                demand_low,
            demand_high=
                demand_high,
            seed=
                seed
        )
    )

    if not validate_instance(
        instance
    ):
        raise RuntimeError(
            "Generated CVRP instance failed validation."
        )

    distance_matrix = (
        build_distance_matrix(
            instance
        )
    )

    return (
        instance,
        distance_matrix
    )


# =========================================================
# 7. Test
# =========================================================

if __name__ == "__main__":

    print(
        "=" * 70
    )

    print(
        "Unified CVRP Instance Generator Test"
    )

    print(
        "=" * 70
    )

    print()

    for size in PROBLEM_SIZES:

        instance, distance_matrix = (
            build_cvrp_problem(
                num_customers=size,
                capacity=VEHICLE_CAPACITY,
                demand_low=DEMAND_LOW,
                demand_high=DEMAND_HIGH,
                seed=GLOBAL_SEED + size
            )
        )

        print_instance_summary(
            instance
        )

        print(
            "Distance matrix shape:",
            distance_matrix.shape
        )

        print(
            "Distance matrix symmetric:",
            np.allclose(
                distance_matrix,
                distance_matrix.T
            )
        )

        print(
            "Distance diagonal zero:",
            np.allclose(
                np.diag(
                    distance_matrix
                ),
                0.0
            )
        )

        print()