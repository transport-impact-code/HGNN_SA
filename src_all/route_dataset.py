# -*- coding: utf-8 -*-

import pickle
import random
from collections import Counter

import numpy as np

from config import (
    PROBLEM_SIZES,
    VEHICLE_CAPACITY,
    DEMAND_LOW,
    DEMAND_HIGH,
    GLOBAL_SEED,
    NUM_INSTANCES,
    ROUTES_PER_INSTANCE,
    dataset_path
)

from generator import (
    build_cvrp_problem
)

from cvrp import (
    route_cost,
    is_route_feasible,
    is_solution_feasible,
    generate_initial_solution
)

from neighborhood import (
    random_neighbor
)


# =========================================================
# 1. Route Signature
# =========================================================

def route_signature(route):
    """
    Convert an ordered route into a hashable signature.

    Route order is intentionally retained because:

        [0, 1, 2, 3, 0]

    and

        [0, 3, 2, 1, 0]

    have different exact travel costs in general.

    Parameters
    ----------
    route : list[int]

    Returns
    -------
    tuple
    """

    return tuple(
        int(node)
        for node in route
    )


# =========================================================
# 2. Route to Node Features
# =========================================================

def route_to_node_features(
    route,
    instance
):
    """
    Convert one ordered CVRP route into node features.

    Node features:

        1. x coordinate
        2. y coordinate
        3. normalized demand
        4. normalized route position

    Important
    ---------
    The final depot is not duplicated in the HGNN input.

    For example:

        route = [0, 4, 7, 2, 0]

    HGNN nodes are:

        [0, 4, 7, 2]

    The return to the depot remains part of the exact
    route cost label but is implicit in the route
    representation.

    Returns
    -------
    np.ndarray
        Shape:

        [number_of_route_nodes, 4]
    """

    if not is_route_feasible(
        route,
        instance
    ):
        raise ValueError(
            "Cannot convert an infeasible route "
            "to node features."
        )

    # -----------------------------------------------------
    # Remove duplicated terminal depot.
    #
    # Original route:
    # [0, a, b, c, 0]
    #
    # Model nodes:
    # [0, a, b, c]
    # -----------------------------------------------------

    nodes = route[:-1]

    num_customers_in_route = (
        len(route) - 2
    )

    features = []

    for position, node in enumerate(
        nodes
    ):

        x = float(
            instance.coordinates[
                node,
                0
            ]
        )

        y = float(
            instance.coordinates[
                node,
                1
            ]
        )

        demand_norm = (
            float(
                instance.demands[
                    node
                ]
            )
            /
            float(
                instance.capacity
            )
        )

        # -------------------------------------------------
        # Position normalization
        #
        # Depot:
        # 0
        #
        # Last customer:
        # 1
        #
        # Example:
        #
        # [depot, c1, c2, c3]
        #
        # [0, 1/3, 2/3, 1]
        # -------------------------------------------------

        if (
            num_customers_in_route
            >
            0
        ):

            position_norm = (
                float(position)
                /
                float(
                    num_customers_in_route
                )
            )

        else:

            position_norm = 0.0

        features.append(
            [
                x,
                y,
                demand_norm,
                position_norm
            ]
        )

    return np.asarray(
        features,
        dtype=np.float32
    )


# =========================================================
# 3. Route to Training Sample
# =========================================================

def route_to_sample(
    route,
    instance,
    distance_matrix,
    instance_id,
    problem_size
):
    """
    Convert one feasible route into one supervised
    route-cost prediction sample.

    Returns
    -------
    dict
    """

    if not is_route_feasible(
        route,
        instance
    ):
        raise ValueError(
            "Route is infeasible."
        )

    node_features = (
        route_to_node_features(
            route,
            instance
        )
    )

    exact_cost = (
        route_cost(
            route,
            distance_matrix
        )
    )

    sample = {

        "instance_id":
            int(instance_id),

        "problem_size":
            int(problem_size),

        "route":
            list(route),

        "node_features":
            node_features,

        "cost":
            float(exact_cost),

        "num_route_customers":
            int(
                len(route) - 2
            )
    }

    return sample


# =========================================================
# 4. Add Unique Routes From One Solution
# =========================================================

def collect_routes_from_solution(
    solution,
    instance,
    distance_matrix,
    instance_id,
    problem_size,
    seen_routes,
    samples,
    target_routes
):
    """
    Collect unique route samples from one feasible solution.

    Parameters
    ----------
    seen_routes : set
        Route signatures already collected for this
        particular CVRP instance.

    samples : list
        Dataset list to append samples to.

    target_routes : int
        Target number of unique routes for this instance.

    Returns
    -------
    int
        Number of newly added routes.
    """

    added = 0

    for route in solution:

        if (
            len(samples)
            >=
            target_routes
        ):
            break

        signature = (
            route_signature(
                route
            )
        )

        if signature in seen_routes:
            continue

        if not is_route_feasible(
            route,
            instance
        ):
            continue

        sample = (
            route_to_sample(
                route=
                    route,
                instance=
                    instance,
                distance_matrix=
                    distance_matrix,
                instance_id=
                    instance_id,
                problem_size=
                    problem_size
            )
        )

        seen_routes.add(
            signature
        )

        samples.append(
            sample
        )

        added += 1

    return added


# =========================================================
# 5. Generate Route Samples for One Instance
# =========================================================

def generate_instance_route_samples(
    num_customers,
    instance_id,
    target_routes=ROUTES_PER_INSTANCE,
    base_seed=GLOBAL_SEED
):
    """
    Generate unique route-level samples from one
    synthetic CVRP instance.

    Procedure
    ---------
    1. Generate one CVRP instance.
    2. Generate an initial feasible solution.
    3. Collect unique routes from the solution.
    4. Perform a model-independent random walk through
       the feasible neighborhood.
    5. Collect newly observed unique routes until the
       requested target is reached.

    The random walk uses relocate, swap, and 2-opt
    neighborhood operators.

    Returns
    -------
    samples : list[dict]

    metadata : dict
    """

    if target_routes <= 0:

        raise ValueError(
            "target_routes must be positive."
        )

    # -----------------------------------------------------
    # Instance seed
    #
    # Different problem sizes and instance IDs receive
    # deterministic but different seeds.
    # -----------------------------------------------------

    instance_seed = (
        base_seed
        +
        num_customers * 10000
        +
        instance_id
    )

    walk_seed = (
        base_seed
        +
        num_customers * 100000
        +
        instance_id
    )

    # -----------------------------------------------------
    # Build CVRP instance
    # -----------------------------------------------------

    (
        instance,
        distance_matrix
    ) = build_cvrp_problem(

        num_customers=
            num_customers,

        capacity=
            VEHICLE_CAPACITY,

        demand_low=
            DEMAND_LOW,

        demand_high=
            DEMAND_HIGH,

        seed=
            instance_seed
    )

    # -----------------------------------------------------
    # Initial feasible solution
    # -----------------------------------------------------

    current_solution = (
        generate_initial_solution(

            instance=
                instance,

            shuffle=
                True,

            seed=
                instance_seed
        )
    )

    if not is_solution_feasible(
        current_solution,
        instance
    ):

        raise RuntimeError(
            "Initial solution is infeasible."
        )

    # -----------------------------------------------------
    # Per-instance containers
    # -----------------------------------------------------

    samples = []

    seen_routes = set()

    rng = (
        random.Random(
            walk_seed
        )
    )

    # -----------------------------------------------------
    # Collect initial routes
    # -----------------------------------------------------

    collect_routes_from_solution(

        solution=
            current_solution,

        instance=
            instance,

        distance_matrix=
            distance_matrix,

        instance_id=
            instance_id,

        problem_size=
            num_customers,

        seen_routes=
            seen_routes,

        samples=
            samples,

        target_routes=
            target_routes
    )

    # -----------------------------------------------------
    # Random neighborhood walk
    #
    # We deliberately do not use HGNN or exact-best
    # selection here. This prevents the route dataset from
    # being biased by a particular learned model.
    # -----------------------------------------------------

    max_walk_steps = max(
        5000,
        target_routes * 100
    )

    successful_moves = 0

    failed_moves = 0

    walk_steps = 0

    while (
        len(samples)
        <
        target_routes
        and
        walk_steps
        <
        max_walk_steps
    ):

        walk_steps += 1

        (
            neighbor,
            operator_name
        ) = random_neighbor(

            solution=
                current_solution,

            instance=
                instance,

            rng=
                rng
        )

        if neighbor is None:

            failed_moves += 1
            continue

        if not is_solution_feasible(
            neighbor,
            instance
        ):

            failed_moves += 1
            continue

        successful_moves += 1

        # -------------------------------------------------
        # Move to new state independently of route cost.
        #
        # This is a sampling walk, not an optimization
        # algorithm.
        # -------------------------------------------------

        current_solution = (
            neighbor
        )

        # -------------------------------------------------
        # Collect newly observed routes
        # -------------------------------------------------

        collect_routes_from_solution(

            solution=
                current_solution,

            instance=
                instance,

            distance_matrix=
                distance_matrix,

            instance_id=
                instance_id,

            problem_size=
                num_customers,

            seen_routes=
                seen_routes,

            samples=
                samples,

            target_routes=
                target_routes
        )

    # -----------------------------------------------------
    # Metadata
    # -----------------------------------------------------

    route_lengths = [
        sample[
            "num_route_customers"
        ]
        for sample in samples
    ]

    route_costs = [
        sample[
            "cost"
        ]
        for sample in samples
    ]

    metadata = {

        "instance_id":
            int(instance_id),

        "problem_size":
            int(num_customers),

        "instance_seed":
            int(instance_seed),

        "walk_seed":
            int(walk_seed),

        "target_routes":
            int(target_routes),

        "generated_routes":
            int(
                len(samples)
            ),

        "walk_steps":
            int(walk_steps),

        "successful_moves":
            int(successful_moves),

        "failed_moves":
            int(failed_moves),

        "mean_route_customers":
            float(
                np.mean(
                    route_lengths
                )
            ),

        "mean_route_cost":
            float(
                np.mean(
                    route_costs
                )
            )
    }

    return (
        samples,
        metadata
    )


# =========================================================
# 6. Generate Dataset for One Problem Size
# =========================================================

def generate_route_dataset(
    num_customers,
    num_instances=NUM_INSTANCES,
    routes_per_instance=ROUTES_PER_INSTANCE,
    base_seed=GLOBAL_SEED,
    verbose=True
):
    """
    Generate a complete route-level dataset for one
    CVRP problem size.

    Returns
    -------
    dataset : dict

        {
            "metadata": ...,
            "instance_metadata": ...,
            "samples": ...
        }
    """

    if num_customers <= 0:

        raise ValueError(
            "num_customers must be positive."
        )

    if num_instances <= 0:

        raise ValueError(
            "num_instances must be positive."
        )

    all_samples = []

    all_instance_metadata = []

    # -----------------------------------------------------
    # Generate instances
    # -----------------------------------------------------

    for instance_id in range(
        num_instances
    ):

        (
            instance_samples,
            instance_metadata
        ) = generate_instance_route_samples(

            num_customers=
                num_customers,

            instance_id=
                instance_id,

            target_routes=
                routes_per_instance,

            base_seed=
                base_seed
        )

        all_samples.extend(
            instance_samples
        )

        all_instance_metadata.append(
            instance_metadata
        )

        if verbose:

            print(
                f"CVRP{num_customers} | "
                f"Instance "
                f"{instance_id + 1:03d}/"
                f"{num_instances:03d} | "
                f"Routes: "
                f"{len(instance_samples):4d} | "
                f"Walk steps: "
                f"{instance_metadata['walk_steps']:5d}"
            )

    # -----------------------------------------------------
    # Global metadata
    # -----------------------------------------------------

    generated_per_instance = [

        item[
            "generated_routes"
        ]
        for item
        in all_instance_metadata
    ]

    dataset_metadata = {

        "problem_size":
            int(num_customers),

        "num_instances":
            int(num_instances),

        "routes_per_instance_target":
            int(routes_per_instance),

        "num_samples":
            int(
                len(all_samples)
            ),

        "vehicle_capacity":
            int(VEHICLE_CAPACITY),

        "demand_low":
            int(DEMAND_LOW),

        "demand_high":
            int(DEMAND_HIGH),

        "base_seed":
            int(base_seed),

        "node_feature_dim":
            4,

        "node_features": [
            "x",
            "y",
            "demand_normalized",
            "route_position_normalized"
        ],

        "mean_routes_per_instance":
            float(
                np.mean(
                    generated_per_instance
                )
            ),

        "min_routes_per_instance":
            int(
                np.min(
                    generated_per_instance
                )
            ),

        "max_routes_per_instance":
            int(
                np.max(
                    generated_per_instance
                )
            )
    }

    dataset = {

        "metadata":
            dataset_metadata,

        "instance_metadata":
            all_instance_metadata,

        "samples":
            all_samples
    }

    return dataset


# =========================================================
# 7. Save Dataset
# =========================================================

def save_route_dataset(
    dataset,
    file_path
):
    """
    Save route dataset using pickle.
    """

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        file_path,
        "wb"
    ) as f:

        pickle.dump(
            dataset,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )


# =========================================================
# 8. Load Dataset
# =========================================================

def load_route_dataset(
    file_path
):
    """
    Load one saved route dataset.
    """

    with open(
        file_path,
        "rb"
    ) as f:

        dataset = (
            pickle.load(
                f
            )
        )

    return dataset


# =========================================================
# 9. Dataset Validation
# =========================================================

def validate_route_dataset(
    dataset
):
    """
    Perform structural validation of a generated dataset.

    Returns
    -------
    bool
    """

    if not isinstance(
        dataset,
        dict
    ):

        return False

    required_top_level = {
        "metadata",
        "instance_metadata",
        "samples"
    }

    if not required_top_level.issubset(
        dataset.keys()
    ):

        return False

    samples = (
        dataset[
            "samples"
        ]
    )

    if len(samples) == 0:

        return False

    required_sample_keys = {

        "instance_id",
        "problem_size",
        "route",
        "node_features",
        "cost",
        "num_route_customers"
    }

    for sample in samples:

        if not required_sample_keys.issubset(
            sample.keys()
        ):

            return False

        node_features = (
            sample[
                "node_features"
            ]
        )

        if (
            not isinstance(
                node_features,
                np.ndarray
            )
        ):

            return False

        if (
            node_features.ndim
            !=
            2
        ):

            return False

        if (
            node_features.shape[1]
            !=
            4
        ):

            return False

        if (
            sample[
                "cost"
            ]
            <
            0.0
        ):

            return False

    return True


# =========================================================
# 10. Print Dataset Summary
# =========================================================

def print_dataset_summary(
    dataset
):
    """
    Print useful statistics for one generated dataset.
    """

    metadata = (
        dataset[
            "metadata"
        ]
    )

    samples = (
        dataset[
            "samples"
        ]
    )

    route_customer_counts = np.asarray(
        [
            sample[
                "num_route_customers"
            ]
            for sample in samples
        ],
        dtype=np.float64
    )

    costs = np.asarray(
        [
            sample[
                "cost"
            ]
            for sample in samples
        ],
        dtype=np.float64
    )

    instance_counter = Counter(
        sample[
            "instance_id"
        ]
        for sample
        in samples
    )

    # -----------------------------------------------------
    # Duplicate check inside each instance
    # -----------------------------------------------------

    duplicate_count = 0

    signatures_by_instance = {}

    for sample in samples:

        instance_id = (
            sample[
                "instance_id"
            ]
        )

        signature = (
            route_signature(
                sample[
                    "route"
                ]
            )
        )

        if (
            instance_id
            not in
            signatures_by_instance
        ):

            signatures_by_instance[
                instance_id
            ] = set()

        if (
            signature
            in
            signatures_by_instance[
                instance_id
            ]
        ):

            duplicate_count += 1

        else:

            signatures_by_instance[
                instance_id
            ].add(
                signature
            )

    print(
        "=" * 70
    )

    print(
        f"CVRP{metadata['problem_size']} "
        f"Route Dataset"
    )

    print(
        "=" * 70
    )

    print(
        "Number of instances:",
        metadata[
            "num_instances"
        ]
    )

    print(
        "Number of route samples:",
        len(samples)
    )

    print(
        "Target routes per instance:",
        metadata[
            "routes_per_instance_target"
        ]
    )

    print(
        "Mean routes per instance:",
        round(
            metadata[
                "mean_routes_per_instance"
            ],
            4
        )
    )

    print(
        "Min routes per instance:",
        metadata[
            "min_routes_per_instance"
        ]
    )

    print(
        "Max routes per instance:",
        metadata[
            "max_routes_per_instance"
        ]
    )

    print(
        "Duplicate routes within instance:",
        duplicate_count
    )

    print()

    print(
        "Route customer count:"
    )

    print(
        "  Mean:",
        round(
            float(
                np.mean(
                    route_customer_counts
                )
            ),
            4
        )
    )

    print(
        "  Min:",
        int(
            np.min(
                route_customer_counts
            )
        )
    )

    print(
        "  Max:",
        int(
            np.max(
                route_customer_counts
            )
        )
    )

    print()

    print(
        "Route cost:"
    )

    print(
        "  Mean:",
        round(
            float(
                np.mean(
                    costs
                )
            ),
            4
        )
    )

    print(
        "  Std:",
        round(
            float(
                np.std(
                    costs
                )
            ),
            4
        )
    )

    print(
        "  Min:",
        round(
            float(
                np.min(
                    costs
                )
            ),
            4
        )
    )

    print(
        "  Max:",
        round(
            float(
                np.max(
                    costs
                )
            ),
            4
        )
    )

    print()

    print(
        "Instance sample count range:",
        min(
            instance_counter.values()
        ),
        "to",
        max(
            instance_counter.values()
        )
    )

    print(
        "Dataset valid:",
        validate_route_dataset(
            dataset
        )
    )

    print(
        "=" * 70
    )


# =========================================================
# 11. Small Test
# =========================================================

def test_route_dataset():
    """
    Quick test before generating the full datasets.

    Only 3 instances per problem size and 100 routes
    per instance are generated.
    """

    print(
        "=" * 70
    )

    print(
        "Unified Route Dataset Generator Test"
    )

    print(
        "=" * 70
    )

    print()

    for size in PROBLEM_SIZES:

        dataset = (
            generate_route_dataset(

                num_customers=
                    size,

                num_instances=
                    3,

                routes_per_instance=
                    100,

                base_seed=
                    GLOBAL_SEED,

                verbose=
                    False
            )
        )

        print_dataset_summary(
            dataset
        )

        print()


# =========================================================
# 12. Full Dataset Generation
# =========================================================

def generate_all_datasets():
    """
    Generate and save:

        CVRP20
        CVRP50
        CVRP100

    using the settings defined in config.py.
    """

    print(
        "=" * 70
    )

    print(
        "Generating Unified Route Datasets"
    )

    print(
        "=" * 70
    )

    print()

    for size in PROBLEM_SIZES:

        print(
            "#" * 70
        )

        print(
            f"Generating CVRP{size}"
        )

        print(
            "#" * 70
        )

        dataset = (
            generate_route_dataset(

                num_customers=
                    size,

                num_instances=
                    NUM_INSTANCES,

                routes_per_instance=
                    ROUTES_PER_INSTANCE,

                base_seed=
                    GLOBAL_SEED,

                verbose=
                    True
            )
        )

        print()

        print_dataset_summary(
            dataset
        )

        output_path = (
            dataset_path(
                size
            )
        )

        save_route_dataset(
            dataset,
            output_path
        )

        print()

        print(
            "Saved to:"
        )

        print(
            output_path
        )

        print()


# =========================================================
# 13. Main
# =========================================================

if __name__ == "__main__":

    # test_route_dataset()

    generate_all_datasets()