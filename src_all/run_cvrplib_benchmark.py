# -*- coding: utf-8 -*-

"""
run_cvrplib_benchmark.py

External CVRPLib validation for:

    1. Full-Evaluation SA
    2. Random Top-10 SA
    3. HGNN Top-10 SA

Protocol
--------
6 CVRPLib instances
3 methods
5 runs per instance

Total:
    6 * 3 * 5 = 90 runs

Important
---------
1. All three methods use the SAME initial solution for a given
   instance/run seed.

2. All three methods use:
       100 candidates / iteration
       500 iterations

3. Full-Evaluation SA:
       exact evaluates all candidates.

4. Random Top-10:
       randomly retains 10 candidates,
       exact evaluates only those 10.

5. HGNN Top-10:
       HGNN ranks all candidates,
       exact evaluates only predicted Top-10.

6. HGNN NEVER replaces the exact objective.

7. Exact CVRPLib objective uses integer EUC_2D distances.

8. Exactly k non-empty routes are preserved throughout search.

9. HGNN coordinates are normalized to approximately [0,1],
   matching the synthetic training coordinate scale.

10. CVRPLib is external / zero-shot validation:
    no retraining is performed on CVRPLib instances.
"""

# ============================================================
# 0. Imports
# ============================================================

import copy
import csv
import math
import random
import re
import time

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


# ============================================================
# Local imports
# ============================================================

from config import (
    GLOBAL_SEED,
    MODEL_DIR,
    BATCH_SIZE,
    SA_INITIAL_TEMPERATURE,
    SA_COOLING_RATE,
)

from cvrplib_loader import (
    load_cvrplib_instance,
)

import hgnn as hgnn_module


# ============================================================
# 1. Paths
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

RESULT_DIR = (
    ROOT
    /
    "results_all"
)

RAW_OUTPUT_PATH = (
    RESULT_DIR
    /
    "cvrplib_benchmark_raw.csv"
)

SUMMARY_OUTPUT_PATH = (
    RESULT_DIR
    /
    "cvrplib_benchmark_summary.csv"
)


# ============================================================
# 2. Benchmark configuration
# ============================================================

INSTANCE_NAMES = [
    "A-n32-k5",
    "B-n50-k7",
    "E-n76-k14",
    "P-n101-k4",
    "F-n135-k7",
    "M-n200-k17",
]


CVRPLIB_BKS = {
    "A-n32-k5": 784,
    "B-n50-k7": 741,
    "E-n76-k14": 1021,
    "P-n101-k4": 681,
    "F-n135-k7": 1162,
    "M-n200-k17": 1275,
}


NUM_CANDIDATES = 100

TOP_K = 10

SEARCH_ITERATIONS = 500

RUNS_PER_INSTANCE = 5

INITIAL_TEMPERATURE = (
    SA_INITIAL_TEMPERATURE
)

COOLING_RATE = (
    SA_COOLING_RATE
)


# ============================================================
# 3. Reproducibility
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# ============================================================
# 4. CVRPLib adapter
# ============================================================

@dataclass
class CVRPLibInstance:

    name: str

    dimension: int

    num_customers: int

    capacity: float

    depot: int

    coordinates: np.ndarray

    raw_coordinates: np.ndarray

    demands: np.ndarray

    num_vehicles: int


def parse_vehicle_count(name):

    match = re.search(
        r"-k(\d+)$",
        name,
        flags=re.IGNORECASE,
    )

    if match is None:

        raise ValueError(
            f"Cannot parse vehicle count from {name}"
        )

    return int(
        match.group(1)
    )


def normalize_coordinates_isotropic(
    coordinates
):

    coordinates = np.asarray(
        coordinates,
        dtype=np.float64,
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

    if scale <= 1e-12:

        scale = 1.0

    return (
        shifted
        /
        scale
    )


def build_adapter(
    raw_instance
):

    name = raw_instance[
        "name"
    ]

    raw_coordinates = np.asarray(
        raw_instance[
            "coordinates"
        ],
        dtype=np.float64,
    )

    coordinates = (
        normalize_coordinates_isotropic(
            raw_coordinates
        )
    )

    demands = np.asarray(
        raw_instance[
            "demands"
        ],
        dtype=np.float64,
    )

    dimension = int(
        raw_instance[
            "dimension"
        ]
    )

    return CVRPLibInstance(

        name=name,

        dimension=dimension,

        num_customers=
            dimension - 1,

        capacity=float(
            raw_instance[
                "capacity"
            ]
        ),

        depot=int(
            raw_instance[
                "depot"
            ]
        ),

        coordinates=
            coordinates,

        raw_coordinates=
            raw_coordinates,

        demands=
            demands,

        num_vehicles=
            parse_vehicle_count(
                name
            ),
    )


# ============================================================
# 5. Integer EUC_2D distance matrix
# ============================================================

def build_integer_euc2d_distance_matrix(
    instance
):
    """
    CVRPLib EUC_2D:

        floor(distance + 0.5)
    """

    coordinates = (
        instance.raw_coordinates
    )

    diff = (
        coordinates[:, None, :]
        -
        coordinates[None, :, :]
    )

    distances = np.sqrt(
        np.sum(
            diff ** 2,
            axis=2,
        )
    )

    distances = np.floor(
        distances
        +
        0.5
    )

    return distances.astype(
        np.float64
    )


# ============================================================
# 6. Solution representation
# ============================================================

"""
Internal solution format:

    [
        [0, c1, c2, ..., 0],
        [0, c3, c4, ..., 0],
        ...
    ]

Every route:
    - starts at depot 0
    - ends at depot 0
    - contains at least one customer

Exactly k routes are always preserved.
"""


def customer_routes_to_closed_routes(
    customer_routes
):

    return [
        [0]
        +
        list(route)
        +
        [0]

        for route
        in customer_routes
    ]


def deep_copy_solution(
    solution
):

    return [
        list(route)
        for route
        in solution
    ]


def solution_signature(
    solution
):

    return tuple(
        tuple(route)
        for route
        in solution
    )


# ============================================================
# 7. Exact objective
# ============================================================

def route_cost(
    route,
    distance_matrix
):

    total = 0.0

    for i in range(
        len(route) - 1
    ):

        total += float(
            distance_matrix[
                route[i],
                route[i + 1],
            ]
        )

    return float(
        total
    )


def solution_cost(
    solution,
    distance_matrix
):

    return float(
        sum(
            route_cost(
                route,
                distance_matrix,
            )

            for route
            in solution
        )
    )


# ============================================================
# 8. Feasibility
# ============================================================

def route_load(
    route,
    instance
):

    return float(
        sum(
            instance.demands[
                node
            ]

            for node
            in route

            if node != 0
        )
    )


def is_solution_feasible(
    solution,
    instance
):

    # --------------------------------------------------------
    # Exactly k routes
    # --------------------------------------------------------

    if (
        len(solution)
        !=
        instance.num_vehicles
    ):

        return False

    customers = []

    for route in solution:

        # ----------------------------------------------------
        # Minimum:
        # [0, customer, 0]
        # ----------------------------------------------------

        if len(route) < 3:

            return False

        # ----------------------------------------------------
        # Depot endpoints
        # ----------------------------------------------------

        if (
            route[0] != 0
            or
            route[-1] != 0
        ):

            return False

        # ----------------------------------------------------
        # No depot inside route
        # ----------------------------------------------------

        internal = (
            route[1:-1]
        )

        if len(internal) == 0:

            return False

        if 0 in internal:

            return False

        # ----------------------------------------------------
        # Capacity
        # ----------------------------------------------------

        if (
            route_load(
                route,
                instance
            )
            >
            instance.capacity
            +
            1e-9
        ):

            return False

        customers.extend(
            internal
        )

    expected = list(
        range(
            1,
            instance.dimension,
        )
    )

    return (
        sorted(
            customers
        )
        ==
        expected
    )


# ============================================================
# 9. Initial solution
# ============================================================

def generate_initial_customer_routes(
    instance,
    seed
):
    """
    Same simple randomized BFD used in the sanity check.

    Returns customer-only routes.
    """

    rng = np.random.default_rng(
        seed
    )

    customers = list(
        range(
            1,
            instance.dimension,
        )
    )

    capacity = float(
        instance.capacity
    )

    k = int(
        instance.num_vehicles
    )

    demands = (
        instance.demands
    )

    max_attempts = 1000

    best_count = float(
        "inf"
    )

    for _ in range(
        max_attempts
    ):

        random_keys = {
            customer:
                float(
                    rng.random()
                )

            for customer
            in customers
        }

        order = sorted(
            customers,
            key=lambda customer: (
                -float(
                    demands[
                        customer
                    ]
                ),
                random_keys[
                    customer
                ],
            ),
        )

        routes = []

        loads = []

        for customer in order:

            demand = float(
                demands[
                    customer
                ]
            )

            feasible = []

            for route_index in range(
                len(routes)
            ):

                new_load = (
                    loads[
                        route_index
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

                    feasible.append(
                        (
                            residual,
                            route_index,
                        )
                    )

            if feasible:

                feasible.sort(
                    key=lambda x:
                        x[0]
                )

                top_n = min(
                    2,
                    len(feasible),
                )

                selected = int(
                    rng.integers(
                        0,
                        top_n,
                    )
                )

                route_index = (
                    feasible[
                        selected
                    ][1]
                )

                position = int(
                    rng.integers(
                        0,
                        len(
                            routes[
                                route_index
                            ]
                        )
                        +
                        1,
                    )
                )

                routes[
                    route_index
                ].insert(
                    position,
                    customer,
                )

                loads[
                    route_index
                ] += demand

            else:

                routes.append(
                    [
                        customer
                    ]
                )

                loads.append(
                    demand
                )

        best_count = min(
            best_count,
            len(routes),
        )

        if len(routes) > k:

            continue

        # ----------------------------------------------------
        # Split routes until exactly k
        # ----------------------------------------------------

        while len(routes) < k:

            splittable = [
                index

                for index, route
                in enumerate(routes)

                if len(route) >= 2
            ]

            if not splittable:

                break

            longest = max(
                len(
                    routes[index]
                )

                for index
                in splittable
            )

            candidates = [
                index

                for index
                in splittable

                if (
                    len(
                        routes[index]
                    )
                    ==
                    longest
                )
            ]

            source_index = int(
                rng.choice(
                    candidates
                )
            )

            source_route = (
                routes[
                    source_index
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
                source_index
            ] = route_a

            routes.append(
                route_b
            )

        if len(routes) != k:

            continue

        # ----------------------------------------------------
        # Randomize route labels
        # ----------------------------------------------------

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

        closed_solution = (
            customer_routes_to_closed_routes(
                routes
            )
        )

        if is_solution_feasible(
            closed_solution,
            instance,
        ):

            return routes

    raise RuntimeError(
        f"Failed to generate initial solution "
        f"for {instance.name}. "
        f"Best route count={best_count}."
    )


def generate_initial_solution(
    instance,
    seed
):

    customer_routes = (
        generate_initial_customer_routes(
            instance=
                instance,

            seed=
                seed,
        )
    )

    solution = (
        customer_routes_to_closed_routes(
            customer_routes
        )
    )

    if not is_solution_feasible(
        solution,
        instance,
    ):

        raise RuntimeError(
            "Initial solution failed "
            "strict feasibility."
        )

    return solution


# ============================================================
# 10. Fixed-k neighborhood operators
# ============================================================

def relocate(
    solution,
    instance
):
    """
    Move one customer from route A to route B.

    The source route must retain at least one customer,
    therefore exactly k non-empty routes are preserved.
    """

    candidate = (
        deep_copy_solution(
            solution
        )
    )

    source_candidates = [
        index

        for index, route
        in enumerate(candidate)

        if len(
            route[1:-1]
        ) >= 2
    ]

    if not source_candidates:

        return None

    source_index = random.choice(
        source_candidates
    )

    target_candidates = [
        index

        for index
        in range(
            len(candidate)
        )

        if index != source_index
    ]

    if not target_candidates:

        return None

    target_index = random.choice(
        target_candidates
    )

    source_route = (
        candidate[
            source_index
        ]
    )

    target_route = (
        candidate[
            target_index
        ]
    )

    source_position = random.randint(
        1,
        len(source_route) - 2,
    )

    customer = (
        source_route[
            source_position
        ]
    )

    demand = float(
        instance.demands[
            customer
        ]
    )

    target_load = (
        route_load(
            target_route,
            instance,
        )
    )

    if (
        target_load
        +
        demand
        >
        instance.capacity
        +
        1e-9
    ):

        return None

    del source_route[
        source_position
    ]

    insert_position = random.randint(
        1,
        len(target_route) - 1,
    )

    target_route.insert(
        insert_position,
        customer,
    )

    if not is_solution_feasible(
        candidate,
        instance,
    ):

        return None

    return candidate


def swap(
    solution,
    instance
):
    """
    Swap one customer between two different routes.
    """

    if len(solution) < 2:

        return None

    candidate = (
        deep_copy_solution(
            solution
        )
    )

    route_a_index, route_b_index = (
        random.sample(
            range(
                len(candidate)
            ),
            2,
        )
    )

    route_a = (
        candidate[
            route_a_index
        ]
    )

    route_b = (
        candidate[
            route_b_index
        ]
    )

    if (
        len(route_a) < 3
        or
        len(route_b) < 3
    ):

        return None

    position_a = random.randint(
        1,
        len(route_a) - 2,
    )

    position_b = random.randint(
        1,
        len(route_b) - 2,
    )

    customer_a = (
        route_a[
            position_a
        ]
    )

    customer_b = (
        route_b[
            position_b
        ]
    )

    load_a = route_load(
        route_a,
        instance,
    )

    load_b = route_load(
        route_b,
        instance,
    )

    new_load_a = (
        load_a
        -
        instance.demands[
            customer_a
        ]
        +
        instance.demands[
            customer_b
        ]
    )

    new_load_b = (
        load_b
        -
        instance.demands[
            customer_b
        ]
        +
        instance.demands[
            customer_a
        ]
    )

    if (
        new_load_a
        >
        instance.capacity
        +
        1e-9
    ):

        return None

    if (
        new_load_b
        >
        instance.capacity
        +
        1e-9
    ):

        return None

    route_a[
        position_a
    ] = customer_b

    route_b[
        position_b
    ] = customer_a

    if not is_solution_feasible(
        candidate,
        instance,
    ):

        return None

    return candidate


def two_opt(
    solution,
    instance
):
    """
    Intra-route 2-opt.

    Reverse a customer subsequence inside one route.
    """

    candidate = (
        deep_copy_solution(
            solution
        )
    )

    route_candidates = [
        index

        for index, route
        in enumerate(candidate)

        if len(
            route[1:-1]
        ) >= 2
    ]

    if not route_candidates:

        return None

    route_index = random.choice(
        route_candidates
    )

    route = (
        candidate[
            route_index
        ]
    )

    customer_positions = list(
        range(
            1,
            len(route) - 1,
        )
    )

    if len(customer_positions) < 2:

        return None

    i, j = sorted(
        random.sample(
            customer_positions,
            2,
        )
    )

    route[
        i:j + 1
    ] = reversed(
        route[
            i:j + 1
        ]
    )

    if not is_solution_feasible(
        candidate,
        instance,
    ):

        return None

    return candidate


# ============================================================
# 11. Candidate generation
# ============================================================

def generate_one_neighbor(
    solution,
    instance
):

    operator = random.choice(
        [
            "relocate",
            "swap",
            "two_opt",
        ]
    )

    if operator == "relocate":

        candidate = relocate(
            solution,
            instance,
        )

    elif operator == "swap":

        candidate = swap(
            solution,
            instance,
        )

    else:

        candidate = two_opt(
            solution,
            instance,
        )

    return (
        candidate,
        operator,
    )


def generate_candidate_set(
    current_solution,
    instance,
    num_candidates=NUM_CANDIDATES,
    max_attempts=20000,
):

    candidates = []

    operators = []

    seen = {
        solution_signature(
            current_solution
        )
    }

    attempts = 0

    while (
        len(candidates)
        <
        num_candidates
    ):

        attempts += 1

        if attempts > max_attempts:

            break

        candidate, operator = (
            generate_one_neighbor(
                current_solution,
                instance,
            )
        )

        if candidate is None:

            continue

        if not is_solution_feasible(
            candidate,
            instance,
        ):

            continue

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


# ============================================================
# 12. Exact evaluation
# ============================================================

def calculate_exact_costs(
    candidates,
    distance_matrix,
):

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


# ============================================================
# 13. SA acceptance
# ============================================================

def sa_accept(
    current_cost,
    candidate_cost,
    temperature,
):

    delta = (
        candidate_cost
        -
        current_cost
    )

    if delta <= 0.0:

        return True

    temperature = max(
        float(
            temperature
        ),
        1e-12,
    )

    probability = math.exp(
        -delta
        /
        temperature
    )

    return (
        random.random()
        <
        probability
    )


# ============================================================
# 14. HGNN device
# ============================================================

def get_device():

    if torch.cuda.is_available():

        return torch.device(
            "cuda"
        )

    return torch.device(
        "cpu"
    )


# ============================================================
# 15. Model selection
# ============================================================

def choose_hgnn_checkpoint_size(
    instance
):
    """
    Zero-shot checkpoint mapping.

    <= 50 customers:
        CVRP50 model

    > 50 customers:
        CVRP100 model

    This avoids using CVRP20 for external benchmark and
    provides the closest trained scale.
    """

    n = (
        instance.num_customers
    )

    if n <= 50:

        return 50

    return 100


def get_checkpoint_path(
    model_size
):

    return (
        Path(
            MODEL_DIR
        )
        /
        f"best_hgnn_cvrp{model_size}.pt"
    )


def load_hgnn_model(
    model_size,
    device,
):

    checkpoint_path = (
        get_checkpoint_path(
            model_size
        )
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    print(
        f"Loading HGNN: "
        f"{checkpoint_path}"
    )

    try:

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )

    except TypeError:

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

    if isinstance(
        checkpoint,
        dict,
    ):

        model_config = (
            checkpoint.get(
                "model_config",
                {},
            )
        )

    else:

        model_config = {}

    input_dim = int(
        model_config.get(
            "input_dim",
            4,
        )
    )

    hidden_dim = int(
        model_config.get(
            "hidden_dim",
            128,
        )
    )

    num_layers = int(
        model_config.get(
            "num_layers",
            3,
        )
    )

    mlp_hidden_dim = int(
        model_config.get(
            "mlp_hidden_dim",
            256,
        )
    )

    dropout = float(
        model_config.get(
            "dropout",
            0.1,
        )
    )

    model_class = (
        hgnn_module
        .HybridGraphHypergraphPredictor
    )

    model = model_class(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        mlp_hidden_dim=mlp_hidden_dim,
        dropout=dropout,
    )

    if (
        isinstance(
            checkpoint,
            dict,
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

    return model


# ============================================================
# 16. HGNN route features
# ============================================================

def route_to_node_features(
    route,
    instance,
):
    """
    Exact route:
        [0, c1, ..., cm, 0]

    HGNN input:
        [0, c1, ..., cm]

    Features:
        x
        y
        demand / capacity
        normalized route position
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

        model_nodes = list(
            route
        )

    num_nodes = len(
        model_nodes
    )

    features = np.zeros(
        (
            num_nodes,
            4,
        ),
        dtype=np.float32,
    )

    num_route_customers = max(
        num_nodes - 1,
        0,
    )

    for local_index, node_id in enumerate(
        model_nodes
    ):

        node_id = int(
            node_id
        )

        features[
            local_index,
            0
        ] = float(
            instance.coordinates[
                node_id,
                0
            ]
        )

        features[
            local_index,
            1
        ] = float(
            instance.coordinates[
                node_id,
                1
            ]
        )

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

        if local_index == 0:

            position = 0.0

        else:

            position = (
                local_index
                /
                max(
                    num_route_customers,
                    1,
                )
            )

        features[
            local_index,
            3
        ] = float(
            position
        )

    return features


def flatten_candidate_routes(
    candidates,
    instance,
):

    route_features = []

    route_to_candidate = []

    for candidate_index, solution in enumerate(
        candidates
    ):

        for route in solution:

            if len(route) < 3:

                raise RuntimeError(
                    "Invalid empty route encountered."
                )

            features = (
                route_to_node_features(
                    route,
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


def build_route_batch(
    route_features,
    device,
):

    batch_size = len(
        route_features
    )

    max_nodes = max(
        feature.shape[0]

        for feature
        in route_features
    )

    feature_dim = (
        route_features[
            0
        ].shape[1]
    )

    node_features = np.zeros(
        (
            batch_size,
            max_nodes,
            feature_dim,
        ),
        dtype=np.float32,
    )

    mask = np.zeros(
        (
            batch_size,
            max_nodes,
        ),
        dtype=np.bool_,
    )

    for index, feature in enumerate(
        route_features
    ):

        length = (
            feature.shape[0]
        )

        node_features[
            index,
            :length,
            :
        ] = feature

        mask[
            index,
            :length
        ] = True

    node_features = (
        torch.from_numpy(
            node_features
        )
        .to(
            device
        )
    )

    mask = (
        torch.from_numpy(
            mask
        )
        .to(
            device
        )
    )

    return (
        node_features,
        mask,
    )


@torch.no_grad()
def predict_candidate_costs(
    model,
    candidates,
    instance,
    device,
    route_batch_size=BATCH_SIZE,
):

    num_candidates = len(
        candidates
    )

    (
        route_features,
        route_to_candidate,
    ) = flatten_candidate_routes(
        candidates,
        instance,
    )

    predictions = np.zeros(
        num_candidates,
        dtype=np.float64,
    )

    total_routes = len(
        route_features
    )

    for start in range(
        0,
        total_routes,
        route_batch_size,
    ):

        end = min(
            start
            +
            route_batch_size,
            total_routes,
        )

        batch = (
            route_features[
                start:end
            ]
        )

        node_features, mask = (
            build_route_batch(
                batch,
                device,
            )
        )

        batch_predictions = (
            model(
                node_features,
                mask,
            )
            .reshape(-1)
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        for local_index, value in enumerate(
            batch_predictions
        ):

            route_index = (
                start
                +
                local_index
            )

            candidate_index = int(
                route_to_candidate[
                    route_index
                ]
            )

            predictions[
                candidate_index
            ] += float(
                value
            )

    if not np.all(
        np.isfinite(
            predictions
        )
    ):

        raise RuntimeError(
            "Non-finite HGNN predictions."
        )

    return predictions


# ============================================================
# 17. Common result helper
# ============================================================

def build_result(
    initial_cost,
    best_cost,
    runtime_seconds,
    exact_evaluations,
    best_solution,
    candidate_generation_time=0.0,
    screening_time=0.0,
    surrogate_time=0.0,
    exact_time=0.0,
):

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

    return {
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

        "candidate_generation_time":
            float(
                candidate_generation_time
            ),

        "screening_time":
            float(
                screening_time
            ),

        "surrogate_time":
            float(
                surrogate_time
            ),

        "exact_time":
            float(
                exact_time
            ),

        "best_solution":
            best_solution,
    }


# ============================================================
# 18. Full-Evaluation SA
# ============================================================

def run_full_sa(
    instance,
    distance_matrix,
    initial_solution,
):

    current_solution = (
        deep_copy_solution(
            initial_solution
        )
    )

    current_cost = (
        solution_cost(
            current_solution,
            distance_matrix,
        )
    )

    initial_cost = float(
        current_cost
    )

    best_cost = float(
        current_cost
    )

    best_solution = (
        deep_copy_solution(
            current_solution
        )
    )

    temperature = float(
        INITIAL_TEMPERATURE
    )

    exact_evaluations = 0

    generation_time = 0.0

    exact_time = 0.0

    start_time = (
        time.perf_counter()
    )

    for iteration in range(
        1,
        SEARCH_ITERATIONS + 1,
    ):

        generation_start = (
            time.perf_counter()
        )

        candidates, _, _ = (
            generate_candidate_set(
                current_solution,
                instance,
                NUM_CANDIDATES,
            )
        )

        generation_time += (
            time.perf_counter()
            -
            generation_start
        )

        if len(candidates) == 0:

            temperature *= (
                COOLING_RATE
            )

            continue

        exact_start = (
            time.perf_counter()
        )

        exact_costs = (
            calculate_exact_costs(
                candidates,
                distance_matrix,
            )
        )

        exact_time += (
            time.perf_counter()
            -
            exact_start
        )

        exact_evaluations += (
            len(candidates)
        )

        order = np.argsort(
            exact_costs
        )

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
                current_cost,
                candidate_cost,
                temperature,
            ):

                current_solution = (
                    deep_copy_solution(
                        candidates[
                            candidate_index
                        ]
                    )
                )

                current_cost = (
                    candidate_cost
                )

                break

        if current_cost < best_cost:

            best_cost = float(
                current_cost
            )

            best_solution = (
                deep_copy_solution(
                    current_solution
                )
            )

        temperature *= (
            COOLING_RATE
        )

        if (
            iteration == 1
            or
            iteration % 100 == 0
            or
            iteration
            ==
            SEARCH_ITERATIONS
        ):

            print(
                f"    Full "
                f"{iteration:3d}/"
                f"{SEARCH_ITERATIONS} "
                f"| best={best_cost:.0f} "
                f"| exact={exact_evaluations}"
            )

    runtime = (
        time.perf_counter()
        -
        start_time
    )

    return build_result(
        initial_cost=
            initial_cost,

        best_cost=
            best_cost,

        runtime_seconds=
            runtime,

        exact_evaluations=
            exact_evaluations,

        best_solution=
            best_solution,

        candidate_generation_time=
            generation_time,

        exact_time=
            exact_time,
    )


# ============================================================
# 19. Random Top-10 SA
# ============================================================

def run_random_topk_sa(
    instance,
    distance_matrix,
    initial_solution,
):

    current_solution = (
        deep_copy_solution(
            initial_solution
        )
    )

    current_cost = (
        solution_cost(
            current_solution,
            distance_matrix,
        )
    )

    initial_cost = float(
        current_cost
    )

    best_cost = float(
        current_cost
    )

    best_solution = (
        deep_copy_solution(
            current_solution
        )
    )

    temperature = float(
        INITIAL_TEMPERATURE
    )

    exact_evaluations = 0

    generation_time = 0.0

    screening_time = 0.0

    exact_time = 0.0

    start_time = (
        time.perf_counter()
    )

    for iteration in range(
        1,
        SEARCH_ITERATIONS + 1,
    ):

        generation_start = (
            time.perf_counter()
        )

        candidates, _, _ = (
            generate_candidate_set(
                current_solution,
                instance,
                NUM_CANDIDATES,
            )
        )

        generation_time += (
            time.perf_counter()
            -
            generation_start
        )

        if len(candidates) == 0:

            temperature *= (
                COOLING_RATE
            )

            continue

        screening_start = (
            time.perf_counter()
        )

        actual_k = min(
            TOP_K,
            len(candidates),
        )

        retained_indices = (
            random.sample(
                range(
                    len(candidates)
                ),
                actual_k,
            )
        )

        retained = [
            candidates[
                index
            ]

            for index
            in retained_indices
        ]

        screening_time += (
            time.perf_counter()
            -
            screening_start
        )

        exact_start = (
            time.perf_counter()
        )

        exact_costs = (
            calculate_exact_costs(
                retained,
                distance_matrix,
            )
        )

        exact_time += (
            time.perf_counter()
            -
            exact_start
        )

        exact_evaluations += (
            len(retained)
        )

        order = np.argsort(
            exact_costs
        )

        for local_index in order:

            local_index = int(
                local_index
            )

            candidate_cost = float(
                exact_costs[
                    local_index
                ]
            )

            if sa_accept(
                current_cost,
                candidate_cost,
                temperature,
            ):

                current_solution = (
                    deep_copy_solution(
                        retained[
                            local_index
                        ]
                    )
                )

                current_cost = (
                    candidate_cost
                )

                break

        if current_cost < best_cost:

            best_cost = float(
                current_cost
            )

            best_solution = (
                deep_copy_solution(
                    current_solution
                )
            )

        temperature *= (
            COOLING_RATE
        )

        if (
            iteration == 1
            or
            iteration % 100 == 0
            or
            iteration
            ==
            SEARCH_ITERATIONS
        ):

            print(
                f"    Random "
                f"{iteration:3d}/"
                f"{SEARCH_ITERATIONS} "
                f"| best={best_cost:.0f} "
                f"| exact={exact_evaluations}"
            )

    runtime = (
        time.perf_counter()
        -
        start_time
    )

    return build_result(
        initial_cost=
            initial_cost,

        best_cost=
            best_cost,

        runtime_seconds=
            runtime,

        exact_evaluations=
            exact_evaluations,

        best_solution=
            best_solution,

        candidate_generation_time=
            generation_time,

        screening_time=
            screening_time,

        exact_time=
            exact_time,
    )


# ============================================================
# 20. HGNN Top-10 SA
# ============================================================

def run_hgnn_topk_sa(
    instance,
    distance_matrix,
    initial_solution,
    model,
    device,
):

    current_solution = (
        deep_copy_solution(
            initial_solution
        )
    )

    current_cost = (
        solution_cost(
            current_solution,
            distance_matrix,
        )
    )

    initial_cost = float(
        current_cost
    )

    best_cost = float(
        current_cost
    )

    best_solution = (
        deep_copy_solution(
            current_solution
        )
    )

    temperature = float(
        INITIAL_TEMPERATURE
    )

    exact_evaluations = 0

    generation_time = 0.0

    surrogate_time = 0.0

    exact_time = 0.0

    start_time = (
        time.perf_counter()
    )

    for iteration in range(
        1,
        SEARCH_ITERATIONS + 1,
    ):

        generation_start = (
            time.perf_counter()
        )

        candidates, _, _ = (
            generate_candidate_set(
                current_solution,
                instance,
                NUM_CANDIDATES,
            )
        )

        generation_time += (
            time.perf_counter()
            -
            generation_start
        )

        if len(candidates) == 0:

            temperature *= (
                COOLING_RATE
            )

            continue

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

        surrogate_time += (
            time.perf_counter()
            -
            surrogate_start
        )

        actual_k = min(
            TOP_K,
            len(candidates),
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

        retained = [
            candidates[
                int(index)
            ]

            for index
            in retained_indices
        ]

        exact_start = (
            time.perf_counter()
        )

        exact_costs = (
            calculate_exact_costs(
                retained,
                distance_matrix,
            )
        )

        exact_time += (
            time.perf_counter()
            -
            exact_start
        )

        exact_evaluations += (
            len(retained)
        )

        order = np.argsort(
            exact_costs
        )

        for local_index in order:

            local_index = int(
                local_index
            )

            candidate_cost = float(
                exact_costs[
                    local_index
                ]
            )

            if sa_accept(
                current_cost,
                candidate_cost,
                temperature,
            ):

                current_solution = (
                    deep_copy_solution(
                        retained[
                            local_index
                        ]
                    )
                )

                current_cost = (
                    candidate_cost
                )

                break

        if current_cost < best_cost:

            best_cost = float(
                current_cost
            )

            best_solution = (
                deep_copy_solution(
                    current_solution
                )
            )

        temperature *= (
            COOLING_RATE
        )

        if (
            iteration == 1
            or
            iteration % 100 == 0
            or
            iteration
            ==
            SEARCH_ITERATIONS
        ):

            print(
                f"    HGNN "
                f"{iteration:3d}/"
                f"{SEARCH_ITERATIONS} "
                f"| best={best_cost:.0f} "
                f"| exact={exact_evaluations}"
            )

    if device.type == "cuda":

        torch.cuda.synchronize()

    runtime = (
        time.perf_counter()
        -
        start_time
    )

    return build_result(
        initial_cost=
            initial_cost,

        best_cost=
            best_cost,

        runtime_seconds=
            runtime,

        exact_evaluations=
            exact_evaluations,

        best_solution=
            best_solution,

        candidate_generation_time=
            generation_time,

        surrogate_time=
            surrogate_time,

        exact_time=
            exact_time,
    )


# ============================================================
# 21. Gap
# ============================================================

def calculate_gap(
    cost,
    bks,
):

    return (
        (
            float(cost)
            -
            float(bks)
        )
        /
        float(bks)
        *
        100.0
    )


# ============================================================
# 22. CSV
# ============================================================

def save_csv(
    rows,
    path,
):

    if len(rows) == 0:

        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# ============================================================
# 23. Main benchmark
# ============================================================

def main():

    print(
        "=" * 100
    )

    print(
        "CVRPLIB EXTERNAL BENCHMARK"
    )

    print(
        "=" * 100
    )

    print(
        f"Instances            : "
        f"{len(INSTANCE_NAMES)}"
    )

    print(
        f"Methods              : 3"
    )

    print(
        f"Runs / instance      : "
        f"{RUNS_PER_INSTANCE}"
    )

    print(
        f"Candidates/iteration : "
        f"{NUM_CANDIDATES}"
    )

    print(
        f"Top-K                : "
        f"{TOP_K}"
    )

    print(
        f"Iterations           : "
        f"{SEARCH_ITERATIONS}"
    )

    print(
        f"Full exact budget    : "
        f"{NUM_CANDIDATES * SEARCH_ITERATIONS}"
    )

    print(
        f"Top-K exact budget   : "
        f"{TOP_K * SEARCH_ITERATIONS}"
    )

    print(
        f"Reduction            : "
        f"{(1 - TOP_K / NUM_CANDIDATES) * 100:.1f}%"
    )

    device = get_device()

    print(
        f"Device               : "
        f"{device}"
    )

    if device.type == "cuda":

        print(
            f"GPU                  : "
            f"{torch.cuda.get_device_name(0)}"
        )

    print(
        "=" * 100
    )

    # --------------------------------------------------------
    # Load models only once
    # --------------------------------------------------------

    model_cache = {}

    rows = []

    # ========================================================
    # Instances
    # ========================================================

    for instance_index, instance_name in enumerate(
        INSTANCE_NAMES,
        start=1,
    ):

        print()

        print(
            "#" * 100
        )

        print(
            f"[{instance_index}/"
            f"{len(INSTANCE_NAMES)}] "
            f"{instance_name}"
        )

        print(
            "#" * 100
        )

        path = (
            DATA_DIR
            /
            f"{instance_name}.vrp"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Missing instance:\n"
                f"{path}"
            )

        raw_instance = (
            load_cvrplib_instance(
                path
            )
        )

        instance = (
            build_adapter(
                raw_instance
            )
        )

        distance_matrix = (
            build_integer_euc2d_distance_matrix(
                instance
            )
        )

        bks = (
            CVRPLIB_BKS[
                instance_name
            ]
        )

        model_size = (
            choose_hgnn_checkpoint_size(
                instance
            )
        )

        if model_size not in model_cache:

            model_cache[
                model_size
            ] = (
                load_hgnn_model(
                    model_size=
                        model_size,

                    device=
                        device,
                )
            )

        model = (
            model_cache[
                model_size
            ]
        )

        print(
            f"N          : "
            f"{instance.dimension}"
        )

        print(
            f"k          : "
            f"{instance.num_vehicles}"
        )

        print(
            f"Capacity   : "
            f"{instance.capacity}"
        )

        print(
            f"BKS        : "
            f"{bks}"
        )

        print(
            f"HGNN model : "
            f"CVRP{model_size}"
        )

        # ====================================================
        # Runs
        # ====================================================

        for run_id in range(
            RUNS_PER_INSTANCE
        ):

            run_seed = (
                GLOBAL_SEED
                +
                instance_index
                *
                10000
                +
                run_id
            )

            print()

            print(
                "-" * 100
            )

            print(
                f"{instance_name} "
                f"| run "
                f"{run_id + 1}/"
                f"{RUNS_PER_INSTANCE} "
                f"| seed="
                f"{run_seed}"
            )

            # ------------------------------------------------
            # Generate ONCE
            # ------------------------------------------------

            set_seed(
                run_seed
            )

            initial_solution = (
                generate_initial_solution(
                    instance=
                        instance,

                    seed=
                        run_seed,
                )
            )

            if not is_solution_feasible(
                initial_solution,
                instance,
            ):

                raise RuntimeError(
                    "Initial solution infeasible."
                )

            initial_cost = (
                solution_cost(
                    initial_solution,
                    distance_matrix,
                )
            )

            print(
                f"Initial cost: "
                f"{initial_cost:.0f}"
            )

            # =================================================
            # Full-Evaluation SA
            # =================================================

            set_seed(
                run_seed
            )

            full_result = (
                run_full_sa(
                    instance=
                        instance,

                    distance_matrix=
                        distance_matrix,

                    initial_solution=
                        deep_copy_solution(
                            initial_solution
                        ),
                )
            )

            # =================================================
            # Random Top-10
            # =================================================

            set_seed(
                run_seed
            )

            random_result = (
                run_random_topk_sa(
                    instance=
                        instance,

                    distance_matrix=
                        distance_matrix,

                    initial_solution=
                        deep_copy_solution(
                            initial_solution
                        ),
                )
            )

            # =================================================
            # HGNN Top-10
            # =================================================

            set_seed(
                run_seed
            )

            hgnn_result = (
                run_hgnn_topk_sa(
                    instance=
                        instance,

                    distance_matrix=
                        distance_matrix,

                    initial_solution=
                        deep_copy_solution(
                            initial_solution
                        ),

                    model=
                        model,

                    device=
                        device,
                )
            )

            # =================================================
            # Store
            # =================================================

            method_results = [
                (
                    "Full-Evaluation SA",
                    full_result,
                    model_size,
                ),
                (
                    "Random Top-10 SA",
                    random_result,
                    model_size,
                ),
                (
                    "HGNN Top-10 SA",
                    hgnn_result,
                    model_size,
                ),
            ]

            for (
                method_name,
                result,
                used_model_size,
            ) in method_results:

                best_cost = (
                    result[
                        "best_cost"
                    ]
                )

                gap = (
                    calculate_gap(
                        best_cost,
                        bks,
                    )
                )

                if not is_solution_feasible(
                    result[
                        "best_solution"
                    ],
                    instance,
                ):

                    raise RuntimeError(
                        f"Infeasible final solution: "
                        f"{instance_name}, "
                        f"{method_name}"
                    )

                row = {
                    "instance":
                        instance_name,

                    "n_nodes":
                        instance.dimension,

                    "n_customers":
                        instance.num_customers,

                    "num_vehicles":
                        instance.num_vehicles,

                    "capacity":
                        instance.capacity,

                    "bks":
                        bks,

                    "method":
                        method_name,

                    "run_id":
                        run_id,

                    "seed":
                        run_seed,

                    "hgnn_checkpoint":
                        (
                            used_model_size

                            if
                            method_name
                            ==
                            "HGNN Top-10 SA"

                            else ""
                        ),

                    "initial_cost":
                        result[
                            "initial_cost"
                        ],

                    "best_cost":
                        best_cost,

                    "gap_percent":
                        gap,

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

                    "candidate_generation_time":
                        result[
                            "candidate_generation_time"
                        ],

                    "screening_time":
                        result[
                            "screening_time"
                        ],

                    "surrogate_time":
                        result[
                            "surrogate_time"
                        ],

                    "exact_time":
                        result[
                            "exact_time"
                        ],
                }

                rows.append(
                    row
                )

                # Save continuously
                save_csv(
                    rows,
                    RAW_OUTPUT_PATH,
                )

            # =================================================
            # Run summary
            # =================================================

            print()

            print(
                f"  Full   : "
                f"{full_result['best_cost']:.0f} "
                f"| Gap="
                f"{calculate_gap(full_result['best_cost'], bks):.3f}% "
                f"| T="
                f"{full_result['runtime_seconds']:.3f}s "
                f"| Exact="
                f"{full_result['exact_evaluations']}"
            )

            print(
                f"  Random : "
                f"{random_result['best_cost']:.0f} "
                f"| Gap="
                f"{calculate_gap(random_result['best_cost'], bks):.3f}% "
                f"| T="
                f"{random_result['runtime_seconds']:.3f}s "
                f"| Exact="
                f"{random_result['exact_evaluations']}"
            )

            print(
                f"  HGNN   : "
                f"{hgnn_result['best_cost']:.0f} "
                f"| Gap="
                f"{calculate_gap(hgnn_result['best_cost'], bks):.3f}% "
                f"| T="
                f"{hgnn_result['runtime_seconds']:.3f}s "
                f"| Exact="
                f"{hgnn_result['exact_evaluations']}"
            )

    # ========================================================
    # Summary CSV
    # ========================================================

    summary_rows = []

    for instance_name in INSTANCE_NAMES:

        for method_name in [
            "Full-Evaluation SA",
            "Random Top-10 SA",
            "HGNN Top-10 SA",
        ]:

            selected = [
                row

                for row
                in rows

                if (
                    row[
                        "instance"
                    ]
                    ==
                    instance_name
                    and
                    row[
                        "method"
                    ]
                    ==
                    method_name
                )
            ]

            if not selected:

                continue

            best_costs = np.asarray(
                [
                    row[
                        "best_cost"
                    ]

                    for row
                    in selected
                ],
                dtype=np.float64,
            )

            gaps = np.asarray(
                [
                    row[
                        "gap_percent"
                    ]

                    for row
                    in selected
                ],
                dtype=np.float64,
            )

            runtimes = np.asarray(
                [
                    row[
                        "runtime_seconds"
                    ]

                    for row
                    in selected
                ],
                dtype=np.float64,
            )

            exact_counts = np.asarray(
                [
                    row[
                        "exact_evaluations"
                    ]

                    for row
                    in selected
                ],
                dtype=np.float64,
            )

            summary_rows.append(
                {
                    "instance":
                        instance_name,

                    "method":
                        method_name,

                    "runs":
                        len(
                            selected
                        ),

                    "bks":
                        selected[
                            0
                        ][
                            "bks"
                        ],

                    "best_cost_mean":
                        float(
                            best_costs.mean()
                        ),

                    "best_cost_std":
                        float(
                            best_costs.std()
                        ),

                    "best_cost_min":
                        float(
                            best_costs.min()
                        ),

                    "gap_mean_percent":
                        float(
                            gaps.mean()
                        ),

                    "gap_std_percent":
                        float(
                            gaps.std()
                        ),

                    "gap_min_percent":
                        float(
                            gaps.min()
                        ),

                    "runtime_mean_seconds":
                        float(
                            runtimes.mean()
                        ),

                    "runtime_std_seconds":
                        float(
                            runtimes.std()
                        ),

                    "exact_evaluations_mean":
                        float(
                            exact_counts.mean()
                        ),
                }
            )

    save_csv(
        summary_rows,
        SUMMARY_OUTPUT_PATH,
    )

    # ========================================================
    # Final print
    # ========================================================

    print()

    print(
        "=" * 100
    )

    print(
        "CVRPLIB BENCHMARK FINISHED"
    )

    print(
        "=" * 100
    )

    print(
        f"Raw results:"
    )

    print(
        RAW_OUTPUT_PATH
    )

    print()

    print(
        f"Summary:"
    )

    print(
        SUMMARY_OUTPUT_PATH
    )

    print()

    print(
        "Summary table:"
    )

    print(
        "-" * 100
    )

    for row in summary_rows:

        print(
            f"{row['instance']:12s} "
            f"| "
            f"{row['method']:20s} "
            f"| Cost="
            f"{row['best_cost_mean']:.2f}"
            f"±"
            f"{row['best_cost_std']:.2f} "
            f"| Gap="
            f"{row['gap_mean_percent']:.3f}"
            f"±"
            f"{row['gap_std_percent']:.3f}% "
            f"| Time="
            f"{row['runtime_mean_seconds']:.3f}s "
            f"| Exact="
            f"{row['exact_evaluations_mean']:.0f}"
        )


# ============================================================
# 24. Entry
# ============================================================

if __name__ == "__main__":

    main()