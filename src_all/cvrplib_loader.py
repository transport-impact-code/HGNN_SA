# -*- coding: utf-8 -*-

"""
cvrplib_loader.py

Read standard CVRPLib .vrp files and convert them into the instance
format used by the current CVRP project.

Supported:
    - EUC_2D
    - NODE_COORD_SECTION
    - DEMAND_SECTION
    - DEPOT_SECTION

Returned instance format:
{
    "name": str,
    "dimension": int,
    "capacity": float,
    "depot": int,
    "coordinates": np.ndarray,   # shape: (N, 2)
    "demands": np.ndarray,       # shape: (N,)
}
"""

from pathlib import Path
import math
import numpy as np


# ============================================================
# Public BKS used in the benchmark
# ============================================================

CVRPLIB_BKS = {
    "A-n32-k5": 784,
    "B-n50-k7": 741,
    "E-n76-k14": 1021,
    "P-n101-k4": 681,
    "X-n101-k25": 27591,
    "F-n135-k7": 1162,
    "M-n200-k17": 1275,
}


# ============================================================
# Utility
# ============================================================

def _parse_header_value(line):
    """
    Parse lines such as:
        DIMENSION : 32
        CAPACITY : 100
        NAME : A-n32-k5
    """
    if ":" in line:
        key, value = line.split(":", 1)
    else:
        parts = line.split(maxsplit=1)

        if len(parts) != 2:
            return None, None

        key, value = parts

    return key.strip().upper(), value.strip()


# ============================================================
# CVRPLib parser
# ============================================================

def load_cvrplib_instance(filepath):
    """
    Load one CVRPLib instance.

    Parameters
    ----------
    filepath : str or Path
        Path to .vrp file.

    Returns
    -------
    instance : dict
    """

    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"CVRPLib instance not found:\n{filepath}"
        )

    with open(
        filepath,
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as f:

        lines = [
            line.strip()
            for line in f
            if line.strip()
        ]

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    name = filepath.stem
    dimension = None
    capacity = None
    edge_weight_type = None

    for line in lines:

        upper = line.upper()

        if upper.startswith("NODE_COORD_SECTION"):
            break

        key, value = _parse_header_value(line)

        if key is None:
            continue

        if key == "NAME":
            name = value

        elif key == "DIMENSION":
            dimension = int(value)

        elif key == "CAPACITY":
            capacity = float(value)

        elif key == "EDGE_WEIGHT_TYPE":
            edge_weight_type = value.upper()

    if dimension is None:
        raise ValueError(
            f"DIMENSION not found in {filepath}"
        )

    if capacity is None:
        raise ValueError(
            f"CAPACITY not found in {filepath}"
        )

    if edge_weight_type not in {
        None,
        "EUC_2D",
    }:

        raise NotImplementedError(
            f"EDGE_WEIGHT_TYPE={edge_weight_type} "
            f"is currently not supported."
        )

    # --------------------------------------------------------
    # Find sections
    # --------------------------------------------------------

    coord_start = None
    demand_start = None
    depot_start = None

    for i, line in enumerate(lines):

        upper = line.upper()

        if upper == "NODE_COORD_SECTION":
            coord_start = i + 1

        elif upper == "DEMAND_SECTION":
            demand_start = i + 1

        elif upper == "DEPOT_SECTION":
            depot_start = i + 1

    if coord_start is None:
        raise ValueError(
            "NODE_COORD_SECTION not found."
        )

    if demand_start is None:
        raise ValueError(
            "DEMAND_SECTION not found."
        )

    if depot_start is None:
        raise ValueError(
            "DEPOT_SECTION not found."
        )

    # --------------------------------------------------------
    # Coordinates
    # --------------------------------------------------------

    coordinates_dict = {}

    for i in range(
        coord_start,
        demand_start - 1,
    ):

        parts = lines[i].split()

        if len(parts) < 3:
            continue

        node_id = int(parts[0])
        x = float(parts[1])
        y = float(parts[2])

        coordinates_dict[node_id] = (
            x,
            y,
        )

    # --------------------------------------------------------
    # Demands
    # --------------------------------------------------------

    demands_dict = {}

    for i in range(
        demand_start,
        depot_start - 1,
    ):

        parts = lines[i].split()

        if len(parts) < 2:
            continue

        node_id = int(parts[0])
        demand = float(parts[1])

        demands_dict[node_id] = demand

    # --------------------------------------------------------
    # Depot
    # --------------------------------------------------------

    depot_id = None

    for i in range(
        depot_start,
        len(lines),
    ):

        line = lines[i]

        if line.upper() == "EOF":
            break

        value = int(
            line.split()[0]
        )

        if value == -1:
            break

        depot_id = value
        break

    if depot_id is None:
        raise ValueError(
            "Depot node not found."
        )

    # --------------------------------------------------------
    # Convert node IDs to 0-based indexing
    # --------------------------------------------------------

    node_ids = sorted(
        coordinates_dict.keys()
    )

    if len(node_ids) != dimension:

        raise ValueError(
            f"Dimension mismatch: "
            f"header={dimension}, "
            f"coordinates={len(node_ids)}"
        )

    id_to_index = {
        node_id: idx
        for idx, node_id
        in enumerate(node_ids)
    }

    coordinates = np.zeros(
        (dimension, 2),
        dtype=np.float64,
    )

    demands = np.zeros(
        dimension,
        dtype=np.float64,
    )

    for node_id in node_ids:

        idx = id_to_index[node_id]

        coordinates[idx] = (
            coordinates_dict[node_id]
        )

        demands[idx] = (
            demands_dict.get(
                node_id,
                0.0,
            )
        )

    depot_index = (
        id_to_index[depot_id]
    )

    # --------------------------------------------------------
    # Keep depot at index 0
    # --------------------------------------------------------

    if depot_index != 0:

        order = [
            depot_index
        ] + [
            i
            for i in range(dimension)
            if i != depot_index
        ]

        coordinates = (
            coordinates[order]
        )

        demands = (
            demands[order]
        )

    # Depot demand should be zero
    demands[0] = 0.0

    instance = {

        "name": name,

        "dimension": dimension,

        "capacity": capacity,

        "depot": 0,

        "coordinates": coordinates,

        "demands": demands,
    }

    return instance


# ============================================================
# CVRPLib distance matrix
# ============================================================

def build_cvrplib_distance_matrix(
    instance,
):
    """
    CVRPLib EUC_2D distance:

        d_ij = round(
            sqrt(
                (x_i-x_j)^2
                +
                (y_i-y_j)^2
            )
        )

    Important:
    CVRPLib uses integer rounded Euclidean distances.
    """

    coords = instance["coordinates"]

    n = len(coords)

    matrix = np.zeros(
        (n, n),
        dtype=np.float64,
    )

    for i in range(n):

        xi, yi = coords[i]

        for j in range(
            i + 1,
            n,
        ):

            xj, yj = coords[j]

            d = math.sqrt(
                (xi - xj) ** 2
                +
                (yi - yj) ** 2
            )

            # TSPLIB / CVRPLib EUC_2D convention
            d = int(
                d + 0.5
            )

            matrix[i, j] = d
            matrix[j, i] = d

    return matrix


# ============================================================
# Gap
# ============================================================

def calculate_gap(
    cost,
    bks,
):
    """
    Gap (%) relative to public BKS.
    """

    return (
        (float(cost) - float(bks))
        /
        float(bks)
        *
        100.0
    )


# ============================================================
# Basic validation
# ============================================================

def validate_instance(
    instance,
):
    """
    Basic consistency checks.
    """

    n = instance["dimension"]

    coords = instance[
        "coordinates"
    ]

    demands = instance[
        "demands"
    ]

    capacity = instance[
        "capacity"
    ]

    if coords.shape != (n, 2):
        raise ValueError(
            "Invalid coordinate shape."
        )

    if len(demands) != n:
        raise ValueError(
            "Invalid demand vector."
        )

    if demands[0] != 0:
        raise ValueError(
            "Depot demand must be zero."
        )

    if np.any(
        demands[1:] > capacity
    ):
        raise ValueError(
            "At least one customer demand "
            "exceeds vehicle capacity."
        )

    return True


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":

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

    benchmark_names = [
        "A-n32-k5",
        "B-n50-k7",
        "E-n76-k14",
        "P-n101-k4",
        "X-n101-k25",
        "F-n135-k7",
        "M-n200-k17",
    ]

    print(
        "=" * 70
    )

    print(
        "CVRPLib instance check"
    )

    print(
        "=" * 70
    )

    for name in benchmark_names:

        path = (
            DATA_DIR
            /
            f"{name}.vrp"
        )

        instance = (
            load_cvrplib_instance(
                path
            )
        )

        validate_instance(
            instance
        )

        D = (
            build_cvrplib_distance_matrix(
                instance
            )
        )

        print(
            f"{name:15s} | "
            f"N={instance['dimension']:3d} | "
            f"Q={instance['capacity']:6.1f} | "
            f"BKS={CVRPLIB_BKS[name]:7d} | "
            f"Dmax={D.max():8.1f}"
        )

    print(
        "=" * 70
    )

    print(
        "All CVRPLib instances loaded successfully."
    )