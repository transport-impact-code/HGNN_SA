# -*- coding: utf-8 -*-

from pathlib import Path


# =========================================================
# 1. Project Paths
# =========================================================

SRC_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = SRC_DIR.parent

DATA_DIR = PROJECT_ROOT / "data_all"

MODEL_DIR = PROJECT_ROOT / "models_all"

RESULT_DIR = PROJECT_ROOT / "results_all"


# ---------------------------------------------------------
# Result subdirectories
# ---------------------------------------------------------

PREDICTION_RESULT_DIR = (
    RESULT_DIR / "prediction"
)

RANKING_RESULT_DIR = (
    RESULT_DIR / "ranking"
)

OPTIMIZATION_RESULT_DIR = (
    RESULT_DIR / "optimization"
)

STATISTICS_RESULT_DIR = (
    RESULT_DIR / "statistics"
)


# ---------------------------------------------------------
# Automatically create directories
# ---------------------------------------------------------

for directory in [
    DATA_DIR,
    MODEL_DIR,
    RESULT_DIR,
    PREDICTION_RESULT_DIR,
    RANKING_RESULT_DIR,
    OPTIMIZATION_RESULT_DIR,
    STATISTICS_RESULT_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# =========================================================
# 2. Global Random Seed
# =========================================================

GLOBAL_SEED = 42


# =========================================================
# 3. CVRP Problem Settings
# =========================================================

PROBLEM_SIZES = [
    20,
    50,
    100
]


# ---------------------------------------------------------
# Common demand / capacity settings
# ---------------------------------------------------------

VEHICLE_CAPACITY = 50

DEMAND_LOW = 1

DEMAND_HIGH = 9


# =========================================================
# 4. Dataset Generation Settings
# =========================================================

NUM_INSTANCES = 100

ROUTES_PER_INSTANCE = 300


# ---------------------------------------------------------
# Split ratios
# ---------------------------------------------------------

TRAIN_RATIO = 0.80

VAL_RATIO = 0.10

TEST_RATIO = 0.10


# =========================================================
# 5. Route Features
# =========================================================

# Node features:
#
# 1. x coordinate
# 2. y coordinate
# 3. normalized demand
# 4. normalized route position
#
NODE_FEATURE_DIM = 4


# =========================================================
# 6. HGNN Model Settings
# =========================================================

HGNN_HIDDEN_DIM = 128

HGNN_NUM_LAYERS = 3

HGNN_MLP_HIDDEN_DIM = 256

HGNN_DROPOUT = 0.1


# =========================================================
# 7. HGNN Training Settings
# =========================================================

# =========================================================
# HGNN Training
# =========================================================

HGNN_HIDDEN_DIM = 128
HGNN_NUM_LAYERS = 3
HGNN_MLP_HIDDEN_DIM = 256
HGNN_DROPOUT = 0.1

BATCH_SIZE = 256
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.0
LR_DECAY = 0.97
NUM_EPOCHS = 100

EARLY_STOPPING_PATIENCE = 15


# =========================================================
# 8. Candidate Ranking Settings
# =========================================================

NUM_CANDIDATES = 100

STATES_PER_INSTANCE = 20

TOP_K_VALUES = [
    1,
    5,
    10,
    20
]

DEFAULT_TOP_K = 10


# =========================================================
# 9. Simulated Annealing Settings
# =========================================================

SA_INITIAL_TEMPERATURE = 1.0

SA_COOLING_RATE = 0.995

SA_ITERATIONS = 5000

SA_CANDIDATES_PER_ITERATION = 100

RUNS_PER_INSTANCE = 5


# =========================================================
# 10. File Helpers
# =========================================================

def dataset_path(
    num_customers
):
    """
    Return route dataset path for a problem size.
    """

    return (
        DATA_DIR
        /
        f"route_dataset_cvrp{num_customers}.pkl"
    )


def model_path(
    num_customers
):
    """
    Return HGNN checkpoint path for a problem size.
    """

    return (
        MODEL_DIR
        /
        f"best_hgnn_cvrp{num_customers}.pt"
    )


def prediction_result_dir(
    num_customers
):
    """
    Return route prediction result directory.
    """

    path = (
        PREDICTION_RESULT_DIR
        /
        f"cvrp{num_customers}"
    )

    path.mkdir(
        parents=True,
        exist_ok=True
    )

    return path


def ranking_result_dir(
    num_customers
):
    """
    Return candidate ranking result directory.
    """

    path = (
        RANKING_RESULT_DIR
        /
        f"cvrp{num_customers}"
    )

    path.mkdir(
        parents=True,
        exist_ok=True
    )

    return path


def optimization_result_dir(
    num_customers
):
    """
    Return optimization result directory.
    """

    path = (
        OPTIMIZATION_RESULT_DIR
        /
        f"cvrp{num_customers}"
    )

    path.mkdir(
        parents=True,
        exist_ok=True
    )

    return path


# =========================================================
# 11. Configuration Summary
# =========================================================

def print_config():

    print(
        "=" * 70
    )

    print(
        "Unified CVRP Experimental Configuration"
    )

    print(
        "=" * 70
    )

    print(
        "Project root:",
        PROJECT_ROOT
    )

    print(
        "Source directory:",
        SRC_DIR
    )

    print(
        "Data directory:",
        DATA_DIR
    )

    print(
        "Model directory:",
        MODEL_DIR
    )

    print(
        "Result directory:",
        RESULT_DIR
    )

    print()

    print(
        "Problem sizes:",
        PROBLEM_SIZES
    )

    print(
        "Vehicle capacity:",
        VEHICLE_CAPACITY
    )

    print(
        "Demand range:",
        f"[{DEMAND_LOW}, {DEMAND_HIGH}]"
    )

    print(
        "Instances per size:",
        NUM_INSTANCES
    )

    print()

    print(
        "HGNN hidden dim:",
        HGNN_HIDDEN_DIM
    )

    print(
        "HGNN layers:",
        HGNN_NUM_LAYERS
    )

    print(
        "Batch size:",
        BATCH_SIZE
    )

    print(
        "Learning rate:",
        LEARNING_RATE
    )

    print(
        "Training epochs:",
        NUM_EPOCHS
    )

    print()

    print(
        "Ranking candidates:",
        NUM_CANDIDATES
    )

    print(
        "Top-K values:",
        TOP_K_VALUES
    )

    print(
        "Default Top-K:",
        DEFAULT_TOP_K
    )

    print(
        "=" * 70
    )


# =========================================================
# 12. Test
# =========================================================

if __name__ == "__main__":

    print_config()

    print()

    for size in PROBLEM_SIZES:

        print(
            f"CVRP{size}"
        )

        print(
            "Dataset:",
            dataset_path(size)
        )

        print(
            "Model:",
            model_path(size)
        )

        print()