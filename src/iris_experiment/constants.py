from pathlib import Path


UCI_IRIS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
DEFAULT_DATA_PATH = Path("iris.data")
DEFAULT_OUTPUT_DIR = Path("artifacts")
DEFAULT_TEST_SIZE = 0.3
DEFAULT_RANDOM_STATE = 42
DEFAULT_ALPHA = 0.01
DEFAULT_ITERATIONS = 1000
EPSILON = 1e-9

COLUMN_NAMES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
]

FEATURE_COLUMNS = COLUMN_NAMES[:-1]
