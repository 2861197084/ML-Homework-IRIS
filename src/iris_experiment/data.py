from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from iris_experiment.constants import COLUMN_NAMES, DEFAULT_RANDOM_STATE, DEFAULT_TEST_SIZE, UCI_IRIS_URL


def write_sklearn_iris_data(path: Path) -> None:
    iris = load_iris()
    species_names = [f"Iris-{iris.target_names[target]}" for target in iris.target]
    dataset = pd.DataFrame(iris.data, columns=COLUMN_NAMES[:-1])
    dataset["species"] = species_names
    path.write_text(dataset.to_csv(index=False, header=False, lineterminator="\n"), encoding="utf-8")


def ensure_dataset(data_path: Path) -> tuple[Path, str]:
    if data_path.exists():
        return data_path, "local file"

    try:
        with urlopen(UCI_IRIS_URL, timeout=10) as response:
            raw = response.read().decode("utf-8").strip()
        data_path.write_text(raw + "\n", encoding="utf-8")
        return data_path, "downloaded from UCI"
    except (OSError, URLError):
        write_sklearn_iris_data(data_path)
        return data_path, "generated from sklearn iris fallback"


def load_dataset(data_path: Path) -> pd.DataFrame:
    dataset = pd.read_csv(data_path, header=None, names=COLUMN_NAMES)
    dataset = dataset.dropna(how="all")
    dataset = dataset.dropna(subset=["species"]).reset_index(drop=True)
    return dataset


def preprocess_data(dataset: pd.DataFrame) -> pd.DataFrame:
    processed = dataset.copy()
    processed["species_binary"] = processed["species"].eq("Iris-virginica").astype(int)
    return processed


def summarize_dataset(dataset: pd.DataFrame, processed: pd.DataFrame) -> dict[str, Any]:
    counts = processed["species_binary"].value_counts().sort_index()
    return {
        "rows": int(len(dataset)),
        "columns": COLUMN_NAMES,
        "species_values": dataset["species"].unique().tolist(),
        "null_counts": dataset.isnull().sum().to_dict(),
        "describe": dataset.describe().round(6).to_dict(),
        "binary_counts": {
            "0": int(counts.get(0, 0)),
            "1": int(counts.get(1, 0)),
        },
        "head": dataset.head().to_dict(orient="records"),
    }


def split_data(
    dataset: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(dataset, test_size=test_size, random_state=random_state)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
