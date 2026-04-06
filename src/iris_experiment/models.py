from __future__ import annotations

from typing import Any

import numpy as np

from iris_experiment.constants import EPSILON, FEATURE_COLUMNS


def add_bias(X: np.ndarray) -> np.ndarray:
    return np.c_[np.ones((X.shape[0], 1)), X]


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500, 500)
    probabilities = 1.0 / (1.0 + np.exp(-z))
    return np.clip(probabilities, 1e-12, 1 - 1e-12)


def compute_logistic_cost(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    probabilities = sigmoid(X @ theta)
    probabilities = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return float((-1.0 / len(y)) * np.sum(y * np.log(probabilities) + (1 - y) * np.log(1 - probabilities)))


def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    iterations: int,
) -> tuple[np.ndarray, float, list[float]]:
    X_bias = add_bias(X)
    theta = np.zeros((X_bias.shape[1], 1), dtype=float)
    loss_history: list[float] = []
    sample_count = X_bias.shape[0]

    for _ in range(iterations):
        probabilities = sigmoid(X_bias @ theta)
        gradient = (X_bias.T @ (probabilities - y)) / sample_count
        theta -= alpha * gradient
        loss_history.append(compute_logistic_cost(X_bias, y, theta))

    return theta, loss_history[-1], loss_history


def predict_logistic_regression(
    X: np.ndarray,
    theta: np.ndarray,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = sigmoid(add_bias(X) @ theta)
    predictions = (probabilities >= threshold).astype(int)
    return probabilities, predictions


def train_gaussian_nb(X: np.ndarray, y: np.ndarray) -> dict[int, dict[str, Any]]:
    y_flat = y.flatten()
    parameters: dict[int, dict[str, Any]] = {}

    for klass in (0, 1):
        X_class = X[y_flat == klass]
        parameters[klass] = {
            'prior': float(len(X_class) / len(X)),
            'mean': X_class.mean(axis=0),
            'std': X_class.std(axis=0) + EPSILON,
            'feature_names': FEATURE_COLUMNS,
        }

    return parameters


def gaussian_log_density(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    variance = std ** 2
    return -0.5 * np.log(2 * np.pi * variance) - ((X - mean) ** 2) / (2 * variance)


def predict_gaussian_nb(X: np.ndarray, parameters: dict[int, dict[str, Any]]) -> np.ndarray:
    log_posteriors = []
    for klass in (0, 1):
        prior = np.log(parameters[klass]['prior'])
        conditional = gaussian_log_density(X, parameters[klass]['mean'], parameters[klass]['std']).sum(axis=1)
        log_posteriors.append(prior + conditional)

    stacked = np.vstack(log_posteriors).T
    return np.argmax(stacked, axis=1).reshape(-1, 1)
