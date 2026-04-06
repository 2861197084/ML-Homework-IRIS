import numpy as np

from iris_experiment.models import (
    add_bias,
    compute_logistic_cost,
    gaussian_log_density,
    sigmoid,
    train_logistic_regression,
)


def test_sigmoid_is_bounded():
    values = sigmoid(np.array([[-1000.0], [0.0], [1000.0]]))
    assert np.all(values > 0.0)
    assert np.all(values < 1.0)


def test_add_bias_shape():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    biased = add_bias(X)
    assert biased.shape == (2, 3)
    assert np.allclose(biased[:, 0], 1.0)


def test_gaussian_log_density_shape():
    X = np.array([[1.0, 2.0], [1.5, 2.5]])
    density = gaussian_log_density(X, np.array([1.0, 2.0]), np.array([0.5, 0.5]))
    assert density.shape == X.shape


def test_logistic_cost_decreases_with_training():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([[0], [0], [1], [1]])
    biased = add_bias(X)
    initial_theta = np.zeros((biased.shape[1], 1))
    initial_cost = compute_logistic_cost(biased, y, initial_theta)

    _, final_cost, _ = train_logistic_regression(X, y, alpha=0.1, iterations=200)

    assert final_cost < initial_cost
