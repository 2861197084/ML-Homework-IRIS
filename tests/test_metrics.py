import numpy as np

from iris_experiment.metrics import compute_metrics, confusion_matrix_array


def test_compute_metrics_handles_zero_division():
    y_true = np.array([[0], [0], [0]])
    y_pred = np.array([[0], [0], [0]])

    metrics = compute_metrics(y_true, y_pred)

    assert metrics['TP'] == 0
    assert metrics['FP'] == 0
    assert metrics['FN'] == 0
    assert metrics['TN'] == 3
    assert metrics['Precision'] == 0.0
    assert metrics['Recall'] == 0.0
    assert metrics['F1'] == 0.0


def test_confusion_matrix_array_layout():
    matrix = confusion_matrix_array({'TN': 31, 'FP': 1, 'FN': 0, 'TP': 13})
    assert np.array_equal(matrix, np.array([[31, 1], [0, 13]]))
