from pathlib import Path

from iris_experiment.constants import DEFAULT_RANDOM_STATE, DEFAULT_TEST_SIZE, FEATURE_COLUMNS
from iris_experiment.data import ensure_dataset, load_dataset, preprocess_data, split_data
from iris_experiment.metrics import compute_metrics
from iris_experiment.models import predict_gaussian_nb, predict_logistic_regression, train_gaussian_nb, train_logistic_regression
from iris_experiment.reporting import build_predictions_frame, ensure_output_dirs, save_predictions_csv, save_summary_json, save_summary_markdown


def test_full_pipeline_reproduces_expected_metrics():
    base_dir = Path('.test-output') / 'pipeline'
    base_dir.mkdir(parents=True, exist_ok=True)

    data_path, _ = ensure_dataset(base_dir / 'iris.data')
    dataset = load_dataset(data_path)
    processed = preprocess_data(dataset)
    train_df, test_df = split_data(processed, test_size=DEFAULT_TEST_SIZE, random_state=DEFAULT_RANDOM_STATE)

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df['species_binary'].to_numpy(dtype=int).reshape(-1, 1)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df['species_binary'].to_numpy(dtype=int).reshape(-1, 1)

    theta, final_cost, loss_history = train_logistic_regression(X_train, y_train, alpha=0.01, iterations=1000)
    logistic_probabilities, logistic_predictions = predict_logistic_regression(X_test, theta)
    logistic_metrics = compute_metrics(y_test, logistic_predictions)

    nb_parameters = train_gaussian_nb(X_train, y_train)
    nb_predictions = predict_gaussian_nb(X_test, nb_parameters)
    nb_metrics = compute_metrics(y_test, nb_predictions)

    assert len(dataset) == 150
    assert processed['species_binary'].value_counts().sort_index().to_dict() == {0: 100, 1: 50}
    assert len(train_df) == 105
    assert len(test_df) == 45
    assert final_cost < 0.31
    assert len(loss_history) == 1000

    assert logistic_metrics == {
        'TP': 13,
        'FP': 1,
        'FN': 0,
        'TN': 31,
        'Accuracy': 0.9777777777777777,
        'Precision': 0.9285714285714286,
        'Recall': 1.0,
        'F1': 0.962962962962963,
    }
    assert nb_metrics == {
        'TP': 13,
        'FP': 4,
        'FN': 0,
        'TN': 28,
        'Accuracy': 0.9111111111111111,
        'Precision': 0.7647058823529411,
        'Recall': 1.0,
        'F1': 0.8666666666666666,
    }

    output_dirs = ensure_output_dirs(base_dir / 'artifacts')
    predictions = build_predictions_frame(test_df, logistic_probabilities, logistic_predictions, nb_predictions)
    summary = {
        'data_source': 'test',
        'data_path': str(data_path),
        'config': {'alpha': 0.01, 'iterations': 1000, 'random_state': DEFAULT_RANDOM_STATE},
        'split': {'train_rows': 105, 'test_rows': 45},
        'models': {
            'logistic_regression': {'metrics': logistic_metrics},
            'gaussian_naive_bayes': {'metrics': nb_metrics},
        },
    }

    predictions_path = save_predictions_csv(predictions, output_dirs['metrics'])
    summary_json_path = save_summary_json(summary, output_dirs['metrics'])
    summary_md_path = save_summary_markdown(summary, output_dirs['reports'])

    assert predictions_path.exists()
    assert summary_json_path.exists()
    assert summary_md_path.exists()
