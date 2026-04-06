from __future__ import annotations

import argparse
from pathlib import Path

from iris_experiment.constants import (
    DEFAULT_ALPHA,
    DEFAULT_DATA_PATH,
    DEFAULT_ITERATIONS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    FEATURE_COLUMNS,
)
from iris_experiment.data import ensure_dataset, load_dataset, preprocess_data, split_data, summarize_dataset
from iris_experiment.metrics import compute_metrics
from iris_experiment.models import predict_gaussian_nb, predict_logistic_regression, train_gaussian_nb, train_logistic_regression
from iris_experiment.reporting import (
    build_predictions_frame,
    ensure_output_dirs,
    save_predictions_csv,
    save_summary_json,
    save_summary_markdown,
)
from iris_experiment.visualization import (
    plot_binary_boxplots,
    plot_binary_feature_histograms,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_logistic_probability_distribution,
    plot_loss_curve,
    plot_metrics_comparison,
    plot_nb_parameter_comparison,
    plot_pairplot,
    plot_species_count,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='IRIS virginica binary classification experiment')
    parser.add_argument('--data-path', type=Path, default=DEFAULT_DATA_PATH, help='Path to iris.data')
    parser.add_argument('--alpha', type=float, default=DEFAULT_ALPHA, help='Learning rate for logistic regression')
    parser.add_argument('--iterations', type=int, default=DEFAULT_ITERATIONS, help='Number of gradient updates')
    parser.add_argument('--test-size', type=float, default=DEFAULT_TEST_SIZE, help='Test split ratio')
    parser.add_argument('--random-state', type=int, default=DEFAULT_RANDOM_STATE, help='Random seed for train/test split')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR, help='Directory for generated artifacts')
    return parser.parse_args()


def print_section(title: str) -> None:
    print('=' * 80)
    print(title)
    print('=' * 80)


def print_metrics_block(title: str, metrics: dict) -> None:
    print(title)
    print('-' * 80)
    for key in ('TP', 'FP', 'FN', 'TN'):
        print(f'{key}: {metrics[key]}')
    for key in ('Accuracy', 'Precision', 'Recall', 'F1'):
        print(f'{key}: {metrics[key]:.6f}')


def main() -> None:
    args = parse_args()
    output_dirs = ensure_output_dirs(args.output_dir)

    data_path, source = ensure_dataset(args.data_path)
    dataset = load_dataset(data_path)
    processed = preprocess_data(dataset)
    dataset_summary = summarize_dataset(dataset, processed)
    train_df, test_df = split_data(processed, test_size=args.test_size, random_state=args.random_state)

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df['species_binary'].to_numpy(dtype=int).reshape(-1, 1)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df['species_binary'].to_numpy(dtype=int).reshape(-1, 1)

    theta, final_cost, loss_history = train_logistic_regression(
        X_train,
        y_train,
        alpha=args.alpha,
        iterations=args.iterations,
    )
    logistic_probabilities, logistic_predictions = predict_logistic_regression(X_test, theta)
    logistic_metrics = compute_metrics(y_test, logistic_predictions)

    nb_parameters = train_gaussian_nb(X_train, y_train)
    nb_predictions = predict_gaussian_nb(X_test, nb_parameters)
    nb_metrics = compute_metrics(y_test, nb_predictions)

    predictions = build_predictions_frame(test_df, logistic_probabilities, logistic_predictions, nb_predictions)

    figure_paths = [
        plot_species_count(processed, output_dirs['figures']),
        plot_binary_feature_histograms(processed, output_dirs['figures']),
        plot_binary_boxplots(processed, output_dirs['figures']),
        plot_correlation_heatmap(processed, output_dirs['figures']),
        plot_pairplot(dataset, output_dirs['figures']),
        plot_loss_curve(loss_history, output_dirs['figures']),
        plot_logistic_probability_distribution(predictions, output_dirs['figures']),
        plot_confusion_matrix(logistic_metrics, 'Logistic Regression Confusion Matrix', 'confusion_matrix_logistic.png', output_dirs['figures']),
        plot_confusion_matrix(nb_metrics, 'Gaussian Naive Bayes Confusion Matrix', 'confusion_matrix_naive_bayes.png', output_dirs['figures']),
        plot_metrics_comparison(logistic_metrics, nb_metrics, output_dirs['figures']),
        plot_nb_parameter_comparison(nb_parameters, output_dirs['figures']),
    ]

    summary = {
        'data_source': source,
        'data_path': str(data_path.resolve()),
        'config': {
            'alpha': args.alpha,
            'iterations': args.iterations,
            'test_size': args.test_size,
            'random_state': args.random_state,
            'output_dir': str(args.output_dir.resolve()),
        },
        'dataset': dataset_summary,
        'split': {
            'train_rows': int(len(train_df)),
            'test_rows': int(len(test_df)),
            'train_shape': list(X_train.shape),
            'test_shape': list(X_test.shape),
        },
        'models': {
            'logistic_regression': {
                'theta_shape': list(theta.shape),
                'theta': theta.flatten().round(6).tolist(),
                'final_cost': final_cost,
                'metrics': logistic_metrics,
            },
            'gaussian_naive_bayes': {
                'parameters': {
                    str(klass): {
                        'prior': values['prior'],
                        'mean': values['mean'].round(6).tolist(),
                        'std': values['std'].round(6).tolist(),
                    }
                    for klass, values in nb_parameters.items()
                },
                'metrics': nb_metrics,
            },
        },
        'artifacts': {
            'figures': [str(path.resolve()) for path in figure_paths],
        },
    }

    save_predictions_csv(predictions, output_dirs['metrics'])
    save_summary_json(summary, output_dirs['metrics'])
    save_summary_markdown(summary, output_dirs['reports'])

    print_section('1. Dataset Overview')
    print(f'Data path: {data_path.resolve()}')
    print(f'Data source: {source}')
    print(f'Rows: {dataset_summary["rows"]}')
    print(f'Species values: {dataset_summary["species_values"]}')
    print('First five rows:')
    print(dataset.head())
    print('Null counts:')
    print(dataset.isnull().sum())
    print('Binary label counts:')
    print(dataset_summary['binary_counts'])

    print_section('2. Train/Test Split')
    print(f'Train rows: {len(train_df)}')
    print(f'Test rows: {len(test_df)}')
    print(f'X_train shape: {X_train.shape}, y_train shape: {y_train.shape}')
    print(f'X_test shape: {X_test.shape}, y_test shape: {y_test.shape}')

    print_section('3. Logistic Regression')
    print(f'Theta shape: {theta.shape}')
    print(f'Final cost: {final_cost:.6f}')
    print('First 10 probabilities:')
    print(logistic_probabilities[:10].flatten().round(6))
    print_metrics_block('Test metrics', logistic_metrics)

    print_section('4. Gaussian Naive Bayes')
    for klass, values in nb_parameters.items():
        print(f"Class {klass} prior: {values['prior']:.6f}")
        print(f"Class {klass} mean: {values['mean'].round(6)}")
        print(f"Class {klass} std: {values['std'].round(6)}")
    print_metrics_block('Test metrics', nb_metrics)

    print_section('5. Saved Artifacts')
    print(f"Metrics JSON: {(output_dirs['metrics'] / 'summary.json').resolve()}")
    print(f"Predictions CSV: {(output_dirs['metrics'] / 'predictions.csv').resolve()}")
    print(f"Summary Markdown: {(output_dirs['reports'] / 'summary.md').resolve()}")
    print(f"Figures directory: {output_dirs['figures'].resolve()}")
