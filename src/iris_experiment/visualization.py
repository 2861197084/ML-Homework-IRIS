from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from iris_experiment.constants import FEATURE_COLUMNS
from iris_experiment.metrics import confusion_matrix_array


sns.set_theme(style='whitegrid')


def _save_current_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_species_count(dataset: pd.DataFrame, output_dir: Path) -> Path:
    plt.figure(figsize=(7, 4))
    sns.countplot(data=dataset, x='species', hue='species', palette='Set2', legend=False)
    plt.title('Species Distribution')
    plt.xlabel('Species')
    plt.ylabel('Count')
    path = output_dir / 'species_count.png'
    _save_current_figure(path)
    return path


def plot_binary_feature_histograms(dataset: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, feature in zip(axes.flatten(), FEATURE_COLUMNS):
        sns.histplot(
            data=dataset,
            x=feature,
            hue='species_binary',
            kde=True,
            bins=15,
            ax=axis,
            palette='Set1',
            element='step',
        )
        axis.set_title(f'{feature} distribution')
    path = output_dir / 'binary_feature_histograms.png'
    _save_current_figure(path)
    return path


def plot_binary_boxplots(dataset: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, feature in zip(axes.flatten(), FEATURE_COLUMNS):
        sns.boxplot(data=dataset, x='species_binary', y=feature, hue='species_binary', ax=axis, palette='Set2', legend=False)
        axis.set_title(f'{feature} by binary label')
    path = output_dir / 'binary_feature_boxplots.png'
    _save_current_figure(path)
    return path


def plot_correlation_heatmap(dataset: pd.DataFrame, output_dir: Path) -> Path:
    plt.figure(figsize=(7, 6))
    sns.heatmap(dataset[FEATURE_COLUMNS].corr(), annot=True, cmap='YlGnBu', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    path = output_dir / 'correlation_heatmap.png'
    _save_current_figure(path)
    return path


def plot_pairplot(dataset: pd.DataFrame, output_dir: Path) -> Path:
    pair_grid = sns.pairplot(dataset[FEATURE_COLUMNS + ['species']], hue='species', corner=True, diag_kind='hist')
    pair_grid.figure.suptitle('IRIS Pairplot', y=1.02)
    path = output_dir / 'species_pairplot.png'
    pair_grid.figure.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(pair_grid.figure)
    return path


def plot_loss_curve(loss_history: list[float], output_dir: Path) -> Path:
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(loss_history) + 1), loss_history, color='#c44e52')
    plt.title('Logistic Regression Loss Curve')
    plt.xlabel('Iteration')
    plt.ylabel('Cross-Entropy Loss')
    path = output_dir / 'loss_curve.png'
    _save_current_figure(path)
    return path


def plot_logistic_probability_distribution(predictions: pd.DataFrame, output_dir: Path) -> Path:
    plt.figure(figsize=(8, 4))
    sns.histplot(
        data=predictions,
        x='logistic_probability',
        hue='species_binary',
        bins=12,
        kde=True,
        palette='Set1',
        element='step',
    )
    plt.title('Logistic Regression Probability Distribution')
    plt.xlabel('Predicted positive probability')
    path = output_dir / 'logistic_probability_distribution.png'
    _save_current_figure(path)
    return path


def plot_confusion_matrix(metrics: dict, title: str, file_name: str, output_dir: Path) -> Path:
    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix_array(metrics), annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks([0.5, 1.5], ['0', '1'])
    plt.yticks([0.5, 1.5], ['0', '1'], rotation=0)
    path = output_dir / file_name
    _save_current_figure(path)
    return path


def plot_metrics_comparison(logistic_metrics: dict, bayes_metrics: dict, output_dir: Path) -> Path:
    comparison = pd.DataFrame(
        {
            'metric': ['Accuracy', 'Precision', 'Recall', 'F1'],
            'Logistic Regression': [
                logistic_metrics['Accuracy'],
                logistic_metrics['Precision'],
                logistic_metrics['Recall'],
                logistic_metrics['F1'],
            ],
            'Gaussian Naive Bayes': [
                bayes_metrics['Accuracy'],
                bayes_metrics['Precision'],
                bayes_metrics['Recall'],
                bayes_metrics['F1'],
            ],
        }
    )
    melted = comparison.melt(id_vars='metric', var_name='model', value_name='score')
    plt.figure(figsize=(8, 5))
    sns.barplot(data=melted, x='metric', y='score', hue='model', palette='Set2')
    plt.ylim(0, 1.05)
    plt.title('Model Metrics Comparison')
    path = output_dir / 'metrics_comparison.png'
    _save_current_figure(path)
    return path


def plot_nb_parameter_comparison(parameters: dict, output_dir: Path) -> Path:
    stats = []
    for klass in (0, 1):
        for feature, mean_value, std_value in zip(
            parameters[klass]['feature_names'],
            parameters[klass]['mean'],
            parameters[klass]['std'],
        ):
            stats.append({'class': klass, 'feature': feature, 'stat': 'mean', 'value': mean_value})
            stats.append({'class': klass, 'feature': feature, 'stat': 'std', 'value': std_value})

    stats_df = pd.DataFrame(stats)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    sns.barplot(data=stats_df[stats_df['stat'] == 'mean'], x='feature', y='value', hue='class', ax=axes[0], palette='Set2')
    axes[0].set_title('Naive Bayes Feature Means')
    axes[0].tick_params(axis='x', rotation=25)
    sns.barplot(data=stats_df[stats_df['stat'] == 'std'], x='feature', y='value', hue='class', ax=axes[1], palette='Set1')
    axes[1].set_title('Naive Bayes Feature Standard Deviations')
    axes[1].tick_params(axis='x', rotation=25)
    path = output_dir / 'naive_bayes_parameters.png'
    _save_current_figure(path)
    return path
