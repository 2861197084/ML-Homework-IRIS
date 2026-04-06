from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_output_dirs(output_dir: Path) -> dict[str, Path]:
    metrics_dir = output_dir / 'metrics'
    figures_dir = output_dir / 'figures'
    reports_dir = output_dir / 'reports'

    for directory in (metrics_dir, figures_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return {
        'root': output_dir,
        'metrics': metrics_dir,
        'figures': figures_dir,
        'reports': reports_dir,
    }


def build_predictions_frame(
    test_df: pd.DataFrame,
    logistic_probabilities,
    logistic_predictions,
    naive_bayes_predictions,
) -> pd.DataFrame:
    frame = test_df.copy()
    frame['species_binary'] = frame['species_binary'].astype(int)
    frame['logistic_probability'] = logistic_probabilities.flatten()
    frame['logistic_prediction'] = logistic_predictions.flatten().astype(int)
    frame['logistic_correct'] = frame['logistic_prediction'].eq(frame['species_binary'])
    frame['naive_bayes_prediction'] = naive_bayes_predictions.flatten().astype(int)
    frame['naive_bayes_correct'] = frame['naive_bayes_prediction'].eq(frame['species_binary'])
    return frame


def save_predictions_csv(predictions: pd.DataFrame, metrics_dir: Path) -> Path:
    path = metrics_dir / 'predictions.csv'
    predictions.to_csv(path, index=False, encoding='utf-8')
    return path


def save_summary_json(summary: dict[str, Any], metrics_dir: Path) -> Path:
    path = metrics_dir / 'summary.json'
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return path


def save_summary_markdown(summary: dict[str, Any], report_dir: Path) -> Path:
    logistic = summary['models']['logistic_regression']['metrics']
    bayes = summary['models']['gaussian_naive_bayes']['metrics']
    content = f"""# IRIS Virginica Experiment Summary

## Configuration

- Data source: {summary['data_source']}
- Data path: {summary['data_path']}
- Train samples: {summary['split']['train_rows']}
- Test samples: {summary['split']['test_rows']}
- Alpha: {summary['config']['alpha']}
- Iterations: {summary['config']['iterations']}
- Random state: {summary['config']['random_state']}

## Logistic Regression

- TP={logistic['TP']}, FP={logistic['FP']}, FN={logistic['FN']}, TN={logistic['TN']}
- Accuracy={logistic['Accuracy']:.6f}
- Precision={logistic['Precision']:.6f}
- Recall={logistic['Recall']:.6f}
- F1={logistic['F1']:.6f}

## Gaussian Naive Bayes

- TP={bayes['TP']}, FP={bayes['FP']}, FN={bayes['FN']}, TN={bayes['TN']}
- Accuracy={bayes['Accuracy']:.6f}
- Precision={bayes['Precision']:.6f}
- Recall={bayes['Recall']:.6f}
- F1={bayes['F1']:.6f}
"""
    path = report_dir / 'summary.md'
    path.write_text(content, encoding='utf-8')
    return path
