# IRIS Virginica Binary Classification Experiment

本项目完成 IRIS 数据集上 `Iris-virginica` 的二分类实验

## Environment

使用 `uv` 管理依赖：

```bash
uv sync
```

## Run

默认运行完整实验：

```bash
uv run python experiment.py
```

常用参数示例：

```bash
uv run python experiment.py --alpha 0.01 --iterations 1000
uv run python experiment.py --data-path iris.data --output-dir artifacts
```

## Project Structure

```text
.
|-- experiment.py
|-- pyproject.toml
|-- README.md
|-- iris.data
|-- src/iris_experiment/
|   |-- constants.py
|   |-- data.py
|   |-- main.py
|   |-- metrics.py
|   |-- models.py
|   |-- reporting.py
|   `-- visualization.py
`-- tests/
```

## Outputs

运行后会在输出目录下生成：

- `artifacts/metrics/summary.json`：实验配置、数据集信息和两个模型的评估指标
- `artifacts/metrics/predictions.csv`：测试集真值、预测结果、概率和误分类标记
- `artifacts/reports/summary.md`：适合写入实验报告的结果摘要
- `artifacts/figures/`：数据探索图和模型结果图

## Expected Results

在默认参数和文档口径下，目标结果如下：

- 逻辑回归：`TP=13, FP=1, FN=0, TN=31`，`Accuracy≈0.977778`，`F1≈0.962963`
- 高斯朴素贝叶斯：`TP=13, FP=4, FN=0, TN=28`，`Accuracy≈0.911111`，`F1≈0.866667`

## Tests

```bash
uv run pytest
```
