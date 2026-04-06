from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / 'artifacts' / 'metrics' / 'summary.json'
PREDICTIONS_PATH = ROOT / 'artifacts' / 'metrics' / 'predictions.csv'
OUTPUT_PATH = ROOT / '实验二_逻辑回归与朴素贝叶斯分类_实验报告.docx'
FIGURES_DIR = ROOT / 'artifacts' / 'figures'


def set_run_font(run, font_name: str = '宋体', size: float | None = None, bold: bool = False):
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn('w:eastAsia'), font_name)
    if size is not None:
        run.font.size = Pt(size)
    run.bold = bold


def set_paragraph_text(paragraph, text: str, *, font_name: str = '宋体', size: float = 12, bold: bool = False, align=None):
    paragraph.clear()
    run = paragraph.add_run(text)
    set_run_font(run, font_name=font_name, size=size, bold=bold)
    if align is not None:
        paragraph.alignment = align
    paragraph.paragraph_format.line_spacing = 1.5
    return paragraph


def add_page_number(section):
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement('w:fldSimple')
    fld.set(qn('w:instr'), 'PAGE')
    run = OxmlElement('w:r')
    text = OxmlElement('w:t')
    text.text = ''
    run.append(text)
    fld.append(run)
    footer._p.append(fld)


def set_document_defaults(document: Document):
    section = document.sections[0]
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.17)
    section.right_margin = Cm(3.17)
    add_page_number(section)
    normal = document.styles['Normal']
    normal.font.name = '宋体'
    normal._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    normal.font.size = Pt(12)


def add_cover(document: Document):
    for _ in range(2):
        document.add_paragraph()
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('实  验  报  告')
    set_run_font(run, font_name='黑体', size=22, bold=True)

    for _ in range(2):
        document.add_paragraph()

    info_lines = [
        '课程名称: 机器学习及优化',
        '姓名: 待填写',
        '学号: 待填写',
        '班级: 待填写',
        '日期: 2026.4.6',
    ]
    for line in info_lines:
        p = document.add_paragraph()
        set_paragraph_text(p, line, size=14)

    for _ in range(2):
        document.add_paragraph()

    p = document.add_paragraph()
    set_paragraph_text(p, '中国矿业大学计算机学院/人工智能学院', font_name='黑体', size=14, align=WD_ALIGN_PARAGRAPH.CENTER)

    table = document.add_table(rows=2, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    set_paragraph_text(table.cell(0, 0).paragraphs[0], '实验名称    实验二 逻辑回归与朴素贝叶斯分类             实验日期   2026.4.6', size=11)
    set_paragraph_text(table.cell(1, 0).paragraphs[0], '实验报告内容: 1.实验目的  2.实验内容  3.实验原理  4.实验过程与实现  5.实验结果与分析  6.实验体会  7.附录', size=11)

    document.add_page_break()


def add_heading(document: Document, text: str):
    p = document.add_paragraph()
    set_paragraph_text(p, text, font_name='黑体', size=14, bold=True)
    return p


def add_subheading(document: Document, text: str):
    p = document.add_paragraph()
    set_paragraph_text(p, text, font_name='黑体', size=12, bold=True)
    return p


def add_body_paragraph(document: Document, text: str):
    p = document.add_paragraph()
    set_paragraph_text(p, text, size=12)
    p.paragraph_format.first_line_indent = Cm(0.74)
    return p


def add_bullet(document: Document, text: str):
    p = document.add_paragraph(style='List Bullet')
    run = p.add_run(text)
    set_run_font(run, size=12)
    p.paragraph_format.line_spacing = 1.5
    return p


def add_code_block(document: Document, text: str):
    for line in text.strip('\n').splitlines():
        p = document.add_paragraph()
        set_paragraph_text(p, line, font_name='Consolas', size=10)
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)


def add_table_from_dataframe(document: Document, df: pd.DataFrame, title: str):
    add_body_paragraph(document, title)
    table = document.add_table(rows=1, cols=len(df.columns))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    header_cells = table.rows[0].cells
    for idx, column in enumerate(df.columns):
        set_paragraph_text(header_cells[idx].paragraphs[0], str(column), size=10, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            set_paragraph_text(cells[idx].paragraphs[0], str(value), size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    document.add_paragraph()


def add_image(document: Document, image_path: Path, caption: str, width_cm: float = 13.5):
    if not image_path.exists():
        return
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(image_path), width=Cm(width_cm))
    cap = document.add_paragraph()
    set_paragraph_text(cap, caption, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)


def build_report():
    summary = json.loads(SUMMARY_PATH.read_text(encoding='utf-8'))
    predictions = pd.read_csv(PREDICTIONS_PATH)
    logistic = summary['models']['logistic_regression']
    bayes = summary['models']['gaussian_naive_bayes']

    document = Document()
    set_document_defaults(document)
    add_cover(document)

    add_heading(document, '一、实验目的')
    add_body_paragraph(document, '通过本实验掌握逻辑回归与朴素贝叶斯分类模型的基本原理、参数求解方式及应用流程，进一步熟悉机器学习实验中数据准备、预处理、模型训练、测试评估和结果分析的完整过程。')
    add_bullet(document, '掌握逻辑回归二分类模型的表示、sigmoid 概率映射和梯度下降优化过程。')
    add_bullet(document, '掌握高斯朴素贝叶斯中先验概率、类条件概率及分类决策的计算方法。')
    add_bullet(document, '熟悉 IRIS 数据集的结构、标签映射、训练集/测试集划分及常用评价指标。')
    add_bullet(document, '在工程化代码组织下完成实验，理解可复现实验项目的构建方式。')

    add_heading(document, '二、实验内容')
    add_body_paragraph(document, '本实验基于 IRIS 鸢尾花数据集，完成样本是否属于维吉尼亚鸢尾（Iris-virginica）的二分类任务。按照实验文档要求，仅使用 numpy 自行实现逻辑回归和高斯朴素贝叶斯，不调用 sklearn 的高层分类 API。')
    add_bullet(document, '准备并读取 IRIS 数据集，识别各特征和标签含义。')
    add_bullet(document, '将 species 列映射为二值标签：Iris-virginica 记为 1，其余类别记为 0。')
    add_bullet(document, '按 70%/30% 划分训练集和测试集，随机种子固定为 42。')
    add_bullet(document, '训练逻辑回归模型和高斯朴素贝叶斯模型。')
    add_bullet(document, '在测试集上计算 Accuracy、Precision、Recall、F1，并结合可视化结果进行分析。')

    add_heading(document, '三、实验原理')
    add_subheading(document, '1. 逻辑回归')
    add_body_paragraph(document, '逻辑回归用于解决二分类问题。设输入特征向量为 x，参数向量为 θ，则模型先计算线性组合 z = θ^T x，再通过 sigmoid 函数 sigma(z) = 1 / (1 + exp(-z)) 将结果映射到 0 到 1 之间，表示样本属于正类的概率。')
    add_body_paragraph(document, '训练过程中使用对数似然对应的交叉熵损失函数，并采用批量梯度下降更新参数。经过多轮迭代后，模型能够找到一组较优参数，使预测概率与真实标签尽可能一致。')
    add_subheading(document, '2. 高斯朴素贝叶斯')
    add_body_paragraph(document, '朴素贝叶斯基于贝叶斯定理进行分类，并假设各特征在给定类别条件下相互独立。对于连续特征，本实验采用高斯朴素贝叶斯，认为各特征在不同类别下服从正态分布。')
    add_body_paragraph(document, '训练时需要估计每一类的先验概率，以及每个特征在类别条件下的均值和标准差。预测时，通过对每个类别计算对数后验概率并取最大值完成分类。')
    add_subheading(document, '3. 评价指标')
    add_body_paragraph(document, '本实验使用 Accuracy、Precision、Recall 和 F1 作为评价指标。其中 Accuracy 衡量整体分类正确率，Precision 衡量预测为正类样本中的正确比例，Recall 衡量真实正类样本被识别出来的比例，F1 是 Precision 与 Recall 的调和平均数。')

    add_heading(document, '四、实验过程与实现')
    add_subheading(document, '1. 工程化实现')
    add_body_paragraph(document, '本实验采用 uv 管理项目环境与依赖，代码入口为 experiment.py，核心实现拆分在 src/iris_experiment/ 包下，分别负责数据处理、模型实现、指标计算、可视化和结果导出。这样的组织方式便于复现实验、维护代码和扩展功能。')
    add_bullet(document, '数据模块：完成数据读取、空行清理、标签映射和训练集/测试集划分。')
    add_bullet(document, '模型模块：手写逻辑回归和高斯朴素贝叶斯，显式处理数值稳定性。')
    add_bullet(document, '结果模块：统一导出 summary.json、predictions.csv、summary.md 和图像结果。')
    add_bullet(document, '运行方式：uv sync；uv run python experiment.py。')
    add_subheading(document, '2. 数据准备与预处理')
    add_body_paragraph(document, 'IRIS 数据集共包含 150 条样本、4 个数值特征和 1 个类别标签。原始类别包括 Iris-setosa、Iris-versicolor、Iris-virginica。结合实验任务，将标签映射为二分类，其中非 virginica 为 0，virginica 为 1。')
    head_df = pd.DataFrame(summary['dataset']['head'])
    add_table_from_dataframe(document, head_df, '表 1  数据集前五行样本')
    counts_df = pd.DataFrame([
        ['总样本数', summary['dataset']['rows']],
        ['非 virginica 样本数', summary['dataset']['binary_counts']['0']],
        ['virginica 样本数', summary['dataset']['binary_counts']['1']],
        ['训练集样本数', summary['split']['train_rows']],
        ['测试集样本数', summary['split']['test_rows']],
    ], columns=['项目', '数值'])
    add_table_from_dataframe(document, counts_df, '表 2  数据集规模与划分情况')
    add_body_paragraph(document, '从描述统计和数据探索图可以看出，四个特征均不存在缺失值，且量纲相近，因此本实验不进行额外的归一化或标准化处理。')
    add_image(document, FIGURES_DIR / 'species_count.png', '图 1  IRIS 三类别样本数量分布', width_cm=10.5)
    add_image(document, FIGURES_DIR / 'correlation_heatmap.png', '图 2  特征相关性热力图', width_cm=11.5)
    add_image(document, FIGURES_DIR / 'binary_feature_histograms.png', '图 3  二分类视角下各特征分布图', width_cm=14.5)

    add_subheading(document, '3. 模型训练与实现细节')
    add_body_paragraph(document, '逻辑回归部分显式添加偏置项，参数 θ 初始化为零向量，学习率设为 0.01，迭代次数设为 1000。训练过程中记录损失变化，最终得到的参数维度为 5 x 1。')
    theta_df = pd.DataFrame({
        '参数项': ['bias', 'sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
        '参数值': logistic['theta'],
    })
    add_table_from_dataframe(document, theta_df, '表 3  逻辑回归最终参数')
    add_body_paragraph(document, '高斯朴素贝叶斯部分分别统计两类样本的先验概率、各特征均值和标准差，并使用对数概率和 epsilon 平滑避免数值下溢与除零问题。')
    nb_rows = []
    feature_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    for klass in ['0', '1']:
        for feature, mean_value, std_value in zip(feature_names, bayes['parameters'][klass]['mean'], bayes['parameters'][klass]['std']):
            nb_rows.append([klass, feature, round(mean_value, 6), round(std_value, 6)])
    nb_df = pd.DataFrame(nb_rows, columns=['类别', '特征', '均值', '标准差'])
    add_table_from_dataframe(document, nb_df, '表 4  高斯朴素贝叶斯参数统计')
    add_image(document, FIGURES_DIR / 'loss_curve.png', '图 4  逻辑回归损失曲线', width_cm=13.0)
    add_image(document, FIGURES_DIR / 'naive_bayes_parameters.png', '图 5  高斯朴素贝叶斯特征参数对比', width_cm=14.0)

    add_heading(document, '五、实验结果与分析')
    metrics_df = pd.DataFrame([
        ['逻辑回归', logistic['metrics']['TP'], logistic['metrics']['FP'], logistic['metrics']['FN'], logistic['metrics']['TN'], round(logistic['metrics']['Accuracy'], 6), round(logistic['metrics']['Precision'], 6), round(logistic['metrics']['Recall'], 6), round(logistic['metrics']['F1'], 6)],
        ['高斯朴素贝叶斯', bayes['metrics']['TP'], bayes['metrics']['FP'], bayes['metrics']['FN'], bayes['metrics']['TN'], round(bayes['metrics']['Accuracy'], 6), round(bayes['metrics']['Precision'], 6), round(bayes['metrics']['Recall'], 6), round(bayes['metrics']['F1'], 6)],
    ], columns=['模型', 'TP', 'FP', 'FN', 'TN', 'Accuracy', 'Precision', 'Recall', 'F1'])
    add_table_from_dataframe(document, metrics_df, '表 5  两种模型在测试集上的评估结果')
    add_image(document, FIGURES_DIR / 'confusion_matrix_logistic.png', '图 6  逻辑回归混淆矩阵', width_cm=10.0)
    add_image(document, FIGURES_DIR / 'confusion_matrix_naive_bayes.png', '图 7  高斯朴素贝叶斯混淆矩阵', width_cm=10.0)
    add_image(document, FIGURES_DIR / 'metrics_comparison.png', '图 8  两种模型评价指标对比', width_cm=13.0)
    add_image(document, FIGURES_DIR / 'logistic_probability_distribution.png', '图 9  逻辑回归正类概率分布', width_cm=13.0)

    add_body_paragraph(document, '从实验结果看，逻辑回归模型表现最好，在测试集上取得 0.977778 的准确率和 0.962963 的 F1 值，仅错分 1 个样本；高斯朴素贝叶斯取得 0.911111 的准确率和 0.866667 的 F1 值，共错分 4 个样本。两种模型的 Recall 都达到 1.0，说明它们都能够识别出全部的 virginica 正样本。')
    add_body_paragraph(document, '逻辑回归的 Precision 明显高于朴素贝叶斯，说明其将非 virginica 错判为 virginica 的情况更少。结合花瓣长度和花瓣宽度相关图可以发现，这两个特征对分类贡献最大，而少量 versicolor 与 virginica 在边界区域存在重叠，是发生误分类的主要原因。')

    logistic_errors = predictions.loc[~predictions['logistic_correct'], ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species', 'logistic_probability', 'logistic_prediction']].copy()
    if not logistic_errors.empty:
        logistic_errors.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', '真实类别', '预测概率', '预测标签']
        add_table_from_dataframe(document, logistic_errors.round(6), '表 6  逻辑回归误分类样本')

    bayes_errors = predictions.loc[~predictions['naive_bayes_correct'], ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species', 'naive_bayes_prediction']].copy()
    if not bayes_errors.empty:
        bayes_errors.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', '真实类别', '预测标签']
        add_table_from_dataframe(document, bayes_errors, '表 7  高斯朴素贝叶斯误分类样本')

    add_heading(document, '六、实验体会')
    add_body_paragraph(document, '通过本实验，我进一步理解了逻辑回归和朴素贝叶斯虽然都可用于二分类任务，但它们的建模思路完全不同。逻辑回归直接学习判别边界，能够通过优化过程获得更贴合数据分布的参数；朴素贝叶斯依赖条件独立假设，训练高效，但当特征之间存在相关性时性能会受到一定影响。')
    add_body_paragraph(document, '从工程实践角度看，将实验重构为 uv 管理的项目并拆分为数据、模型、指标、可视化和结果导出模块后，实验具备了更好的可复现性和可维护性。相比单文件脚本，这种组织方式更适合后续继续补充实验报告、扩展可视化或增加更多模型比较。')
    add_body_paragraph(document, '本实验也说明了在 IRIS 数据集上，花瓣相关特征具有很强的判别能力。后续如果需要进一步提升模型表现，可以考虑更系统的特征分析、交叉验证以及多种随机划分下的稳定性实验，但在本次实验文档要求下，当前结果已经较好地完成了任务。')

    add_heading(document, '附录')
    add_subheading(document, '附录 A  项目目录结构')
    add_body_paragraph(document, '本实验项目采用脚本入口加包内模块的组织方式，兼顾实验复现和工程可维护性。目录结构如下：')
    add_code_block(document, '''
E:\\myf\\Programming\\PythonProjects\\AI\\ML\\homework2
|-- experiment.py
|-- pyproject.toml
|-- README.md
|-- iris.data
|-- artifacts/
|   |-- figures/
|   |-- metrics/
|   `-- reports/
|-- scripts/
|   `-- generate_report.py
|-- src/
|   `-- iris_experiment/
|       |-- constants.py
|       |-- data.py
|       |-- main.py
|       |-- metrics.py
|       |-- models.py
|       |-- reporting.py
|       `-- visualization.py
`-- tests/
    |-- test_experiment.py
    |-- test_metrics.py
    `-- test_models.py
''')

    add_subheading(document, '附录 B  输出文件说明')
    outputs_df = pd.DataFrame([
        ['artifacts/metrics/summary.json', '保存实验配置、数据集统计、模型参数和两种模型的评价指标'],
        ['artifacts/metrics/predictions.csv', '保存测试集样本的真实标签、预测概率、预测结果及误分类标记'],
        ['artifacts/reports/summary.md', '保存简要实验摘要，便于后续整理报告内容'],
        ['artifacts/figures/species_count.png', '三类别样本数量分布图'],
        ['artifacts/figures/correlation_heatmap.png', '特征相关性热力图'],
        ['artifacts/figures/loss_curve.png', '逻辑回归训练损失曲线'],
        ['artifacts/figures/confusion_matrix_logistic.png', '逻辑回归混淆矩阵图'],
        ['artifacts/figures/confusion_matrix_naive_bayes.png', '朴素贝叶斯混淆矩阵图'],
        [str(OUTPUT_PATH.name), '基于实验结果自动生成的 Word 实验报告'],
    ], columns=['文件路径', '作用说明'])
    add_table_from_dataframe(document, outputs_df, '表 8  项目主要输出文件')

    add_subheading(document, '附录 C  核心代码说明')
    add_body_paragraph(document, '项目中最核心的代码集中在模型训练与预测模块。逻辑回归通过批量梯度下降更新参数，高斯朴素贝叶斯通过估计各类别先验和特征分布完成分类。以下摘录核心实现片段：')
    add_code_block(document, '''
def train_logistic_regression(X, y, alpha, iterations):
    X_bias = add_bias(X)
    theta = np.zeros((X_bias.shape[1], 1), dtype=float)
    for _ in range(iterations):
        probabilities = sigmoid(X_bias @ theta)
        gradient = (X_bias.T @ (probabilities - y)) / X_bias.shape[0]
        theta -= alpha * gradient
    return theta
''')
    add_body_paragraph(document, '上述代码体现了逻辑回归的核心思想：先计算预测概率，再根据损失函数对参数求梯度，并逐步减小损失。')
    add_code_block(document, '''
def predict_gaussian_nb(X, parameters):
    log_posteriors = []
    for klass in (0, 1):
        prior = np.log(parameters[klass]["prior"])
        conditional = gaussian_log_density(
            X, parameters[klass]["mean"], parameters[klass]["std"]
        ).sum(axis=1)
        log_posteriors.append(prior + conditional)
    return np.argmax(np.vstack(log_posteriors).T, axis=1).reshape(-1, 1)
''')
    add_body_paragraph(document, '该片段展示了朴素贝叶斯的预测过程，即分别计算样本属于各类别的对数后验概率，并取最大值作为最终分类结果。')
    add_code_block(document, '''
def compute_metrics(y_true, y_pred):
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    ...
''')
    add_body_paragraph(document, '指标计算模块统一输出 TP、FP、FN、TN、Accuracy、Precision、Recall 和 F1，为报告分析和结果对比提供了直接依据。')

    document.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == '__main__':
    build_report()
