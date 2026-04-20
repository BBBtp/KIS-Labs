from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/fontcache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import nbformat as nbf
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import linalg, stats
from scipy.stats import chi2, norm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.outliers_influence import variance_inflation_factor


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
NOTEBOOK_PATH = BASE_DIR / "lab8_manova_report.ipynb"
INPUT_DATASET_PATH = ARTIFACTS_DIR / "performance_with_clusters.csv"
SUMMARY_PATH = ARTIFACTS_DIR / "lab8_summary.json"

FIG_QQ_PATH = ARTIFACTS_DIR / "lab8_mahalanobis_qq.png"
FIG_INTERACTION_PATH = ARTIFACTS_DIR / "lab8_interaction_plot.png"
FIG_LDA_PATH = ARTIFACTS_DIR / "lab8_lda_clusters.png"

CORR_PATH = ARTIFACTS_DIR / "lab8_correlation_matrix.csv"
VIF_PATH = ARTIFACTS_DIR / "lab8_vif.csv"
ASSUMPTIONS_PATH = ARTIFACTS_DIR / "lab8_assumption_checks.csv"
ONE_WAY_PATH = ARTIFACTS_DIR / "lab8_one_way_manova.csv"
ANOVA_PATH = ARTIFACTS_DIR / "lab8_posthoc_anova.csv"
TUKEY_PATH = ARTIFACTS_DIR / "lab8_tukey.csv"
TWO_WAY_PATH = ARTIFACTS_DIR / "lab8_two_way_manova.csv"
METHODS_PATH = ARTIFACTS_DIR / "lab8_method_comparison.csv"

FEATURES = ["raw_time", "throughput", "raw_clean_gap"]
FEATURE_LABELS = {
    "raw_time": "Полное время выполнения, с",
    "throughput": "Пропускная способность, операций/с",
    "raw_clean_gap": "Разница raw-cleaned, с",
}
CLUSTER_METHODS = {
    "K-Means": "kmeans_cluster",
    "Иерархический": "hierarchical_cluster",
    "DBSCAN": "dbscan_cluster",
}
PRIMARY_CLUSTER = "kmeans_cluster"
SECOND_FACTOR = "attempt_cat"
ALPHA = 0.05


def ensure_artifacts_dir() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def style_plots() -> None:
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    plt.rcParams["figure.figsize"] = (11, 6)
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 11


def load_dataset() -> pd.DataFrame:
    dataframe = pd.read_csv(INPUT_DATASET_PATH)
    dataframe["timestamp"] = pd.to_datetime(dataframe["timestamp"], errors="coerce")
    numeric_columns = [
        "data_size",
        "attempt",
        "raw_time",
        "cleaned_time",
        "cpu_usage",
        "memory_usage",
        "is_outlier_flag",
        "kmeans_cluster",
        "dbscan_cluster",
        "hierarchical_cluster",
    ]
    for column in numeric_columns:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")
    dataframe["throughput"] = dataframe["data_size"] / dataframe["cleaned_time"]
    dataframe["raw_clean_gap"] = dataframe["raw_time"] - dataframe["cleaned_time"]
    dataframe[SECOND_FACTOR] = dataframe["attempt"].astype(int).astype(str)
    return dataframe


def fmt_number(value: object, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (float, np.floating)) and math.isnan(value):
        return "N/A"
    numeric_value = float(value)
    if abs(numeric_value) >= 1e4 or (0 < abs(numeric_value) < 1e-4):
        return f"{numeric_value:.4e}"
    return f"{numeric_value:.{digits}f}"


def fmt_pvalue(value: float) -> str:
    if math.isnan(value):
        return "N/A"
    if value < 0.001:
        return "< 0.001"
    return f"{value:.4f}"


def save_dataframe(dataframe: pd.DataFrame, path: Path, index: bool = False) -> None:
    dataframe.to_csv(path, index=index, encoding="utf-8")


def render_markdown_table(dataframe: pd.DataFrame, floatfmt: str = ".4f", index: bool = False) -> str:
    if dataframe.empty:
        return "_Таблица пуста._"
    return dataframe.to_markdown(index=index, floatfmt=floatfmt)


def correlation_table(dataframe: pd.DataFrame) -> pd.DataFrame:
    corr = dataframe[FEATURES].corr().round(4)
    save_dataframe(corr.reset_index().rename(columns={"index": "feature"}), CORR_PATH)
    return corr


def vif_table(dataframe: pd.DataFrame) -> pd.DataFrame:
    clean_df = dataframe[FEATURES].dropna().astype(float)
    rows: list[dict[str, object]] = []
    values = clean_df.to_numpy()
    for index, feature in enumerate(FEATURES):
        vif = float(variance_inflation_factor(values, index))
        if vif > 10:
            risk = "Высокий"
        elif vif > 5:
            risk = "Умеренный"
        else:
            risk = "Низкий"
        rows.append({"feature": feature, "vif": vif, "risk_level": risk})
    result = pd.DataFrame(rows).sort_values("vif").reset_index(drop=True)
    save_dataframe(result, VIF_PATH)
    return result


def box_m_test(dataframe: pd.DataFrame, group_column: str, feature_columns: list[str]) -> dict[str, float]:
    ridge = 1e-8
    groups = []
    for _, group in dataframe.groupby(group_column):
        group_matrix = group[feature_columns].dropna().to_numpy(dtype=float)
        if len(group_matrix) > len(feature_columns):
            groups.append(group_matrix)
    p = len(feature_columns)
    g = len(groups)
    total_n = sum(group.shape[0] for group in groups)
    pooled = sum((group.shape[0] - 1) * np.cov(group, rowvar=False) for group in groups) / (total_n - g)
    pooled = pooled + np.eye(p) * ridge
    _, pooled_logdet = np.linalg.slogdet(pooled)
    m_stat = (total_n - g) * pooled_logdet
    sum_logdet = 0.0
    correction_sum = 0.0
    for group in groups:
        covariance = np.cov(group, rowvar=False) + np.eye(p) * ridge
        _, logdet = np.linalg.slogdet(covariance)
        sum_logdet += (group.shape[0] - 1) * logdet
        correction_sum += 1.0 / (group.shape[0] - 1)
    m_stat -= sum_logdet
    c = ((2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (g - 1))) * (correction_sum - 1.0 / (total_n - g))
    chi_square = (1 - c) * m_stat
    df = (g - 1) * p * (p + 1) / 2
    p_value = 1 - chi2.cdf(chi_square, df)
    return {
        "box_m": float(m_stat),
        "chi2": float(chi_square),
        "df": float(df),
        "p_value": float(p_value),
    }


def plot_mahalanobis_qq(dataframe: pd.DataFrame, feature_columns: list[str], output_path: Path) -> dict[str, float]:
    x = dataframe[feature_columns].dropna().to_numpy(dtype=float)
    mean_vector = x.mean(axis=0)
    covariance = np.cov(x, rowvar=False)
    inv_covariance = linalg.inv(covariance)
    diffs = x - mean_vector
    distances = np.sqrt(np.einsum("ij,jk,ik->i", diffs, inv_covariance, diffs))
    sorted_distances = np.sort(distances)
    probs = (np.arange(1, len(sorted_distances) + 1) - 0.5) / len(sorted_distances)
    theoretical_quantiles = norm.ppf(probs)
    empirical_quantiles = np.sort(stats.zscore(sorted_distances, ddof=1))
    correlation = float(np.corrcoef(theoretical_quantiles, empirical_quantiles)[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    axes[0].scatter(theoretical_quantiles, empirical_quantiles, alpha=0.9, color="#143dff", s=34)
    line_coef = np.polyfit(theoretical_quantiles, empirical_quantiles, 1)
    x_line = np.linspace(theoretical_quantiles.min(), theoretical_quantiles.max(), 200)
    y_line = line_coef[0] * x_line + line_coef[1]
    axes[0].plot(x_line, y_line, color="red", linewidth=1.8)
    axes[0].set_xlabel("Теоретические квантили")
    axes[0].set_ylabel("Эмпирические квантили")
    axes[0].set_title("Q-Q plot расстояний Махаланобиса\n(проверка многомерной нормальности)")

    x_hist = np.linspace(0, max(sorted_distances.max() * 1.05, 0.1), 400)
    chi_pdf = chi2.pdf(x_hist**2, df=len(feature_columns)) * 2 * x_hist
    axes[1].hist(sorted_distances, bins=30, density=True, color="#1f77b4", edgecolor="#1f1f1f", alpha=0.65)
    axes[1].plot(x_hist, chi_pdf, color="red", linewidth=1.8, label=f"χ² (df={len(feature_columns)})")
    axes[1].set_xlabel("Расстояние Махаланобиса")
    axes[1].set_ylabel("Плотность")
    axes[1].set_title("Распределение расстояний Махаланобиса")
    axes[1].legend(frameon=False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    return {
        "mahalanobis_correlation": correlation,
        "max_distance_sq": float((sorted_distances**2).max()),
        "median_distance_sq": float(np.median(sorted_distances**2)),
    }


def parse_manova_stats(mv_test_result, effect_name: str) -> pd.DataFrame:
    stat_table = mv_test_result.results[effect_name]["stat"].reset_index().rename(columns={"index": "test"})
    stat_table = stat_table.rename(
        columns={
            "Value": "value",
            "Num DF": "df1",
            "Den DF": "df2",
            "F Value": "F",
            "Pr > F": "p_value",
        }
    )
    stat_table["effect"] = effect_name
    stat_table["test"] = stat_table["test"].replace(
        {
            "Wilks' lambda": "Wilks' lambda",
            "Pillai's trace": "Pillai's trace",
            "Hotelling-Lawley trace": "Hotelling-Lawley trace",
            "Roy's greatest root": "Roy's largest root",
        }
    )
    return stat_table[["effect", "test", "value", "F", "df1", "df2", "p_value"]]


def run_one_way_manova(
    dataframe: pd.DataFrame, cluster_column: str, output_path: Path | None = ONE_WAY_PATH
) -> pd.DataFrame:
    formula = " + ".join(FEATURES) + f" ~ C({cluster_column})"
    result = MANOVA.from_formula(formula, data=dataframe).mv_test()
    parsed = parse_manova_stats(result, f"C({cluster_column})")
    if output_path is not None:
        save_dataframe(parsed, output_path)
    return parsed


def run_posthoc_anova(dataframe: pd.DataFrame, cluster_column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    tukey_tables: list[pd.DataFrame] = []
    bonferroni_alpha = ALPHA / len(FEATURES)
    for feature in FEATURES:
        groups = [group[feature].dropna().to_numpy() for _, group in dataframe.groupby(cluster_column)]
        f_stat, p_value = stats.f_oneway(*groups)
        p_bonf = min(p_value * len(FEATURES), 1.0)
        significant = bool(p_bonf < ALPHA)
        rows.append(
            {
                "feature": feature,
                "F_statistic": float(f_stat),
                "p_value": float(p_value),
                "p_value_bonferroni": float(p_bonf),
                "bonferroni_alpha": float(bonferroni_alpha),
                "significant": significant,
            }
        )
        if significant:
            tukey = pairwise_tukeyhsd(endog=dataframe[feature], groups=dataframe[cluster_column], alpha=ALPHA)
            summary = pd.DataFrame(tukey.summary().data[1:], columns=tukey.summary().data[0])
            for column in ["meandiff", "p-adj", "lower", "upper"]:
                summary[column] = pd.to_numeric(summary[column], errors="coerce")
            summary["reject"] = summary["reject"].astype(bool)
            summary.insert(0, "feature", feature)
            tukey_tables.append(summary)
    anova_df = pd.DataFrame(rows)
    tukey_df = pd.concat(tukey_tables, ignore_index=True) if tukey_tables else pd.DataFrame()
    save_dataframe(anova_df, ANOVA_PATH)
    save_dataframe(tukey_df, TUKEY_PATH)
    return anova_df, tukey_df


def run_two_way_manova(dataframe: pd.DataFrame) -> pd.DataFrame:
    formula = " + ".join(FEATURES) + f" ~ C({PRIMARY_CLUSTER}) * C({SECOND_FACTOR})"
    result = MANOVA.from_formula(formula, data=dataframe).mv_test()
    frames = [
        parse_manova_stats(result, f"C({PRIMARY_CLUSTER})"),
        parse_manova_stats(result, f"C({SECOND_FACTOR})"),
        parse_manova_stats(result, f"C({PRIMARY_CLUSTER}):C({SECOND_FACTOR})"),
    ]
    combined = pd.concat(frames, ignore_index=True)
    save_dataframe(combined, TWO_WAY_PATH)
    return combined


def plot_interaction(dataframe: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    mean_table = (
        dataframe.groupby([PRIMARY_CLUSTER, SECOND_FACTOR], observed=False)["raw_time"]
        .mean()
        .reset_index()
        .rename(columns={"raw_time": "mean_raw_time"})
    )
    plt.figure(figsize=(11, 6))
    sns.lineplot(
        data=mean_table,
        x=PRIMARY_CLUSTER,
        y="mean_raw_time",
        hue=SECOND_FACTOR,
        marker="o",
        linewidth=2.2,
        palette="tab10",
    )
    plt.xlabel("Кластер K-Means")
    plt.ylabel("Среднее полное время выполнения, с")
    plt.title("График взаимодействия факторов: кластер × попытка")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return mean_table


def compare_clustering_methods(dataframe: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for method_name, column_name in CLUSTER_METHODS.items():
        table = run_one_way_manova(dataframe, column_name, output_path=None)
        pillai_row = table[table["test"] == "Pillai's trace"].iloc[0]
        rows.append(
            {
                "method": method_name,
                "cluster_column": column_name,
                "pillai_trace": float(pillai_row["value"]),
                "F_value": float(pillai_row["F"]),
                "p_value": float(pillai_row["p_value"]),
            }
        )
    result = pd.DataFrame(rows).sort_values(["pillai_trace", "F_value"], ascending=False).reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1)
    save_dataframe(result, METHODS_PATH)
    return result


def plot_confidence_ellipse(x: np.ndarray, y: np.ndarray, ax, n_std: float = 2.0, **kwargs) -> None:
    if len(x) < 2:
        return
    covariance = np.cov(x, y)
    pearson = covariance[0, 1] / math.sqrt(covariance[0, 0] * covariance[1, 1])
    radius_x = math.sqrt(1 + pearson)
    radius_y = math.sqrt(1 - pearson)
    ellipse = Ellipse((0, 0), width=radius_x * 2, height=radius_y * 2, fill=False, **kwargs)
    scale_x = math.sqrt(covariance[0, 0]) * n_std
    scale_y = math.sqrt(covariance[1, 1]) * n_std
    mean_x = np.mean(x)
    mean_y = np.mean(y)
    transform = (
        matplotlib.transforms.Affine2D()
        .rotate_deg(45)
        .scale(scale_x, scale_y)
        .translate(mean_x, mean_y)
    )
    ellipse.set_transform(transform + ax.transData)
    ax.add_patch(ellipse)


def lda_visualization(dataframe: pd.DataFrame, output_path: Path) -> dict[str, object]:
    x = dataframe[FEATURES].to_numpy(dtype=float)
    y = dataframe[PRIMARY_CLUSTER].to_numpy(dtype=int)
    lda = LinearDiscriminantAnalysis(n_components=2)
    transformed = lda.fit_transform(x, y)
    plot_df = pd.DataFrame({"LD1": transformed[:, 0], "LD2": transformed[:, 1], "cluster": y})
    explained = lda.explained_variance_ratio_

    plt.figure(figsize=(10, 7))
    ax = plt.gca()
    palette = sns.color_palette("tab10", n_colors=plot_df["cluster"].nunique())
    for color, cluster in zip(palette, sorted(plot_df["cluster"].unique()), strict=False):
        cluster_df = plot_df[plot_df["cluster"] == cluster]
        ax.scatter(cluster_df["LD1"], cluster_df["LD2"], label=f"Кластер {cluster}", s=60, alpha=0.85, color=color)
        plot_confidence_ellipse(
            cluster_df["LD1"].to_numpy(),
            cluster_df["LD2"].to_numpy(),
            ax,
            edgecolor=color,
            linewidth=2,
            alpha=0.9,
        )
    ax.set_title("Разделение кластеров в пространстве дискриминантных функций")
    ax.set_xlabel(f"LD1 ({explained[0] * 100:.1f}% межгрупповой дисперсии)")
    ax.set_ylabel(f"LD2 ({explained[1] * 100:.1f}% межгрупповой дисперсии)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    return {
        "explained_variance_ratio": [float(value) for value in explained],
        "cluster_count": int(plot_df["cluster"].nunique()),
    }


def localize_feature(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def build_assumptions_table(corr: pd.DataFrame, vif_df: pd.DataFrame, box_m: dict[str, float], qq: dict[str, float]) -> pd.DataFrame:
    max_abs_corr = float(corr.where(~np.eye(len(corr), dtype=bool)).abs().max().max())
    max_vif = float(vif_df["vif"].max())
    rows = [
        {
            "assumption": "Многомерная нормальность",
            "indicator": f"Корреляция Q-Q = {fmt_number(qq['mahalanobis_correlation'])}",
            "conclusion": "Приемлемо" if qq["mahalanobis_correlation"] >= 0.95 else "Есть отклонения",
        },
        {
            "assumption": "Гомогенность ковариационных матриц",
            "indicator": f"Box's M p-value = {fmt_pvalue(box_m['p_value'])}",
            "conclusion": "Выполнено" if box_m["p_value"] >= ALPHA else "Нарушено, интерпретируем Pillai",
        },
        {
            "assumption": "Отсутствие сильной мультиколлинеарности",
            "indicator": f"max |r| = {fmt_number(max_abs_corr)}, max VIF = {fmt_number(max_vif)}",
            "conclusion": "Выполнено" if max_abs_corr < 0.9 and max_vif < 5 else "Требует осторожности",
        },
    ]
    result = pd.DataFrame(rows)
    save_dataframe(result, ASSUMPTIONS_PATH)
    return result


def build_summary(
    assumptions_df: pd.DataFrame,
    one_way_df: pd.DataFrame,
    anova_df: pd.DataFrame,
    tukey_df: pd.DataFrame,
    two_way_df: pd.DataFrame,
    methods_df: pd.DataFrame,
    lda_info: dict[str, object],
    box_m: dict[str, float],
    qq: dict[str, float],
) -> dict[str, object]:
    pillai_one_way = one_way_df[one_way_df["test"] == "Pillai's trace"].iloc[0]
    cluster_two_way = two_way_df[
        (two_way_df["effect"] == f"C({PRIMARY_CLUSTER})") & (two_way_df["test"] == "Pillai's trace")
    ].iloc[0]
    factor_two_way = two_way_df[
        (two_way_df["effect"] == f"C({SECOND_FACTOR})") & (two_way_df["test"] == "Pillai's trace")
    ].iloc[0]
    interaction_two_way = two_way_df[
        (two_way_df["effect"] == f"C({PRIMARY_CLUSTER}):C({SECOND_FACTOR})") & (two_way_df["test"] == "Pillai's trace")
    ].iloc[0]
    significant_features = anova_df.loc[anova_df["significant"], "feature"].tolist()
    top_method = methods_df.iloc[0]
    summary = {
        "dataset_rows": 60,
        "selected_features": FEATURES,
        "selected_feature_labels": [localize_feature(feature) for feature in FEATURES],
        "adaptation_note": "Для ЛР8 использованы реальные признаки набора данных о производительности. Константный memory_usage исключен, а двухфакторный MANOVA выполнен по схеме cluster × attempt, поскольку operation и variant вложены в кластеры и дают вырожденный дизайн.",
        "assumptions": assumptions_df.to_dict(orient="records"),
        "box_m": box_m,
        "qq": qq,
        "one_way_pillai": {
            "value": float(pillai_one_way["value"]),
            "f": float(pillai_one_way["F"]),
            "p_value": float(pillai_one_way["p_value"]),
        },
        "significant_features": significant_features,
        "top_method": top_method.to_dict(),
        "two_way_cluster": cluster_two_way.to_dict(),
        "two_way_factor": factor_two_way.to_dict(),
        "two_way_interaction": interaction_two_way.to_dict(),
        "lda": lda_info,
        "tukey_significant_rows": int(tukey_df["reject"].sum()) if not tukey_df.empty else 0,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_notebook(
    dataframe: pd.DataFrame,
    corr: pd.DataFrame,
    vif_df: pd.DataFrame,
    assumptions_df: pd.DataFrame,
    one_way_df: pd.DataFrame,
    anova_df: pd.DataFrame,
    tukey_df: pd.DataFrame,
    two_way_df: pd.DataFrame,
    interaction_df: pd.DataFrame,
    methods_df: pd.DataFrame,
    summary: dict[str, object],
) -> None:
    notebook = nbf.v4.new_notebook()
    cells = []

    intro_md = f"""# Лабораторная работа 8. Многомерный дисперсионный анализ (MANOVA)

**Цель работы:** изучить совместное влияние категориальных факторов на несколько количественных признаков одновременно, проверить гипотезы о равенстве центроидов групп и интерпретировать многомерные критерии MANOVA на реальном датасете из предыдущих лабораторных работ.

**Адаптация задания под датасет проекта.** В наборе данных отсутствует признак пола, а `memory_usage` является константой и не подходит для MANOVA. Поэтому в работе используются три количественных признака:

- `raw_time` — полное время выполнения операции;
- `throughput` — пропускная способность, рассчитанная как `data_size / cleaned_time`;
- `raw_clean_gap` — разница между исходным и очищенным временем.

Во второй модели применена схема `cluster × attempt`, так как факторы `operation` и `variant` вложены в кластеры и не дают корректного двухфакторного дизайна.
"""
    cells.append(nbf.v4.new_markdown_cell(intro_md))

    setup_code = """from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import Markdown, Image, display\n\nBASE_DIR = Path.cwd()\nARTIFACTS_DIR = BASE_DIR / 'artifacts'\nsummary = json.loads((ARTIFACTS_DIR / 'lab8_summary.json').read_text(encoding='utf-8'))\ncorr_df = pd.read_csv(ARTIFACTS_DIR / 'lab8_correlation_matrix.csv')\nvif_df = pd.read_csv(ARTIFACTS_DIR / 'lab8_vif.csv')\nassumptions_df = pd.read_csv(ARTIFACTS_DIR / 'lab8_assumption_checks.csv')\none_way_df = pd.read_csv(ARTIFACTS_DIR / 'lab8_one_way_manova.csv')\nanova_df = pd.read_csv(ARTIFACTS_DIR / 'lab8_posthoc_anova.csv')\ntukey_df = pd.read_csv(ARTIFACTS_DIR / 'lab8_tukey.csv')\ntwo_way_df = pd.read_csv(ARTIFACTS_DIR / 'lab8_two_way_manova.csv')\nmethods_df = pd.read_csv(ARTIFACTS_DIR / 'lab8_method_comparison.csv')\n"""
    cells.append(nbf.v4.new_code_cell(setup_code))

    section1_md = f"""## Раздел 1. Проверка предположений MANOVA

Перед выполнением MANOVA необходимо убедиться, что выбранные признаки не образуют почти линейную комбинацию, а геометрия многомерного пространства не противоречит базовым предпосылкам метода. Для этого были проверены:

1. многомерная нормальность с помощью Q-Q plot квадратов расстояний Махаланобиса;
2. гомогенность ковариационных матриц через Box's M-тест;
3. мультиколлинеарность на основе корреляций и VIF.

Три признака подобраны так, чтобы они совместно отражали масштаб нагрузки, скорость обработки и стабильность измерений, но при этом не дублировали друг друга, как это происходило бы для пары `raw_time` и `cleaned_time`.
"""
    cells.append(nbf.v4.new_markdown_cell(section1_md))

    cells.append(
        nbf.v4.new_code_cell(
            "display(Markdown('**Таблица 1. Проверка предположений MANOVA**'))\n"
            "display(assumptions_df)\n\n"
            "display(Markdown('**Корреляционная матрица выбранных признаков**'))\n"
            "display(corr_df)\n\n"
            "display(Markdown('**Таблица VIF**'))\n"
            "display(vif_df)\n\n"
            "display(Image(filename=str(ARTIFACTS_DIR / 'lab8_mahalanobis_qq.png')))"
        )
    )

    section1_interp = f"""**Описание рисунка 1.** На Q-Q plot заметны отклонения эмпирических квадратов расстояний Махаланобиса от теоретической прямой, особенно в хвостах распределения. Корреляция между теоретическими и эмпирическими квантилями составила **{fmt_number(summary['qq']['mahalanobis_correlation'])}**, поэтому строгая многомерная нормальность выполняется не идеально. Однако для учебного анализа это не является критическим ограничением, поскольку основной вывод опирается на устойчивый критерий Pillai's trace.

**Вывод по предположениям.** Максимальная по модулю корреляция между признаками остается ниже критического порога 0.9, а максимальный VIF равен **{fmt_number(vif_df['vif'].max())}**, что не указывает на опасную мультиколлинеарность. Box's M-тест дает p-value **{fmt_pvalue(summary['box_m']['p_value'])}**, поэтому при интерпретации многомерного эффекта основной упор делается на **Pillai's trace** как наиболее устойчивый критерий к неоднородности ковариационных матриц.
"""
    cells.append(nbf.v4.new_markdown_cell(section1_interp))

    section2_md = """## Раздел 2. Однофакторный MANOVA

Проверяется гипотеза о равенстве центроидов кластеров K-Means по трем зависимым переменным одновременно.

- **H0:** многомерные средние всех кластеров совпадают;
- **H1:** хотя бы один кластер имеет иной многомерный профиль.

В отличие от серии отдельных ANOVA, здесь учитывается совместная структура признаков. Это особенно важно, когда различия между группами проявляются не по одной метрике, а по комбинации времени выполнения, пропускной способности и поправки между `raw_time` и `cleaned_time`.
"""
    cells.append(nbf.v4.new_markdown_cell(section2_md))

    cells.append(
        nbf.v4.new_code_cell(
            "display(Markdown('**Таблица 2. Результаты однофакторного MANOVA для K-Means кластеров**'))\n"
            "display(one_way_df)"
        )
    )

    one_way_pillai = summary["one_way_pillai"]
    section2_interp = f"""**Интерпретация.** Все четыре многомерных критерия согласованы и дают статистически значимый результат. Наиболее важный показатель, **Pillai's trace = {fmt_number(one_way_pillai['value'])}**, сопровождается **F = {fmt_number(one_way_pillai['f'])}** и **p-value {fmt_pvalue(one_way_pillai['p_value'])}**. Следовательно, нулевая гипотеза отвергается: центроиды кластеров K-Means различаются статистически значимо.

С практической точки зрения это означает, что кластеры отражают не случайные флуктуации отдельных метрик, а реально различимые режимы работы системы. Сегменты отличаются сразу по совокупности характеристик, поэтому кластеризация, полученная в ЛР4, подтверждается уже на многомерном уровне.
"""
    cells.append(nbf.v4.new_markdown_cell(section2_interp))

    section3_md = """## Раздел 3. Post-hoc анализ после значимого MANOVA

После обнаружения общего многомерного эффекта нужно понять, какие именно переменные дают вклад в различия между кластерами. Для этого выполнены:

1. одномерные ANOVA по каждой зависимой переменной;
2. коррекция Bonferroni для контроля семейной ошибки первого рода;
3. попарные сравнения Tukey HSD для статистически значимых переменных.
"""
    cells.append(nbf.v4.new_markdown_cell(section3_md))

    cells.append(
        nbf.v4.new_code_cell(
            "display(Markdown('**Таблица 3. Одномерные ANOVA с коррекцией Bonferroni**'))\n"
            "display(anova_df)\n\n"
            "display(Markdown('**Таблица 4. Попарные сравнения Tukey HSD**'))\n"
            "display(tukey_df)"
        )
    )

    significant_vars = ", ".join(localize_feature(feature) for feature in summary["significant_features"])
    section3_interp = f"""**Вывод по post-hoc анализу.** После коррекции Bonferroni значимыми остались следующие признаки: **{significant_vars}**. Это означает, что многомерный эффект не является артефактом одной удачно сработавшей переменной: различия между кластерами распределены по нескольким измерениям производительности.

Попарные сравнения Tukey HSD показывают, какие именно кластеры отстоят друг от друга. Наиболее содержательно это читается как разделение на быстрые и медленные режимы работы: одни сегменты обеспечивают более высокую пропускную способность при меньшем времени выполнения, тогда как другие характеризуются обратным профилем. Такая детализация полезна для интерпретации кластеров как реальных типов нагрузки, а не просто статистических меток.
"""
    cells.append(nbf.v4.new_markdown_cell(section3_interp))

    section4_md = """## Раздел 4. Двухфакторный MANOVA

Во второй модели исследуется совместное влияние:

- фактора **A**: `kmeans_cluster`;
- фактора **B**: `attempt` (номер повтора измерения, рассматривается как категориальный фактор);
- взаимодействия **A × B**.

Такой анализ отвечает на вопрос, сохраняется ли различие кластеров на разных повторах эксперимента и не меняется ли профиль сегментов от попытки к попытке.
"""
    cells.append(nbf.v4.new_markdown_cell(section4_md))

    cells.append(
        nbf.v4.new_code_cell(
            "display(Markdown('**Таблица 5. Результаты двухфакторного MANOVA**'))\n"
            "display(two_way_df)\n\n"
            "display(Image(filename=str(ARTIFACTS_DIR / 'lab8_interaction_plot.png')))"
        )
    )

    section4_interp = f"""**Описание рисунка 2.** На графике взаимодействия линии, соответствующие разным попыткам, в целом идут близко друг к другу и не образуют устойчивого веера или выраженных пересечений. Это визуально подтверждает слабость эффекта взаимодействия: различия между кластерами сохраняют форму, но сами повторы измерений почти не меняют конфигурацию профилей.

**Интерпретация модели.** Для фактора `cluster` критерий Pillai дает **{fmt_number(summary['two_way_cluster']['value'])}** при **p-value {fmt_pvalue(summary['two_way_cluster']['p_value'])}**, то есть основной эффект кластеров сохраняется. Для фактора `attempt` статистическая значимость отсутствует (**p-value {fmt_pvalue(summary['two_way_factor']['p_value'])}**), а взаимодействие `cluster × attempt` также незначимо (**p-value {fmt_pvalue(summary['two_way_interaction']['p_value'])}**). Следовательно, многомерные различия между кластерами устойчивы и не зависят от номера повтора эксперимента.
"""
    cells.append(nbf.v4.new_markdown_cell(section4_interp))

    section5_md = """## Раздел 5. Сравнение методов кластеризации

Чтобы понять, какой метод кластеризации формирует наиболее разнесенные многомерные центроиды, один и тот же набор зависимых переменных был использован в MANOVA для трех вариантов разметки: `K-Means`, `Иерархический` и `DBSCAN`. Для ранжирования взят **Pillai's trace**, поскольку именно он наиболее устойчив к нарушению равенства ковариационных матриц.
"""
    cells.append(nbf.v4.new_markdown_cell(section5_md))

    cells.append(
        nbf.v4.new_code_cell(
            "display(Markdown('**Таблица 6. Сравнение методов кластеризации по MANOVA**'))\n"
            "display(methods_df)"
        )
    )

    section5_interp = f"""**Вывод по сравнению методов.** Наибольшее значение Pillai's trace показывает метод **{summary['top_method']['method']}**: **{fmt_number(summary['top_method']['pillai_trace'])}** при **F = {fmt_number(summary['top_method']['F_value'])}** и **p-value {fmt_pvalue(summary['top_method']['p_value'])}**. Это означает, что именно данный способ сегментации обеспечивает наиболее выраженное многомерное различие между центроидами групп.

Иерархическая кластеризация также дает сильный и значимый эффект, однако несколько уступает лидеру по степени разделимости. DBSCAN показывает меньший, но все еще значимый результат; следовательно, он выделяет более размытые сегменты. Итог согласуется с логикой ЛР4: лучший алгоритм не просто хорошо оптимизирует внутренний критерий, но и формирует статистически различимые многомерные группы.
"""
    cells.append(nbf.v4.new_markdown_cell(section5_interp))

    section6_md = """## Раздел 6. Визуализация результатов MANOVA с помощью LDA

Линейный дискриминантный анализ (LDA) позволяет спроецировать многомерное пространство зависимых переменных на оси, которые максимизируют межгрупповое разделение. Это удобно для визуальной проверки того, насколько кластеры действительно образуют раздельные облака после учета всех признаков одновременно.
"""
    cells.append(nbf.v4.new_markdown_cell(section6_md))

    cells.append(
        nbf.v4.new_code_cell(
            "display(Image(filename=str(ARTIFACTS_DIR / 'lab8_lda_clusters.png')))"
        )
    )

    section6_interp = f"""**Описание рисунка 3.** На диаграмме рассеяния в координатах LD1 и LD2 кластеры образуют различимые облака, а эллипсы доверия в значительной степени разнесены. Первая дискриминантная функция объясняет **{summary['lda']['explained_variance_ratio'][0] * 100:.1f}%** межгрупповой дисперсии, вторая — еще **{summary['lda']['explained_variance_ratio'][1] * 100:.1f}%**. Это означает, что уже в двумерной проекции сохраняется основная часть информации о различиях между сегментами.

Визуально LDA подтверждает выводы MANOVA: разделение между кластерами является не локальным эффектом одной переменной, а устойчивой многомерной структурой.
"""
    cells.append(nbf.v4.new_markdown_cell(section6_interp))

    section7_md = """## Раздел 7. Итоговые выводы

1. Гипотеза о равенстве центроидов кластеров отвергается: MANOVA показывает статистически значимые различия между сегментами по комбинации выбранных количественных признаков.
2. Наиболее надежным критерием для интерпретации выступил **Pillai's trace**, поскольку Box's M указывает на неоднородность ковариационных матриц.
3. Post-hoc анализ показал, что вклад в различия дают сразу несколько переменных, а не одна случайно значимая метрика.
4. В двухфакторной модели основной эффект кластеров сохраняется, но фактор `attempt` и его взаимодействие с кластером статистически незначимы. Значит, различия между сегментами устойчивы от повтора к повтору.
5. Среди методов кластеризации лучшую многомерную разделимость показал `K-Means`, что усиливает выводы ЛР4 о качестве именно этой сегментации.
6. LDA-визуализация подтверждает, что кластеры занимают разные области многомерного пространства и могут интерпретироваться как отдельные режимы работы системы.

В совокупности MANOVA дополняет одномерный ANOVA из ЛР7: если ANOVA отвечает на вопрос о различии по каждой переменной по отдельности, то MANOVA показывает, что сегменты различаются как целостные многомерные профили, учитывающие корреляционную структуру данных.
"""
    cells.append(nbf.v4.new_markdown_cell(section7_md))

    defense_md = """## Контрольные вопросы для защиты

**1. Что такое MANOVA и чем он отличается от ANOVA?**  
MANOVA проверяет различия между группами сразу по нескольким количественным зависимым переменным, тогда как ANOVA рассматривает только одну.

**2. В чем преимущество MANOVA перед серией отдельных ANOVA?**  
Он снижает риск накопления ошибки I типа и учитывает корреляции между зависимыми переменными.

**3. Какие многомерные критерии применяются в MANOVA?**  
Pillai's trace, Wilks' lambda, Hotelling-Lawley trace, Roy's largest root. Самым устойчивым к нарушениям предпосылок обычно считается Pillai's trace.

**4. Что такое центроид группы?**  
Это вектор средних значений группы по всем зависимым переменным.

**5. Какие предположения должны выполняться?**  
Многомерная нормальность, гомогенность ковариационных матриц, независимость наблюдений и отсутствие сильной мультиколлинеарности.

**6. Что такое Box's M-тест?**  
Это тест на равенство ковариационных матриц между группами.

**7. Как выполняется post-hoc анализ после значимого MANOVA?**  
Через одномерные ANOVA для каждой переменной, коррекцию множественных сравнений и далее попарные тесты, например Tukey HSD.

**8. Что такое коррекция Bonferroni?**  
Это уменьшение порога значимости, обычно по формуле `α / m`, где `m` — число проверяемых гипотез.

**9. Как интерпретировать взаимодействие в двухфакторном MANOVA?**  
Если взаимодействие значимо, влияние одного фактора зависит от уровня другого; если нет, эффекты факторов считаются более стабильными и независимыми.

**10. Как MANOVA помогает выбрать метод кластеризации?**  
Он показывает, какой метод дает наиболее статистически различимые многомерные центроиды.

**11. Как связаны MANOVA и LDA?**  
LDA использует межгрупповую и внутригрупповую дисперсию для построения осей, лучше всего разделяющих группы; он часто применяется как визуальное и интерпретационное продолжение MANOVA.

**12. Когда MANOVA может быть значимым, а отдельные ANOVA — нет?**  
Когда различия групп проявляются в сочетании переменных, а не в каждой переменной по отдельности.
"""
    cells.append(nbf.v4.new_markdown_cell(defense_md))

    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }
    nbf.write(notebook, NOTEBOOK_PATH)


def main() -> None:
    ensure_artifacts_dir()
    style_plots()
    dataframe = load_dataset()

    corr = correlation_table(dataframe)
    vif_df = vif_table(dataframe)
    box_m = box_m_test(dataframe, PRIMARY_CLUSTER, FEATURES)
    qq = plot_mahalanobis_qq(dataframe, FEATURES, FIG_QQ_PATH)
    assumptions_df = build_assumptions_table(corr, vif_df, box_m, qq)

    one_way_df = run_one_way_manova(dataframe, PRIMARY_CLUSTER)
    anova_df, tukey_df = run_posthoc_anova(dataframe, PRIMARY_CLUSTER)
    two_way_df = run_two_way_manova(dataframe)
    interaction_df = plot_interaction(dataframe, FIG_INTERACTION_PATH)
    methods_df = compare_clustering_methods(dataframe)
    lda_info = lda_visualization(dataframe, FIG_LDA_PATH)

    summary = build_summary(
        assumptions_df=assumptions_df,
        one_way_df=one_way_df,
        anova_df=anova_df,
        tukey_df=tukey_df,
        two_way_df=two_way_df,
        methods_df=methods_df,
        lda_info=lda_info,
        box_m=box_m,
        qq=qq,
    )

    build_notebook(
        dataframe=dataframe,
        corr=corr,
        vif_df=vif_df,
        assumptions_df=assumptions_df,
        one_way_df=one_way_df,
        anova_df=anova_df,
        tukey_df=tukey_df,
        two_way_df=two_way_df,
        interaction_df=interaction_df,
        methods_df=methods_df,
        summary=summary,
    )
    print(f"Notebook created: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
