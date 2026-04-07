from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/fontcache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr
from statsmodels.stats.outliers_influence import variance_inflation_factor


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DOCS_DIR = BASE_DIR / "docs"
INPUT_DATASET_PATH = ARTIFACTS_DIR / "performance_with_clusters.csv"

REPORT_PATH = ARTIFACTS_DIR / "lab5_report.md"
SUBMISSION_REPORT_PATH = DOCS_DIR / "lab5_report_submission.md"
SUMMARY_PATH = ARTIFACTS_DIR / "lab5_summary.json"

NUMERIC_FEATURES = [
    "data_size",
    "attempt",
    "raw_time",
    "cleaned_time",
    "cpu_usage",
    "memory_usage",
    "is_outlier_flag",
]
CLUSTER_COLUMNS = {
    "kmeans": "kmeans_cluster",
    "dbscan": "dbscan_cluster",
    "hierarchical": "hierarchical_cluster",
}
ALPHA = 0.05


def ensure_directories() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)


def style_plots() -> None:
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    plt.rcParams["figure.figsize"] = (11, 8)
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 11


def load_dataset() -> pd.DataFrame:
    dataframe = pd.read_csv(INPUT_DATASET_PATH)
    dataframe["timestamp"] = pd.to_datetime(dataframe["timestamp"], errors="coerce")
    for column in NUMERIC_FEATURES + list(CLUSTER_COLUMNS.values()):
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")
    return dataframe


def select_analysis_features(dataframe: pd.DataFrame) -> tuple[list[str], list[str]]:
    zero_variance: list[str] = []
    active_features: list[str] = []
    for column in NUMERIC_FEATURES:
        if dataframe[column].nunique(dropna=True) <= 1:
            zero_variance.append(column)
        else:
            active_features.append(column)
    return active_features, zero_variance


def save_dataframe(dataframe: pd.DataFrame, path: Path, index: bool = True) -> None:
    dataframe.to_csv(path, index=index, encoding="utf-8")


def render_markdown_table(dataframe: pd.DataFrame, index: bool = False, floatfmt: str = ".4f") -> str:
    if dataframe.empty:
        return "_Таблица пуста._"
    return dataframe.to_markdown(index=index, floatfmt=floatfmt)


def correlation_and_pvalues(dataframe: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    corr = dataframe[columns].corr(method="pearson")
    pvalues = pd.DataFrame(np.nan, index=columns, columns=columns)
    for i, col_i in enumerate(columns):
        for j, col_j in enumerate(columns):
            if i == j:
                pvalues.loc[col_i, col_j] = 0.0
            elif i < j:
                subset = dataframe[[col_i, col_j]].dropna()
                if len(subset) < 3 or subset[col_i].nunique() <= 1 or subset[col_j].nunique() <= 1:
                    pvalue = np.nan
                else:
                    _, pvalue = pearsonr(subset[col_i], subset[col_j])
                pvalues.loc[col_i, col_j] = pvalue
                pvalues.loc[col_j, col_i] = pvalue
    return corr, pvalues


def build_significant_matrix(corr: pd.DataFrame, pvalues: pd.DataFrame, alpha: float) -> pd.DataFrame:
    result = corr.where(pvalues < alpha)
    for column in result.columns:
        result.loc[column, column] = 1.0
    return result


def extract_pairs(
    corr: pd.DataFrame,
    pvalues: pd.DataFrame | None = None,
    alpha: float | None = None,
    min_abs_corr: float | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, float | str | bool]] = []
    columns = list(corr.columns)
    for idx, left in enumerate(columns):
        for right in columns[idx + 1 :]:
            corr_value = float(corr.loc[left, right])
            if math.isnan(corr_value):
                continue
            pvalue = float(pvalues.loc[left, right]) if pvalues is not None else np.nan
            is_significant = bool(pvalue < alpha) if alpha is not None and not math.isnan(pvalue) else False
            if min_abs_corr is not None and abs(corr_value) < min_abs_corr:
                continue
            if alpha is not None and not is_significant:
                continue
            rows.append(
                {
                    "feature_1": left,
                    "feature_2": right,
                    "correlation": corr_value,
                    "abs_correlation": abs(corr_value),
                    "p_value": pvalue,
                    "significant": is_significant,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["feature_1", "feature_2", "correlation", "abs_correlation", "p_value", "significant"]
        )
    return pd.DataFrame(rows).sort_values(["abs_correlation", "p_value"], ascending=[False, True]).reset_index(drop=True)


def plot_heatmap(
    matrix: pd.DataFrame,
    output_path: Path,
    title: str,
    annotate: bool = True,
    mask_upper: bool = True,
    cmap: str = "coolwarm",
    center: float | None = 0.0,
    fmt: str = ".2f",
) -> None:
    plt.figure(figsize=(11, 8))
    mask = None
    if mask_upper:
        mask = np.triu(np.ones_like(matrix, dtype=bool))
    sns.heatmap(
        matrix,
        mask=mask,
        cmap=cmap,
        annot=annotate,
        fmt=fmt,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.8},
        vmin=-1 if center == 0.0 else None,
        vmax=1 if center == 0.0 else None,
        center=center,
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def compute_spearman(dataframe: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return dataframe[columns].corr(method="spearman")


def compute_vif(dataframe: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    clean_df = dataframe[columns].dropna().astype(float)
    if clean_df.empty:
        return pd.DataFrame(columns=["feature", "vif", "risk_level"])
    rows: list[dict[str, float | str]] = []
    values = clean_df.to_numpy()
    for index, column in enumerate(columns):
        vif = float(variance_inflation_factor(values, index))
        if math.isinf(vif):
            risk_level = "critical"
        elif vif > 10:
            risk_level = "high"
        elif vif > 5:
            risk_level = "moderate"
        else:
            risk_level = "low"
        rows.append({"feature": column, "vif": vif, "risk_level": risk_level})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def top_cluster_pairs(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
    alpha: float,
    min_abs_corr: float = 0.5,
) -> pd.DataFrame:
    corr, pvalues = correlation_and_pvalues(dataframe, feature_columns)
    return extract_pairs(corr, pvalues, alpha=alpha, min_abs_corr=min_abs_corr)


def compute_cluster_analysis(
    dataframe: pd.DataFrame,
    method_name: str,
    cluster_column: str,
    feature_columns: list[str],
    global_corr: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    records: list[dict[str, object]] = []
    cluster_reports: list[dict[str, object]] = []
    cluster_labels = sorted(dataframe[cluster_column].dropna().unique().tolist())
    if method_name == "dbscan":
        cluster_labels = [label for label in cluster_labels if int(label) != -1]

    for label in cluster_labels:
        cluster_df = dataframe[dataframe[cluster_column] == label].copy()
        corr, pvalues = correlation_and_pvalues(cluster_df, feature_columns)
        significant_matrix = build_significant_matrix(corr, pvalues, ALPHA)
        pairs_df = extract_pairs(corr, pvalues, alpha=ALPHA, min_abs_corr=0.3)

        off_diag_mask = ~np.eye(len(feature_columns), dtype=bool)
        off_diag_values = corr.to_numpy()[off_diag_mask]
        mean_abs_corr = float(np.nanmean(np.abs(off_diag_values)))
        strong_pairs = int((np.abs(off_diag_values) >= 0.7).sum() / 2)
        moderate_pairs = int((((np.abs(off_diag_values) >= 0.3) & (np.abs(off_diag_values) < 0.7)).sum()) / 2)
        avg_abs_delta = float(np.nanmean(np.abs((corr - global_corr).to_numpy()[off_diag_mask])))

        corr_csv = ARTIFACTS_DIR / f"lab5_{method_name}_cluster_{label}_pearson.csv"
        save_dataframe(corr.round(6), corr_csv)
        significant_csv = ARTIFACTS_DIR / f"lab5_{method_name}_cluster_{label}_significant.csv"
        save_dataframe(significant_matrix.round(6), significant_csv)
        pairs_csv = ARTIFACTS_DIR / f"lab5_{method_name}_cluster_{label}_pairs.csv"
        save_dataframe(pairs_df.round(6), pairs_csv, index=False)

        heatmap_path = ARTIFACTS_DIR / f"lab5_{method_name}_cluster_{label}_heatmap.png"
        plot_heatmap(
            corr,
            heatmap_path,
            f"{method_name.upper()}: корреляции внутри кластера {label}",
        )

        top_pairs = pairs_df.head(3).to_dict("records")
        records.append(
            {
                "method": method_name,
                "cluster": int(label),
                "size": int(len(cluster_df)),
                "mean_abs_corr": mean_abs_corr,
                "strong_pairs": strong_pairs,
                "moderate_pairs": moderate_pairs,
                "avg_abs_delta_from_global": avg_abs_delta,
                "significant_pairs": int(len(pairs_df)),
            }
        )
        cluster_reports.append(
            {
                "method": method_name,
                "cluster": int(label),
                "size": int(len(cluster_df)),
                "corr": corr,
                "pvalues": pvalues,
                "pairs": pairs_df,
                "top_pairs": top_pairs,
                "heatmap_path": heatmap_path,
            }
        )

    comparison_df = pd.DataFrame(records).sort_values(["method", "cluster"]).reset_index(drop=True)
    comparison_path = ARTIFACTS_DIR / f"lab5_{method_name}_cluster_comparison.csv"
    save_dataframe(comparison_df.round(6), comparison_path, index=False)
    return comparison_df, cluster_reports


def plot_method_summary(method_summary: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    sns.barplot(data=method_summary, x="method", y="avg_mean_abs_corr", hue="method", legend=False)
    plt.title("Средняя абсолютная корреляция внутри кластеров по методам")
    plt.xlabel("Метод кластеризации")
    plt.ylabel("Средняя |r| внутри кластеров")
    plt.ylim(0, max(1.0, float(method_summary["avg_mean_abs_corr"].max()) + 0.1))
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def method_level_summary(comparison_frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for dataframe in comparison_frames:
        if dataframe.empty:
            continue
        method_name = str(dataframe["method"].iloc[0])
        rows.append(
            {
                "method": method_name,
                "cluster_count": int(dataframe["cluster"].nunique()),
                "avg_cluster_size": float(dataframe["size"].mean()),
                "avg_mean_abs_corr": float(dataframe["mean_abs_corr"].mean()),
                "std_mean_abs_corr": float(dataframe["mean_abs_corr"].std(ddof=0)),
                "avg_abs_delta_from_global": float(dataframe["avg_abs_delta_from_global"].mean()),
                "avg_significant_pairs": float(dataframe["significant_pairs"].mean()),
            }
        )
    result = pd.DataFrame(rows).sort_values("avg_mean_abs_corr").reset_index(drop=True)
    save_dataframe(result.round(6), ARTIFACTS_DIR / "lab5_method_summary.csv", index=False)
    return result


def describe_strength(value: float) -> str:
    abs_value = abs(value)
    if abs_value < 0.3:
        return "слабая"
    if abs_value < 0.7:
        return "умеренная"
    return "сильная"


def describe_direction(value: float) -> str:
    return "положительная" if value >= 0 else "отрицательная"


def format_pair_sentence(pair: dict[str, object]) -> str:
    correlation = float(pair["correlation"])
    strength = describe_strength(correlation)
    phrase = {
        ("слабая", "положительная"): "слабую положительную",
        ("умеренная", "положительная"): "умеренную положительную",
        ("сильная", "положительная"): "сильную положительную",
        ("слабая", "отрицательная"): "слабую отрицательную",
        ("умеренная", "отрицательная"): "умеренную отрицательную",
        ("сильная", "отрицательная"): "сильную отрицательную",
    }[(strength, describe_direction(correlation))]
    return (
        f"{pair['feature_1']} и {pair['feature_2']} имеют "
        f"{phrase} связь "
        f"(r={correlation:.3f}, p={float(pair['p_value']):.4f})"
    )


def pick_method_winner(summary_df: pd.DataFrame) -> str:
    ranked = summary_df.sort_values(["std_mean_abs_corr", "avg_abs_delta_from_global"], ascending=[True, True])
    return str(ranked.iloc[0]["method"])


def rel_path(from_path: Path, to_path: Path) -> str:
    return os.path.relpath(to_path.resolve(), start=from_path.resolve().parent)


def build_submission_report(
    output_path: Path,
    dataframe: pd.DataFrame,
    feature_columns: list[str],
    excluded_columns: list[str],
    pearson_corr: pd.DataFrame,
    spearman_corr: pd.DataFrame,
    pvalues: pd.DataFrame,
    significant_matrix: pd.DataFrame,
    significant_pairs: pd.DataFrame,
    vif_df: pd.DataFrame,
    kmeans_comparison: pd.DataFrame,
    dbscan_comparison: pd.DataFrame,
    hierarchical_comparison: pd.DataFrame,
    method_summary_df: pd.DataFrame,
    cluster_reports: dict[str, list[dict[str, object]]],
    diff_pairs: pd.DataFrame,
) -> str:
    pearson_path = rel_path(output_path, ARTIFACTS_DIR / "lab5_pearson_heatmap.png")
    spearman_path = rel_path(output_path, ARTIFACTS_DIR / "lab5_spearman_heatmap.png")
    significance_path = rel_path(output_path, ARTIFACTS_DIR / "lab5_significant_heatmap.png")
    summary_chart_path = rel_path(output_path, ARTIFACTS_DIR / "lab5_method_summary.png")

    top_global_pairs = significant_pairs.head(5)
    strong_vif = vif_df[vif_df["vif"] > 5].copy()
    method_winner = pick_method_winner(method_summary_df)
    noise_count = int((dataframe["dbscan_cluster"] == -1).sum())
    kmeans_clusters = [int(item["cluster"]) for item in cluster_reports["kmeans"]]
    dbscan_clusters = [int(item["cluster"]) for item in cluster_reports["dbscan"]]
    hierarchical_clusters = [int(item["cluster"]) for item in cluster_reports["hierarchical"]]

    if diff_pairs.empty:
        pearson_vs_spearman_text = (
            "Матрицы Пирсона и Спирмена почти совпадают: существенных расхождений не выявлено, "
            "следовательно, связи между признаками в основном линейны и не искажаются ранговым преобразованием."
        )
    else:
        first_diff = diff_pairs.iloc[0]
        pearson_vs_spearman_text = (
            "Между матрицами Пирсона и Спирмена есть заметные отличия. "
            f"Наибольшее расхождение наблюдается для пары {first_diff['feature_1']} и {first_diff['feature_2']}: "
            f"|r_pearson - r_spearman| = {float(first_diff['abs_diff']):.3f}. "
            "Это указывает на возможную нелинейность, влияние ранговой структуры или чувствительность Пирсона к выбросам."
        )

    vif_text = (
        "Проблема мультиколлинеарности отсутствует."
        if strong_vif.empty
        else "Обнаружена мультиколлинеарность. Наиболее проблемные признаки: "
        + ", ".join(f"{row.feature} (VIF={row.vif:.2f})" for row in strong_vif.itertuples())
        + "."
    )

    global_interpretation = (
        "Наиболее выраженные связи по всему датасету: "
        + "; ".join(format_pair_sentence(record) for record in top_global_pairs.head(3).to_dict("records"))
        + "."
    )

    top_significant_text = "; ".join(
        f"{row.feature_1}-{row.feature_2}: r={row.correlation:.3f}"
        for row in top_global_pairs.head(5).itertuples()
    )

    numeric_descriptions = {
        "data_size": "размер обрабатываемых данных. Показывает, с каким объемом информации работала система.",
        "attempt": "номер попытки запуска сценария.",
        "raw_time": "исходное время выполнения операции без дополнительной обработки.",
        "cleaned_time": "время выполнения после очистки данных и обработки выбросов.",
        "cpu_usage": "загрузка процессора во время выполнения операции.",
        "is_outlier_flag": "признак выброса: 1, если наблюдение считается выбросом, и 0, если нет.",
    }

    def add_cluster_figures(lines: list[str], items: list[dict[str, object]], method_label: str, start_num: int) -> int:
        figure_num = start_num
        for item in items:
            lines.append(f"Рисунок {figure_num}. {method_label}, кластер {item['cluster']}")
            lines.append("")
            lines.append(f"![{method_label} cluster {item['cluster']}]({rel_path(output_path, Path(item['heatmap_path']))})")
            lines.append("")
            figure_num += 1
        return figure_num

    def top_pair_summary(items: list[dict[str, object]]) -> list[str]:
        rows: list[str] = []
        for item in items:
            if item["top_pairs"]:
                pair = item["top_pairs"][0]
                rows.append(
                    f"Кластер {item['cluster']}: {pair['feature_1']}-{pair['feature_2']}: r={float(pair['correlation']):.3f}"
                )
        return rows

    report_lines = [
        "Московский государственный технический университет им. Н.Э. Баумана",
        "",
        "Факультет «Радиотехнический»",
        "",
        "Кафедра «Системы обработки информации и управления»",
        "",
        "",
        "",
        "",
        "",
        "",
        "Лабораторная работа №5",
        "",
        "Вариант №__",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "Выполнил:",
        "студент группы `ГРУППА`",
        "`ФИО`",
        "",
        "Цель работы: Изучить взаимосвязи между признаками внутри выделенных сегментов данных с помощью корреляционного анализа, научиться интерпретировать коэффициенты корреляции и выявлять мультиколлинеарность.",
        "",
        "Задание 1. Подготовка данных для анализа",
        f"Размер датасета: {len(dataframe)} строк, {len(dataframe.columns)} столбцов",
        f"Числовые признаки для анализа: {', '.join(feature_columns)}",
        "",
    ]

    for column in feature_columns:
        report_lines.append(f"{column} — {numeric_descriptions[column]}")
    report_lines.extend(
        [
            "",
            (
                "Признак `memory_usage` исключен из корреляционного анализа, так как в текущем датасете он константный и не дает информативных коэффициентов."
                if excluded_columns
                else "Все числовые признаки использованы в корреляционном анализе."
            ),
            "",
            "Данные загружены корректно, числовые признаки выделены, метки кластеров есть — база готова для анализа.",
            "",
            "Задание 2. Общая корреляционная матрица",
            "Были рассчитаны корреляционные матрицы Пирсона и Спирмена для числовых признаков.",
            "",
            "Таблица 1. Корреляционная матрица Пирсона",
            "",
            render_markdown_table(pearson_corr.round(4).reset_index().rename(columns={"index": "feature"}), index=False),
            "",
            "Матрица Спирмена использована для проверки монотонных зависимостей и сравнения с линейной корреляцией Пирсона.",
            pearson_vs_spearman_text,
            "",
            "Задание 3. Визуализация корреляций",
            "",
            "Рисунок 1. Тепловая карта корреляций Пирсона",
            "",
            f"![Тепловая карта Пирсона]({pearson_path})",
            "",
            "Рисунок 2. Тепловая карта корреляций Спирмена",
            "",
            f"![Тепловая карта Спирмена]({spearman_path})",
            "",
            "В целом по датасету самые сильные связи наблюдаются между `raw_time`, `cleaned_time` и `cpu_usage`. "
            "Признак `data_size` связан с временными метриками умеренно, а `attempt` заметнее проявляется через связь с `is_outlier_flag`.",
            "",
            "Задание 4. Анализ значимости корреляций",
            "Таблица 2. P-value для значимых корреляций (alpha=0.05)",
            "",
            render_markdown_table(top_global_pairs[["feature_1", "feature_2", "correlation", "p_value"]].round(4), index=False),
            "",
            "Матрица статистически значимых коэффициентов:",
            "",
            f"![Матрица значимых корреляций]({significance_path})",
            "",
            f"Вывод: наиболее связанные пары в целом по датасету: {top_significant_text}.",
            "",
            "Значимые p-value показывают, что ключевые связи между временными метриками, очищенным временем и загрузкой CPU статистически устойчивы.",
            "",
            "Задание 5. Проверка на мультиколлинеарность",
            "Таблица 3. Значения VIF для всех признаков",
            "",
            render_markdown_table(vif_df[["feature", "vif"]].round(4), index=False),
            "",
            (
                "Высокие VIF (>5): " + ", ".join(row.feature for row in strong_vif.itertuples())
                if not strong_vif.empty
                else "Высокие VIF (>5) не обнаружены."
            ),
            "",
            "Рекомендуемая стратегия: удалить один из сильно коррелирующих признаков, использовать PCA или регуляризацию.",
            "",
            vif_text,
            "",
            "Задание 6-7. Внутрикластерный корреляционный анализ. Интерпретация результатов",
            "Для K-Means",
            f"Кластеры: {kmeans_clusters}",
            f"Рисунки 3-{2 + len(kmeans_clusters)}: тепловые карты для каждого кластера K-Means",
            "",
        ]
    )

    next_figure = add_cluster_figures(report_lines, cluster_reports["kmeans"], "K-Means", 3)
    report_lines.extend(
        [
            "Для DBSCAN (исключая шум)",
            f"Кластеры (без шума): {dbscan_clusters}",
            f"Шумовых точек: {noise_count}",
            f"Рисунки {next_figure}-{next_figure + len(dbscan_clusters) - 1}: тепловые карты для каждого кластера DBSCAN",
            "",
        ]
    )
    next_figure = add_cluster_figures(report_lines, cluster_reports["dbscan"], "DBSCAN", next_figure)
    report_lines.extend(
        [
            "Для иерархической кластеризации",
            f"Кластеры: {hierarchical_clusters}",
            f"Рисунки {next_figure}-{next_figure + len(hierarchical_clusters) - 1}: тепловые карты для каждого кластера иерархической кластеризации",
            "",
        ]
    )
    add_cluster_figures(report_lines, cluster_reports["hierarchical"], "Иерархическая", next_figure)

    report_lines.extend(
        [
            "Описание:",
            *top_pair_summary(cluster_reports["kmeans"][:2]),
            "",
            "Выводы:",
            "Внутри кластеров картина меняется: в одних сегментах сильнее выражена связь времени с CPU, в других заметнее влияние размера данных или выбросов.",
            "Это значит, что общий корреляционный анализ скрывает важные различия между типами сценариев нагрузки.",
            "",
            "Задание 8. Сравнение методов кластеризации через призму корреляций",
            "K-Means",
        ]
    )
    for item in cluster_reports["kmeans"]:
        text = (
            "; ".join(
                f"{pair['feature_1']}-{pair['feature_2']}: r={float(pair['correlation']):.3f}"
                for pair in item["top_pairs"][:2]
            )
            if item["top_pairs"]
            else "выраженные значимые связи не обнаружены"
        )
        report_lines.append(f"Кластер {item['cluster']}: {text}")
    report_lines.extend(["", "DBSCAN (без шума)"])
    for item in cluster_reports["dbscan"]:
        text = (
            "; ".join(
                f"{pair['feature_1']}-{pair['feature_2']}: r={float(pair['correlation']):.3f}"
                for pair in item["top_pairs"][:2]
            )
            if item["top_pairs"]
            else "выраженные значимые связи не обнаружены"
        )
        report_lines.append(f"Кластер {item['cluster']}: {text}")
    report_lines.extend(["", "Иерархическая кластеризация"])
    for item in cluster_reports["hierarchical"]:
        text = (
            "; ".join(
                f"{pair['feature_1']}-{pair['feature_2']}: r={float(pair['correlation']):.3f}"
                for pair in item["top_pairs"][:2]
            )
            if item["top_pairs"]
            else "выраженные значимые связи не обнаружены"
        )
        report_lines.append(f"Кластер {item['cluster']}: {text}")

    report_lines.extend(
        [
            "",
            "Таблица 4. Сводные метрики однородности кластеров",
            "",
            render_markdown_table(method_summary_df.round(4), index=False),
            "",
            "График сравнения средних корреляций внутри кластеров по методам",
            "",
            f"![Сравнение методов]({summary_chart_path})",
            "",
            f"По сравнению методов: наиболее интерпретируемую и однородную структуру корреляций в текущем датасете показывает `{method_winner}`. "
            "K-Means и иерархическая кластеризация дают близкие результаты, а DBSCAN дополнительно помогает отделить шумовые наблюдения.",
            "",
            "Итоговые выводы",
            global_interpretation,
            "Мультиколлинеарность выражена прежде всего между `raw_time`, `cleaned_time` и `cpu_usage`, поэтому при построении моделей один из этих признаков лучше исключать или заменять компонентами PCA.",
            "Корреляционный анализ дополняет кластеризацию тем, что показывает внутреннюю структуру каждого сегмента и помогает выбирать отдельные правила мониторинга для разных типов нагрузки.",
            "",
            "Ответы на контрольные вопросы",
            "",
            "1. Пирсон оценивает линейную связь между количественными признаками, Спирмен — монотонную связь по рангам. Пирсон лучше использовать при близкой к нормальной форме распределения и линейной зависимости, Спирмен — при выбросах, нарушении нормальности и порядковых данных.",
            "2. P-value показывает вероятность наблюдать такую же или более сильную корреляцию при условии, что истинная корреляция равна нулю. Если `p < 0.05`, связь считают статистически значимой.",
            "3. Отрицательная корреляция означает, что при росте одного признака другой в среднем уменьшается.",
            "4. Корреляция не доказывает причинность, потому что связь может быть вызвана третьим фактором, совпадением или общей тенденцией во времени.",
            "5. Мультиколлинеарность — это сильная корреляция между объясняющими признаками. Она опасна нестабильностью коэффициентов моделей и затруднением интерпретации.",
            "6. Обычно высоким считают уровень `|r| >= 0.7`.",
            "7. Анализ внутри кластеров важен, потому что общая корреляция может скрывать разные зависимости в отдельных сегментах.",
            "8. Выбросы сильно влияют на коэффициент Пирсона, так как он чувствителен к экстремальным значениям и может искажать линейную связь.",
            "9. Да, корреляция может быть равна нулю при явной нелинейной зависимости, например при квадратичной зависимости `y = x^2` на симметричном интервале `[-a, a]`.",
            "10. Корреляционный анализ помогает выделять факторы, совместно влияющие на поведение клиентов или системных метрик, и строить сегментные стратегии воздействия и мониторинга.",
        ]
    )

    return "\n".join(report_lines)


def main() -> None:
    ensure_directories()
    style_plots()
    dataframe = load_dataset()
    feature_columns, excluded_columns = select_analysis_features(dataframe)

    pearson_corr, pvalues = correlation_and_pvalues(dataframe, feature_columns)
    spearman_corr = compute_spearman(dataframe, feature_columns)
    significant_matrix = build_significant_matrix(pearson_corr, pvalues, ALPHA)
    significant_pairs = extract_pairs(pearson_corr, pvalues, alpha=ALPHA, min_abs_corr=0.3)

    vif_df = compute_vif(dataframe, feature_columns)

    save_dataframe(pearson_corr.round(6), ARTIFACTS_DIR / "lab5_pearson_corr.csv")
    save_dataframe(spearman_corr.round(6), ARTIFACTS_DIR / "lab5_spearman_corr.csv")
    save_dataframe(pvalues.round(6), ARTIFACTS_DIR / "lab5_pearson_pvalues.csv")
    save_dataframe(significant_matrix.round(6), ARTIFACTS_DIR / "lab5_significant_pearson.csv")
    save_dataframe(significant_pairs.round(6), ARTIFACTS_DIR / "lab5_significant_pairs.csv", index=False)
    save_dataframe(vif_df.round(6), ARTIFACTS_DIR / "lab5_vif.csv", index=False)

    plot_heatmap(pearson_corr, ARTIFACTS_DIR / "lab5_pearson_heatmap.png", "Корреляционная матрица Пирсона")
    plot_heatmap(spearman_corr, ARTIFACTS_DIR / "lab5_spearman_heatmap.png", "Корреляционная матрица Спирмена")
    plot_heatmap(
        significant_matrix.fillna(0.0),
        ARTIFACTS_DIR / "lab5_significant_heatmap.png",
        "Статистически значимые корреляции Пирсона (α = 0.05)",
    )

    diff_matrix = (pearson_corr - spearman_corr).abs()
    diff_pairs = extract_pairs(diff_matrix, min_abs_corr=0.1).rename(columns={"correlation": "abs_diff"})
    save_dataframe(diff_pairs.round(6), ARTIFACTS_DIR / "lab5_pearson_vs_spearman_diff.csv", index=False)

    cluster_reports: dict[str, list[dict[str, object]]] = {}
    comparison_frames: list[pd.DataFrame] = []
    for method_name, cluster_column in CLUSTER_COLUMNS.items():
        comparison_df, report_items = compute_cluster_analysis(
            dataframe,
            method_name,
            cluster_column,
            feature_columns,
            pearson_corr,
        )
        comparison_frames.append(comparison_df)
        cluster_reports[method_name] = report_items

    kmeans_comparison, dbscan_comparison, hierarchical_comparison = comparison_frames
    method_summary_df = method_level_summary(comparison_frames)
    plot_method_summary(method_summary_df, ARTIFACTS_DIR / "lab5_method_summary.png")

    report_text = build_submission_report(
        output_path=REPORT_PATH,
        dataframe=dataframe,
        feature_columns=feature_columns,
        excluded_columns=excluded_columns,
        pearson_corr=pearson_corr,
        spearman_corr=spearman_corr,
        pvalues=pvalues,
        significant_matrix=significant_matrix,
        significant_pairs=significant_pairs,
        vif_df=vif_df,
        kmeans_comparison=kmeans_comparison,
        dbscan_comparison=dbscan_comparison,
        hierarchical_comparison=hierarchical_comparison,
        method_summary_df=method_summary_df,
        cluster_reports=cluster_reports,
        diff_pairs=diff_pairs,
    )
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    submission_report_text = build_submission_report(
        output_path=SUBMISSION_REPORT_PATH,
        dataframe=dataframe,
        feature_columns=feature_columns,
        excluded_columns=excluded_columns,
        pearson_corr=pearson_corr,
        spearman_corr=spearman_corr,
        pvalues=pvalues,
        significant_matrix=significant_matrix,
        significant_pairs=significant_pairs,
        vif_df=vif_df,
        kmeans_comparison=kmeans_comparison,
        dbscan_comparison=dbscan_comparison,
        hierarchical_comparison=hierarchical_comparison,
        method_summary_df=method_summary_df,
        cluster_reports=cluster_reports,
        diff_pairs=diff_pairs,
    )
    SUBMISSION_REPORT_PATH.write_text(submission_report_text, encoding="utf-8")

    summary = {
        "rows": int(len(dataframe)),
        "feature_columns": feature_columns,
        "excluded_zero_variance": excluded_columns,
        "significant_pair_count": int(len(significant_pairs)),
        "top_significant_pairs": significant_pairs.head(5).to_dict("records"),
        "high_vif_features": vif_df[vif_df["vif"] > 5].to_dict("records"),
        "method_winner": pick_method_winner(method_summary_df),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
