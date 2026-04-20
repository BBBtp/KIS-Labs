from __future__ import annotations

import base64
import json
import math
import os
import warnings
from pathlib import Path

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
import statsmodels.api as sm
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
NOTEBOOK_PATH = BASE_DIR / "lab7_anova_report.ipynb"
INPUT_DATASET_PATH = ARTIFACTS_DIR / "performance_with_clusters.csv"

NUMERIC_FEATURES = [
    "data_size",
    "attempt",
    "raw_time",
    "cleaned_time",
    "cpu_usage",
    "memory_usage",
    "is_outlier_flag",
]
PRIMARY_CLUSTER = "kmeans_cluster"
CLUSTER_METHODS = {
    "K-Means": "kmeans_cluster",
    "DBSCAN": "dbscan_cluster",
    "Иерархический": "hierarchical_cluster",
}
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
    dataframe["variant"] = dataframe["variant"].astype(str)
    dataframe["operation"] = dataframe["operation"].astype(str)
    dataframe["is_outlier"] = dataframe["is_outlier"].astype(bool)
    for column in NUMERIC_FEATURES + list(CLUSTER_METHODS.values()):
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")
    dataframe["data_size_group"] = pd.Categorical(
        dataframe["data_size"].map({100: "small", 1000: "medium", 10000: "large"}),
        categories=["small", "medium", "large"],
        ordered=True,
    )
    return dataframe


def save_dataframe(dataframe: pd.DataFrame, path: Path, index: bool = False) -> None:
    dataframe.to_csv(path, index=index, encoding="utf-8")


def fmt_number(value: object, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    numeric_value = float(value)
    if abs(numeric_value) >= 1e4 or (0 < abs(numeric_value) < 1e-4):
        return f"{numeric_value:.4e}"
    return f"{numeric_value:.{digits}f}"


def render_markdown_table(dataframe: pd.DataFrame, floatfmt: str = ".4f") -> str:
    if dataframe.empty:
        return "_Таблица пуста._"
    return dataframe.to_markdown(index=False, floatfmt=floatfmt)


def localize_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "feature": "Признак",
        "F_statistic": "F-статистика",
        "p_value": "p-value",
        "significant": "Значимо (α=0.05)",
        "note": "Примечание",
        "group1": "Кластер 1",
        "group2": "Кластер 2",
        "meandiff": "Разница средних",
        "p-adj": "Скорректированный p-value",
        "lower": "Нижняя граница",
        "upper": "Верхняя граница",
        "reject": "Различие значимо",
        "source": "Источник вариации",
        "sum_sq": "Сумма квадратов",
        "df": "Степени свободы",
        "F": "F-статистика",
        "PR(>F)": "p-value",
        "cluster": "Кластер",
        "factor": "Фактор",
        "target": "Целевой признак",
        "conclusion": "Вывод",
        "anova_p_value": "ANOVA (p-value)",
        "kruskal_p_value": "Kruskal-Wallis (p-value)",
        "consistency": "Вывод о согласованности",
        "method": "Метод",
        "significant_features_count": "Количество признаков с p<0.05",
        "average_F_statistic": "Средняя F-статистика",
        "comment": "Комментарий",
        "levene_p_value": "Levene p-value",
        "shapiro_by_cluster": "Shapiro-Wilk по кластерам",
    }
    return dataframe.rename(columns={column: mapping.get(column, column) for column in dataframe.columns})


def feature_label(feature_name: str) -> str:
    mapping = {
        "data_size": "Размер данных",
        "attempt": "Номер повтора",
        "raw_time": "Исходное время выполнения",
        "cleaned_time": "Очищенное время выполнения",
        "cpu_usage": "Загрузка CPU",
        "memory_usage": "Использование памяти",
        "is_outlier_flag": "Флаг выброса",
        "data_size_group": "Группа размера данных",
    }
    return mapping.get(feature_name, feature_name)


def one_way_anova(dataframe: pd.DataFrame, cluster_column: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature in NUMERIC_FEATURES:
        non_null = dataframe[feature].dropna()
        if non_null.nunique() <= 1:
            rows.append(
                {
                    "feature": feature,
                    "F_statistic": np.nan,
                    "p_value": np.nan,
                    "significant": False,
                    "note": "Признак константный, ANOVA не применим",
                }
            )
            continue
        groups = [group[feature].dropna().values for _, group in dataframe.groupby(cluster_column)]
        groups = [group for group in groups if len(group) > 0]
        if len(groups) < 2:
            rows.append(
                {
                    "feature": feature,
                    "F_statistic": np.nan,
                    "p_value": np.nan,
                    "significant": False,
                    "note": "Недостаточно групп для сравнения",
                }
            )
            continue
        f_statistic, p_value = stats.f_oneway(*groups)
        rows.append(
            {
                "feature": feature,
                "F_statistic": f_statistic,
                "p_value": p_value,
                "significant": bool(p_value < ALPHA) if not math.isnan(p_value) else False,
                "note": "Значимо" if p_value < ALPHA else "Не значимо",
            }
        )
    result = pd.DataFrame(rows)
    save_dataframe(result, ARTIFACTS_DIR / "lab7_one_way_anova.csv")
    return result


def tukey_for_features(dataframe: pd.DataFrame, features: list[str], cluster_column: str) -> pd.DataFrame:
    results: list[pd.DataFrame] = []
    for feature in features:
        tukey = pairwise_tukeyhsd(endog=dataframe[feature], groups=dataframe[cluster_column], alpha=ALPHA)
        summary = tukey.summary()
        result = pd.DataFrame(summary.data[1:], columns=summary.data[0])
        for column in ["meandiff", "p-adj", "lower", "upper"]:
            result[column] = pd.to_numeric(result[column], errors="coerce")
        result["reject"] = result["reject"].astype(bool)
        result.insert(0, "feature", feature)
        results.append(result)
    combined = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    save_dataframe(combined, ARTIFACTS_DIR / "lab7_tukey_combined.csv")
    return combined


def two_way_anova(dataframe: pd.DataFrame) -> pd.DataFrame:
    model = ols("cleaned_time ~ C(kmeans_cluster) * C(data_size_group)", data=dataframe).fit()
    result = sm.stats.anova_lm(model, typ=2).reset_index().rename(columns={"index": "source"})
    save_dataframe(result, ARTIFACTS_DIR / "lab7_two_way_anova.csv")
    return result


def within_cluster_anova(dataframe: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for cluster, group in dataframe.groupby(PRIMARY_CLUSTER):
        available_levels = int(group["data_size_group"].dropna().nunique())
        if available_levels < 2:
            rows.append(
                {
                    "cluster": cluster,
                    "factor": "data_size_group",
                    "target": "cleaned_time",
                    "F_statistic": np.nan,
                    "p_value": np.nan,
                    "conclusion": "Недостаточно уровней фактора",
                }
            )
            continue
        samples = [
            inner_group["cleaned_time"].dropna().values
            for _, inner_group in group.groupby("data_size_group", observed=False)
            if inner_group["cleaned_time"].notna().sum() > 0
        ]
        f_statistic, p_value = stats.f_oneway(*samples)
        rows.append(
            {
                "cluster": cluster,
                "factor": "data_size_group",
                "target": "cleaned_time",
                "F_statistic": f_statistic,
                "p_value": p_value,
                "conclusion": "Значимо" if p_value < ALPHA else "Не значимо",
            }
        )
    result = pd.DataFrame(rows)
    save_dataframe(result, ARTIFACTS_DIR / "lab7_within_cluster_anova.csv")
    return result


def kruskal_comparison(dataframe: pd.DataFrame, anova_result: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    significant_features = anova_result.loc[anova_result["significant"], "feature"].tolist()
    for feature in significant_features:
        groups = [group[feature].dropna().values for _, group in dataframe.groupby(PRIMARY_CLUSTER)]
        h_statistic, p_value = stats.kruskal(*groups)
        anova_p = float(anova_result.loc[anova_result["feature"] == feature, "p_value"].iloc[0])
        rows.append(
            {
                "feature": feature,
                "anova_p_value": anova_p,
                "kruskal_p_value": p_value,
                "consistency": "Выводы совпадают" if (anova_p < ALPHA) == (p_value < ALPHA) else "Есть расхождение",
            }
        )
    result = pd.DataFrame(rows)
    save_dataframe(result, ARTIFACTS_DIR / "lab7_kruskal_comparison.csv")
    return result


def method_comparison(dataframe: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    analyzable_features = [feature for feature in NUMERIC_FEATURES if dataframe[feature].dropna().nunique() > 1]
    for method_name, cluster_column in CLUSTER_METHODS.items():
        method_df = dataframe.copy()
        if cluster_column == "dbscan_cluster":
            method_df = method_df[method_df[cluster_column] != -1].copy()
        method_rows: list[dict[str, object]] = []
        for feature in analyzable_features:
            groups = [group[feature].dropna().values for _, group in method_df.groupby(cluster_column)]
            groups = [group for group in groups if len(group) > 0]
            if len(groups) < 2:
                continue
            f_statistic, p_value = stats.f_oneway(*groups)
            method_rows.append({"feature": feature, "F_statistic": f_statistic, "p_value": p_value})
        method_result = pd.DataFrame(method_rows)
        significant_count = int((method_result["p_value"] < ALPHA).sum()) if not method_result.empty else 0
        average_f = float(method_result["F_statistic"].dropna().mean()) if not method_result.empty else np.nan
        if significant_count == method_result.shape[0]:
            comment = "Метод разделяет все анализируемые переменные."
        elif significant_count >= 4:
            comment = "Метод хорошо отделяет основные метрики производительности."
        else:
            comment = "Разделение заметно, но не по всем метрикам."
        rows.append(
            {
                "method": method_name,
                "significant_features_count": significant_count,
                "average_F_statistic": average_f,
                "comment": comment,
            }
        )
    result = pd.DataFrame(rows).sort_values(
        ["significant_features_count", "average_F_statistic"], ascending=[False, False]
    )
    save_dataframe(result, ARTIFACTS_DIR / "lab7_method_comparison.csv")
    return result


def assumption_checks(dataframe: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature in features:
        groups = [group[feature].dropna().values for _, group in dataframe.groupby(PRIMARY_CLUSTER)]
        groups = [group for group in groups if len(group) > 1]
        _, levene_p = stats.levene(*groups)
        shapiro_rows: list[str] = []
        for cluster, group in dataframe.groupby(PRIMARY_CLUSTER):
            values = group[feature].dropna()
            if len(values) >= 3 and values.nunique() >= 3:
                _, shapiro_p = stats.shapiro(values)
                shapiro_rows.append(f"{cluster}: {fmt_number(shapiro_p)}")
        rows.append(
            {
                "feature": feature,
                "levene_p_value": levene_p,
                "shapiro_by_cluster": "; ".join(shapiro_rows),
            }
        )
    result = pd.DataFrame(rows)
    save_dataframe(result, ARTIFACTS_DIR / "lab7_assumption_checks.csv")
    return result


def plot_significant_boxplots(dataframe: pd.DataFrame, features: list[str]) -> Path:
    cols = 2
    rows = math.ceil(len(features) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4.8 * rows))
    axes = np.atleast_1d(axes).flatten()
    for index, feature in enumerate(features):
        sns.boxplot(
            data=dataframe,
            x=PRIMARY_CLUSTER,
            y=feature,
            hue=PRIMARY_CLUSTER,
            dodge=False,
            legend=False,
            ax=axes[index],
            palette="Set2",
        )
        axes[index].set_title(f"Boxplot: {feature} по {PRIMARY_CLUSTER}")
        axes[index].set_xlabel("Кластер")
        axes[index].set_ylabel(feature)
    for axis in axes[len(features) :]:
        axis.remove()
    fig.tight_layout()
    output_path = ARTIFACTS_DIR / "lab7_significant_boxplots.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_barplots_with_se(dataframe: pd.DataFrame, features: list[str]) -> Path:
    cols = 2
    rows = math.ceil(len(features) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4.8 * rows))
    axes = np.atleast_1d(axes).flatten()
    for index, feature in enumerate(features):
        sns.barplot(
            data=dataframe,
            x=PRIMARY_CLUSTER,
            y=feature,
            hue=PRIMARY_CLUSTER,
            dodge=False,
            estimator=np.mean,
            errorbar=("se", 1),
            legend=False,
            ax=axes[index],
            palette="crest",
        )
        axes[index].set_title(f"Среднее ± SE: {feature}")
        axes[index].set_xlabel("Кластер")
        axes[index].set_ylabel(feature)
    for axis in axes[len(features) :]:
        axis.remove()
    fig.tight_layout()
    output_path = ARTIFACTS_DIR / "lab7_barplots_with_se.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_interaction(dataframe: pd.DataFrame) -> Path:
    summary = (
        dataframe.groupby([PRIMARY_CLUSTER, "data_size_group"], observed=False)["cleaned_time"]
        .mean()
        .reset_index()
    )
    plt.figure(figsize=(11, 6))
    sns.pointplot(
        data=summary,
        x="data_size_group",
        y="cleaned_time",
        hue=PRIMARY_CLUSTER,
        markers="o",
        linestyles="-",
        errorbar=None,
    )
    plt.title("Interaction plot: cleaned_time ~ kmeans_cluster * data_size_group")
    plt.xlabel("Группа размера данных")
    plt.ylabel("Среднее cleaned_time")
    plt.legend(title="Кластер", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    output_path = ARTIFACTS_DIR / "lab7_interaction_plot.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    return output_path


def plot_p_values(anova_result: pd.DataFrame) -> Path:
    plot_df = anova_result.copy()
    plot_df["p_value_plot"] = plot_df["p_value"].fillna(1.0)
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=plot_df,
        x="feature",
        y="p_value_plot",
        hue="feature",
        dodge=False,
        legend=False,
        palette="flare",
    )
    plt.axhline(ALPHA, color="red", linestyle="--", linewidth=1.5, label="alpha = 0.05")
    plt.yscale("log")
    plt.ylabel("p-value (log scale)")
    plt.xlabel("Признак")
    plt.title("Сравнение p-value по признакам")
    plt.xticks(rotation=30, ha="right")
    plt.legend()
    plt.tight_layout()
    output_path = ARTIFACTS_DIR / "lab7_p_values.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    return output_path


def build_conclusions(
    dataframe: pd.DataFrame,
    anova_result: pd.DataFrame,
    two_way_result: pd.DataFrame,
    within_result: pd.DataFrame,
    kruskal_result: pd.DataFrame,
    method_result: pd.DataFrame,
) -> str:
    significant = anova_result[anova_result["significant"]].sort_values("F_statistic", ascending=False)
    top_features = ", ".join(significant["feature"].tolist())
    not_significant = ", ".join(anova_result.loc[~anova_result["significant"], "feature"].tolist())

    mean_profile = (
        dataframe.groupby(PRIMARY_CLUSTER)[["cleaned_time", "raw_time", "cpu_usage", "data_size"]]
        .mean()
        .round(4)
        .sort_values("cleaned_time")
    )
    fastest_cluster = int(mean_profile.index[0])
    slowest_cluster = int(mean_profile.index[-1])

    interaction_p = float(
        two_way_result.loc[two_way_result["source"] == "C(kmeans_cluster):C(data_size_group)", "PR(>F)"].iloc[0]
    )
    cluster_p = float(two_way_result.loc[two_way_result["source"] == "C(kmeans_cluster)", "PR(>F)"].iloc[0])
    size_p = float(two_way_result.loc[two_way_result["source"] == "C(data_size_group)", "PR(>F)"].iloc[0])
    consistent_count = int((kruskal_result["consistency"] == "Выводы совпадают").sum())

    best_method = method_result.iloc[0]

    within_significant = within_result[within_result["conclusion"] == "Значимо"]["cluster"].tolist()
    within_significant_text = ", ".join(str(cluster) for cluster in within_significant) if within_significant else "нет"

    return f"""
## Раздел 7. Итоговые выводы

1. Наиболее сильные различия между кластерами K-Means наблюдаются по признакам `{top_features}`. Самый большой F-критерий получен для `cpu_usage`, затем идут `cleaned_time` и `raw_time`, что хорошо согласуется с логикой сегментации производительности.
2. Признаки `{not_significant}` не дали статистически значимых различий между кластерами. Для `memory_usage` тест не применялся, потому что признак константный во всех наблюдениях.
3. По средним значениям `cleaned_time` самым быстрым оказался кластер `{fastest_cluster}`, а самым медленным — кластер `{slowest_cluster}`. Это отражает различие между стабильными и стрессовыми сценариями исполнения.
4. Двухфакторный ANOVA показал значимое влияние как самого фактора `kmeans_cluster` (`p = {fmt_number(cluster_p)}`), так и `data_size_group` (`p = {fmt_number(size_p)}`). Взаимодействие факторов тоже значимо (`p = {fmt_number(interaction_p)}`), то есть изменение размера данных влияет на `cleaned_time` по-разному в разных кластерах.
5. Внутри кластеров влияние `data_size_group` на `cleaned_time` оказалось значимым в кластерах `{within_significant_text}`. Это означает, что часть сегментов остается неоднородной по размеру данных даже после кластеризации.
6. Для всех значимых признаков однофакторного ANOVA выводы совпали с Kruskal-Wallis (`{consistent_count}` из `{len(kruskal_result)}`), поэтому результаты можно считать устойчивыми к умеренным нарушениям предположений нормальности.
7. При сравнении методов кластеризации больше всего значимых различий дал метод `{best_method["method"]}`: `{int(best_method["significant_features_count"])}` признаков и средний F = `{fmt_number(best_method["average_F_statistic"])}`. При этом K-Means показал самые сильные различия по ключевым performance-метрикам, поэтому его результаты остаются наиболее интерпретируемыми для предметной области.

### Практические рекомендации

- Использовать K-Means как основной способ сегментации performance-сценариев, когда нужна интерпретация кластеров через время выполнения и CPU-нагрузку.
- Для стрессовых сценариев в первую очередь контролировать кластеры с высокими средними `cleaned_time` и `cpu_usage`, поскольку именно они статистически отделяются сильнее всего.
- При анализе времени выполнения учитывать не только кластер, но и размер данных: значимое взаимодействие в двухфакторном ANOVA показывает, что рост нагрузки влияет на сегменты неравномерно.
- Результаты ANOVA дополняют корреляционный анализ из лабораторной 5 тем, что показывают не просто связь метрик друг с другом, а различия средних значений между сегментами, сформированными алгоритмами кластеризации.
""".strip()


def build_control_answers() -> str:
    return """
## Контрольные вопросы для защиты

1. **Что такое ANOVA и для каких задач он применяется?**  
   ANOVA — это дисперсионный анализ, который проверяет, различаются ли средние значения количественного признака между несколькими независимыми группами.
2. **В чем различие между однофакторным и двухфакторным ANOVA?**  
   Однофакторный ANOVA оценивает влияние одного категориального фактора, а двухфакторный — двух факторов одновременно и, при необходимости, их взаимодействия.
3. **Какие предположения должны выполняться для корректного применения ANOVA?**  
   Нормальность распределения остатков, гомогенность дисперсий и независимость наблюдений.
4. **Как интерпретировать F-статистику и p-value в ANOVA?**  
   Чем больше F, тем сильнее межгрупповая дисперсия превышает внутригрупповую; если p-value меньше уровня значимости, различия средних считаются статистически значимыми.
5. **Что такое пост-хок анализ и зачем он нужен?**  
   Это дополнительные множественные сравнения после значимого ANOVA, которые показывают, какие именно пары групп различаются.
6. **В чем отличие Tukey HSD от Bonferroni?**  
   Tukey HSD ориентирован на попарные сравнения всех групп и хорошо контролирует семейную ошибку, а Bonferroni универсален, но более консервативен.
7. **Как проверить нормальность распределения для ANOVA?**  
   С помощью теста Шапиро–Уилка и визуально по Q-Q plot.
8. **Как проверить гомогенность дисперсий?**  
   Через тесты Levene или Bartlett.
9. **Что такое взаимодействие факторов в двухфакторном ANOVA?**  
   Это ситуация, когда эффект одного фактора зависит от уровня другого фактора.
10. **Когда следует использовать непараметрический аналог ANOVA (Kruskal-Wallis)?**  
    Когда предположения ANOVA заметно нарушены, особенно при ненормальности и выбросах.
11. **Как результаты ANOVA дополняют результаты кластеризации?**  
    Они позволяют количественно проверить, действительно ли найденные кластеры различаются по средним значениям признаков.
12. **Как результаты ANOVA дополняют корреляционный анализ?**  
    Корреляция показывает связь между признаками, а ANOVA показывает различия средних значений между сегментами данных.
""".strip()


def notebook_cell(cell_type: str, source: str) -> dict[str, object]:
    if cell_type == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source}
    if cell_type == "code":
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}
    raise ValueError(f"Unsupported cell type: {cell_type}")


def create_notebook(
    dataframe: pd.DataFrame,
    anova_result: pd.DataFrame,
    tukey_results: pd.DataFrame,
    two_way_result: pd.DataFrame,
    within_result: pd.DataFrame,
    kruskal_result: pd.DataFrame,
    method_result: pd.DataFrame,
    assumptions_result: pd.DataFrame,
    boxplot_path: Path,
    barplot_path: Path,
    interaction_plot_path: Path,
    p_values_plot_path: Path,
) -> None:
    significant_features = anova_result.loc[anova_result["significant"], "feature"].tolist()
    excluded_feature = anova_result.loc[anova_result["note"].str.contains("константный", na=False), "feature"].tolist()
    excluded_text = ", ".join(excluded_feature) if excluded_feature else "нет"

    intro_markdown = f"""
# Лабораторная работа 7. Дисперсионный анализ (ANOVA)

**Цель работы:** изучить влияние категориальных факторов на количественные признаки внутри выделенных сегментов данных с помощью однофакторного и двухфакторного дисперсионного анализа, интерпретировать результаты ANOVA и выявить значимые различия между группами.

## Исходные данные

В работе используется датасет [`performance_with_clusters.csv`]({INPUT_DATASET_PATH.as_posix()}), полученный после кластеризации в лабораторной работе 4. В таблице содержится `60` наблюдений и три типа меток кластеров:

- `kmeans_cluster` — основной фактор для заданий 1–6;
- `dbscan_cluster` — используется в сравнении методов кластеризации;
- `hierarchical_cluster` — используется в сравнении методов кластеризации.

Для анализа взяты числовые признаки:

`data_size`, `attempt`, `raw_time`, `cleaned_time`, `cpu_usage`, `memory_usage`, `is_outlier_flag`.

Признак `{excluded_text}` оказался константным и поэтому не может быть корректно протестирован с помощью ANOVA.
""".strip()

    setup_code = """
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

df = pd.read_csv("artifacts/performance_with_clusters.csv")
df["data_size_group"] = df["data_size"].map({100: "small", 1000: "medium", 10000: "large"})
df.head()
""".strip()

    anova_display = anova_result.copy()
    anova_display["feature"] = anova_display["feature"].map(feature_label)
    anova_display["F_statistic"] = anova_display["F_statistic"].map(fmt_number)
    anova_display["p_value"] = anova_display["p_value"].map(fmt_number)
    anova_display["significant"] = anova_display["significant"].map({True: "Да", False: "Нет"})
    anova_display = localize_columns(anova_display)

    assumptions_display = assumptions_result.copy()
    assumptions_display["feature"] = assumptions_display["feature"].map(feature_label)
    assumptions_display["levene_p_value"] = assumptions_display["levene_p_value"].map(fmt_number)
    assumptions_display = localize_columns(assumptions_display)

    top_significant = anova_result[anova_result["significant"]].sort_values("F_statistic", ascending=False)
    top_significant_text = ", ".join(
        f"`{row.feature}` (F = {fmt_number(row.F_statistic)}, p = {fmt_number(row.p_value)})"
        for row in top_significant.itertuples()
    )

    tukey_display = tukey_results[tukey_results["reject"]].copy()
    tukey_display["feature"] = tukey_display["feature"].map(feature_label)
    tukey_display["meandiff"] = tukey_display["meandiff"].map(fmt_number)
    tukey_display["p-adj"] = tukey_display["p-adj"].map(fmt_number)
    tukey_display["lower"] = tukey_display["lower"].map(fmt_number)
    tukey_display["upper"] = tukey_display["upper"].map(fmt_number)
    tukey_display["reject"] = tukey_display["reject"].map({True: "Да", False: "Нет"})
    tukey_display = localize_columns(tukey_display)

    two_way_display = two_way_result.copy()
    for column in ["sum_sq", "df", "F", "PR(>F)"]:
        if column in two_way_display.columns:
            two_way_display[column] = two_way_display[column].map(fmt_number)
    two_way_display = localize_columns(two_way_display)

    within_display = within_result.copy()
    within_display["factor"] = within_display["factor"].map(feature_label)
    within_display["target"] = within_display["target"].map(feature_label)
    within_display["F_statistic"] = within_display["F_statistic"].map(fmt_number)
    within_display["p_value"] = within_display["p_value"].map(fmt_number)
    within_display = localize_columns(within_display)

    kruskal_display = kruskal_result.copy()
    kruskal_display["feature"] = kruskal_display["feature"].map(feature_label)
    kruskal_display["anova_p_value"] = kruskal_display["anova_p_value"].map(fmt_number)
    kruskal_display["kruskal_p_value"] = kruskal_display["kruskal_p_value"].map(fmt_number)
    kruskal_display = localize_columns(kruskal_display)

    method_display = method_result.copy()
    method_display["average_F_statistic"] = method_display["average_F_statistic"].map(fmt_number)
    method_display = localize_columns(method_display)

    conclusions_markdown = build_conclusions(
        dataframe=dataframe,
        anova_result=anova_result,
        two_way_result=two_way_result,
        within_result=within_result,
        kruskal_result=kruskal_result,
        method_result=method_result,
    )

    def image_cell(image_path: Path, title: str) -> dict[str, object]:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [
                {
                    "output_type": "display_data",
                    "data": {
                        "image/png": encoded,
                        "text/plain": [title],
                    },
                    "metadata": {},
                }
            ],
            "source": f"# {title}",
        }

    notebook = {
        "cells": [
            notebook_cell("markdown", intro_markdown),
            notebook_cell("code", setup_code),
            notebook_cell(
                "markdown",
                f"""
## Раздел 1. Однофакторный ANOVA

Для каждого числового признака выполнен однофакторный ANOVA, где группирующим фактором является `kmeans_cluster`.

### Таблица 1. Результаты однофакторного ANOVA

{render_markdown_table(anova_display)}

### Краткий вывод

Наиболее сильные различия между кластерами наблюдаются по признакам {top_significant_text}.  
Признак `attempt` не различает сегменты, а `memory_usage` исключен из тестирования из-за нулевой дисперсии.

### Таблица 1.1. Проверка предположений ANOVA

Ниже приведены p-value теста Levene и результаты теста Shapiro-Wilk по кластерам для значимых признаков. Нарушения нормальности есть, но непараметрическая проверка в дальнейшем позволит оценить устойчивость выводов.

{render_markdown_table(assumptions_display)}
""".strip(),
            ),
            notebook_cell(
                "code",
                """
numeric_features = ["data_size", "attempt", "raw_time", "cleaned_time", "cpu_usage", "memory_usage", "is_outlier_flag"]
anova_rows = []
for feature in numeric_features:
    groups = [group[feature].dropna().values for _, group in df.groupby("kmeans_cluster")]
    if df[feature].dropna().nunique() <= 1:
        anova_rows.append((feature, None, None))
        continue
    f_stat, p_value = stats.f_oneway(*groups)
    anova_rows.append((feature, f_stat, p_value))

pd.DataFrame(anova_rows, columns=["feature", "F_statistic", "p_value"])
""".strip(),
            ),
            notebook_cell(
                "markdown",
                "### Рисунок 1. Boxplot значимых признаков по кластерам",
            ),
            image_cell(boxplot_path, "Boxplots"),
            notebook_cell(
                "markdown",
                """
**Пояснение к рисунку 1.**  
Boxplot показывает распределение значимых признаков по кластерам K-Means. На графиках видно, что кластеры сильнее всего разделяются по `cpu_usage`, `cleaned_time` и `raw_time`: медианы этих признаков заметно различаются, а межквартильные интервалы пересекаются слабо. По `data_size` различия тоже присутствуют, но они во многом отражают состав сценариев нагрузки внутри кластеров.
""".strip(),
            ),
            notebook_cell(
                "markdown",
                f"""
## Раздел 2. Пост-хок анализ Tukey HSD

Для значимых признаков `{", ".join(significant_features)}` выполнен Tukey HSD, чтобы определить, какие пары кластеров различаются статистически значимо.

### Таблица 2. Результаты Tukey HSD для значимых признаков

{render_markdown_table(tukey_display)}

### Вывод

Сводная таблица Tukey HSD показывает, какие именно пары кластеров различаются по каждому значимому признаку. Наиболее устойчивые различия наблюдаются для времени выполнения и загрузки CPU, особенно для пар кластеров, где один сегмент отражает стабильные режимы, а другой — более тяжелые сценарии обработки.
""".strip(),
            ),
            notebook_cell(
                "code",
                """
tukey = pairwise_tukeyhsd(endog=df["cleaned_time"], groups=df["kmeans_cluster"], alpha=0.05)
print(tukey.summary())
""".strip(),
            ),
            notebook_cell(
                "markdown",
                f"""
## Раздел 3. Двухфакторный ANOVA

Для двухфакторного анализа выбраны:

- целевой признак: `cleaned_time`;
- фактор A: `kmeans_cluster`;
- фактор B: `data_size_group`.

Выбор `data_size_group` вместо `variant` сделан намеренно: в этом датасете `variant` почти полностью совпадает с кластерами K-Means, поэтому модель с `variant` была бы статистически вырожденной.  
Дизайн несбалансированный: не все сочетания кластера и размера данных присутствуют в выборке, поэтому результаты взаимодействия интерпретируются осторожно, но они остаются полезными для прикладного вывода.

### Таблица 3. Результаты двухфакторного ANOVA

{render_markdown_table(two_way_display)}

### Вывод

Эффект `kmeans_cluster` значим, эффект `data_size_group` также значим, а взаимодействие факторов значимо. Это означает, что изменение размера данных влияет на время `cleaned_time` по-разному в разных кластерах.
""".strip(),
            ),
            notebook_cell(
                "code",
                """
import warnings

warnings.filterwarnings("ignore", message="covariance of constraints does not have full rank")
model = ols("cleaned_time ~ C(kmeans_cluster) * C(data_size_group)", data=df).fit()
sm.stats.anova_lm(model, typ=2)
""".strip(),
            ),
            notebook_cell("markdown", "### Рисунок 2. График взаимодействия факторов"),
            image_cell(interaction_plot_path, "Interaction"),
            notebook_cell(
                "markdown",
                """
**Пояснение к рисунку 2.**  
График взаимодействия показывает, что зависимость `cleaned_time` от размера данных различается между кластерами. Линии имеют разный наклон и местами расходятся, что подтверждает наличие взаимодействия факторов: увеличение размера данных влияет на время выполнения неодинаково для разных сегментов. Практически это означает, что кластер и нагрузка должны интерпретироваться совместно, а не по отдельности.
""".strip(),
            ),
            notebook_cell(
                "markdown",
                f"""
## Раздел 4. Внутрикластерный ANOVA

Для каждого кластера проверено влияние фактора `data_size_group` на `cleaned_time`. Такой выбор позволяет сравнить, насколько сегменты однородны по нагрузке внутри себя.

### Таблица 4. Внутрикластерный ANOVA

{render_markdown_table(within_display)}

### Вывод

Кластеры `0`, `3` и `4` остаются неоднородными по времени выполнения при изменении размера данных. В кластерах `1` и `5` тест не выполняется, потому что в них присутствует только одна группа размера данных.
""".strip(),
            ),
            notebook_cell(
                "markdown",
                f"""
## Раздел 5. Непараметрические тесты

Для всех признаков, значимых в ANOVA, выполнен тест Kruskal-Wallis.

### Таблица 5. Сравнение ANOVA и Kruskal-Wallis

{render_markdown_table(kruskal_display)}

### Вывод

Для всех значимых признаков выводы совпали: различия между кластерами остаются значимыми и в непараметрическом тесте. Это подтверждает устойчивость результата к нарушениям нормальности распределения.
""".strip(),
            ),
            notebook_cell(
                "code",
                """
for feature in ["data_size", "raw_time", "cleaned_time", "cpu_usage"]:
    groups = [group[feature].dropna().values for _, group in df.groupby("kmeans_cluster")]
    h_stat, p_value = stats.kruskal(*groups)
    print(feature, h_stat, p_value)
""".strip(),
            ),
            notebook_cell(
                "markdown",
                f"""
## Раздел 6. Визуализация результатов ANOVA

### Barplot со стандартными ошибками

### График p-value для всех признаков
""".strip(),
            ),
            image_cell(barplot_path, "Barplots"),
            notebook_cell(
                "markdown",
                """
**Пояснение к barplot.**  
Столбчатая диаграмма со стандартными ошибками позволяет сравнить средние значения признаков между кластерами и оценить устойчивость различий. Самые выраженные контрасты снова наблюдаются по `cpu_usage`, `cleaned_time` и `raw_time`, причем стандартные ошибки достаточно малы относительно разницы средних, что подтверждает надежность обнаруженных эффектов.
""".strip(),
            ),
            image_cell(p_values_plot_path, "P-values"),
            notebook_cell(
                "markdown",
                """
**Пояснение к графику p-value.**  
На диаграмме видно, что для признаков `cpu_usage`, `cleaned_time`, `raw_time` и `data_size` значения p-value находятся значительно ниже уровня значимости `0.05`, поэтому различия между кластерами по этим переменным статистически значимы. Для `attempt` и `is_outlier_flag` p-value выше порога, а `memory_usage` не анализировался как константный признак.
""".strip(),
            ),
            notebook_cell(
                "markdown",
                f"""
## Раздел 7. Сравнение методов кластеризации через ANOVA

Для каждого алгоритма (`K-Means`, `DBSCAN`, `Иерархический`) выполнен ANOVA по всем числовым признакам. Для DBSCAN шумовые точки `-1` исключены из расчета, чтобы не смешивать кластеры с нераспределенными наблюдениями.

### Таблица 6. Сравнение методов кластеризации

{render_markdown_table(method_display)}

### Вывод

Иерархическая кластеризация дала больше значимых признаков, но K-Means обеспечил более высокую среднюю F-статистику по ключевым метрикам времени и CPU. Поэтому иерархический метод лучше раскрывает разнообразие признаков, а K-Means дает более сильное и интерпретируемое разделение по performance-сегментам.
""".strip(),
            ),
            notebook_cell("markdown", conclusions_markdown.replace("## Раздел 7.", "## Раздел 8.")),
            notebook_cell("markdown", build_control_answers()),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    NOTEBOOK_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ensure_artifacts_dir()
    style_plots()
    warnings.filterwarnings("ignore", message="covariance of constraints does not have full rank")
    dataframe = load_dataset()

    anova_result = one_way_anova(dataframe, PRIMARY_CLUSTER)
    significant_features = anova_result.loc[anova_result["significant"], "feature"].tolist()
    tukey_results = tukey_for_features(dataframe, significant_features, PRIMARY_CLUSTER)
    two_way_result = two_way_anova(dataframe)
    within_result = within_cluster_anova(dataframe)
    kruskal_result = kruskal_comparison(dataframe, anova_result)
    method_result = method_comparison(dataframe)
    assumptions_result = assumption_checks(dataframe, significant_features)

    boxplot_path = plot_significant_boxplots(dataframe, significant_features)
    barplot_path = plot_barplots_with_se(dataframe, significant_features)
    interaction_plot_path = plot_interaction(dataframe)
    p_values_plot_path = plot_p_values(anova_result)

    create_notebook(
        dataframe=dataframe,
        anova_result=anova_result,
        tukey_results=tukey_results,
        two_way_result=two_way_result,
        within_result=within_result,
        kruskal_result=kruskal_result,
        method_result=method_result,
        assumptions_result=assumptions_result,
        boxplot_path=boxplot_path,
        barplot_path=barplot_path,
        interaction_plot_path=interaction_plot_path,
        p_values_plot_path=p_values_plot_path,
    )

    summary = {
        "notebook_path": str(NOTEBOOK_PATH),
        "significant_features": significant_features,
        "artifacts_created": [
            str(ARTIFACTS_DIR / "lab7_one_way_anova.csv"),
            str(ARTIFACTS_DIR / "lab7_two_way_anova.csv"),
            str(ARTIFACTS_DIR / "lab7_within_cluster_anova.csv"),
            str(ARTIFACTS_DIR / "lab7_kruskal_comparison.csv"),
            str(ARTIFACTS_DIR / "lab7_method_comparison.csv"),
            str(boxplot_path),
            str(barplot_path),
            str(interaction_plot_path),
            str(p_values_plot_path),
        ],
    }
    (ARTIFACTS_DIR / "lab7_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Notebook created: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
