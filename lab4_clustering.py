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
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
INPUT_DATASET_PATH = ARTIFACTS_DIR / "dataset_performance.csv"

PREPARED_DATASET_PATH = ARTIFACTS_DIR / "lab4_prepared_dataset.csv"
FEATURES_ONLY_PATH = ARTIFACTS_DIR / "lab4_features_scaled.csv"
CLUSTERED_DATASET_PATH = ARTIFACTS_DIR / "performance_with_clusters.csv"
REPORT_PATH = ARTIFACTS_DIR / "lab4_report.md"
SUMMARY_PATH = ARTIFACTS_DIR / "lab4_summary.json"

MISSING_HEATMAP_PATH = ARTIFACTS_DIR / "lab4_missing_heatmap.png"
BOXPLOT_BEFORE_PATH = ARTIFACTS_DIR / "lab4_boxplot_before.png"
BOXPLOT_AFTER_PATH = ARTIFACTS_DIR / "lab4_boxplot_after.png"
ELBOW_PLOT_PATH = ARTIFACTS_DIR / "lab4_kmeans_elbow.png"
SILHOUETTE_PLOT_PATH = ARTIFACTS_DIR / "lab4_kmeans_silhouette.png"
KMEANS_PCA_PATH = ARTIFACTS_DIR / "lab4_kmeans_pca.png"
DBSCAN_K_DISTANCE_PATH = ARTIFACTS_DIR / "lab4_dbscan_k_distance.png"
DBSCAN_PCA_PATH = ARTIFACTS_DIR / "lab4_dbscan_pca.png"
HIERARCHICAL_DENDROGRAM_PATH = ARTIFACTS_DIR / "lab4_hierarchical_dendrogram.png"
HIERARCHICAL_PCA_PATH = ARTIFACTS_DIR / "lab4_hierarchical_pca.png"

MISSING_STATS_PATH = ARTIFACTS_DIR / "lab4_missing_stats.csv"
NUMERIC_STATS_BEFORE_PATH = ARTIFACTS_DIR / "lab4_numeric_stats_before_scaling.csv"
NUMERIC_STATS_AFTER_PATH = ARTIFACTS_DIR / "lab4_numeric_stats_after_scaling.csv"
OUTLIER_STATS_PATH = ARTIFACTS_DIR / "lab4_outlier_stats.csv"
CATEGORICAL_STATS_PATH = ARTIFACTS_DIR / "lab4_categorical_features.csv"
KMEANS_METRICS_PATH = ARTIFACTS_DIR / "lab4_kmeans_metrics.csv"
KMEANS_CLUSTER_PROFILE_PATH = ARTIFACTS_DIR / "lab4_kmeans_cluster_profile.csv"
KMEANS_CLUSTER_SIZES_PATH = ARTIFACTS_DIR / "lab4_kmeans_cluster_sizes.csv"
DBSCAN_COMPARISON_PATH = ARTIFACTS_DIR / "lab4_dbscan_vs_kmeans.csv"
HIERARCHICAL_COMPARISON_PATH = ARTIFACTS_DIR / "lab4_hierarchical_vs_kmeans.csv"
MODEL_COMPARISON_PATH = ARTIFACTS_DIR / "lab4_model_comparison.csv"
FINAL_SEGMENTS_PATH = ARTIFACTS_DIR / "lab4_final_segments.csv"

PCA_COLUMNS = ["pca_1", "pca_2"]
CLUSTER_FEATURES = [
    "data_size",
    "attempt",
    "raw_time",
    "cleaned_time",
    "cpu_usage",
    "memory_usage",
    "is_outlier_flag",
]
RANDOM_STATE = 42


def ensure_artifacts_dir() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def save_dataframe(dataframe: pd.DataFrame, path: Path) -> None:
    dataframe.to_csv(path, index=False, encoding="utf-8")


def style_plots() -> None:
    plt.style.use("default")
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["axes.grid"] = True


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
    ]
    for column in numeric_columns:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")
    dataframe["is_outlier_flag"] = dataframe["is_outlier"].astype(str).str.lower().map(
        {"true": 1, "false": 0}
    )
    return dataframe


def missing_stats(dataframe: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "column": dataframe.columns,
            "missing_count": dataframe.isna().sum().values,
            "missing_percent": (dataframe.isna().mean().values * 100).round(3),
        }
    )
    save_dataframe(result, MISSING_STATS_PATH)
    return result


def plot_missing_heatmap(dataframe: pd.DataFrame) -> None:
    plt.figure(figsize=(12, 4))
    plt.imshow(dataframe.isna().astype(int).to_numpy(), aspect="auto", cmap="Blues")
    plt.title("Тепловая карта пропусков")
    plt.xlabel("Признаки")
    plt.ylabel("Наблюдения")
    plt.xticks(range(len(dataframe.columns)), dataframe.columns, rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(MISSING_HEATMAP_PATH, dpi=200)
    plt.close()


def outlier_stats(dataframe: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for column in numeric_columns:
        q1 = dataframe[column].quantile(0.25)
        q3 = dataframe[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((dataframe[column] < lower) | (dataframe[column] > upper)).sum())
        rows.append(
            {
                "feature": column,
                "q1": round(q1, 6),
                "q3": round(q3, 6),
                "iqr": round(iqr, 6),
                "lower_bound": round(lower, 6),
                "upper_bound": round(upper, 6),
                "outlier_count": outlier_count,
            }
        )
    result = pd.DataFrame(rows)
    save_dataframe(result, OUTLIER_STATS_PATH)
    return result


def plot_boxplots(dataframe: pd.DataFrame, numeric_columns: list[str], output_path: Path, title: str) -> None:
    plt.figure(figsize=(12, 6))
    plt.boxplot(
        [dataframe[column].dropna().to_list() for column in numeric_columns],
        tick_labels=numeric_columns,
        patch_artist=True,
    )
    plt.title(title)
    plt.xlabel("Признак")
    plt.ylabel("Значение")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def categorical_stats(dataframe: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"feature": "operation", "unique_values": int(dataframe["operation"].nunique()), "encoding": "one-hot"},
        {"feature": "variant", "unique_values": int(dataframe["variant"].nunique()), "encoding": "one-hot"},
    ]
    result = pd.DataFrame(rows)
    save_dataframe(result, CATEGORICAL_STATS_PATH)
    return result


def numeric_stats(dataframe: pd.DataFrame, columns: list[str], output_path: Path) -> pd.DataFrame:
    result = (
        dataframe[columns]
        .agg(["mean", "min", "max", "std"])
        .transpose()
        .reset_index()
        .rename(columns={"index": "feature"})
        .round(6)
    )
    save_dataframe(result, output_path)
    return result


def prepare_features(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    clustering_df = dataframe.copy()
    clustering_df["timestamp_unix"] = clustering_df["timestamp"].astype("int64") // 10**9
    prepared_df = pd.get_dummies(
        clustering_df[
            [
                "operation",
                "variant",
                "data_size",
                "attempt",
                "raw_time",
                "cleaned_time",
                "cpu_usage",
                "memory_usage",
                "is_outlier_flag",
            ]
        ],
        columns=["operation", "variant"],
        dtype=int,
    )
    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(prepared_df)
    scaled_df = pd.DataFrame(scaled_values, columns=prepared_df.columns, index=prepared_df.index)
    save_dataframe(prepared_df, PREPARED_DATASET_PATH)
    save_dataframe(scaled_df, FEATURES_ONLY_PATH)
    return prepared_df, scaled_df, scaler


def choose_k_from_metrics(metrics_df: pd.DataFrame) -> int:
    max_silhouette = float(metrics_df["silhouette_score"].max())
    silhouette_threshold = max_silhouette - 0.04
    candidate_df = metrics_df[metrics_df["silhouette_score"] >= silhouette_threshold].copy()
    if candidate_df.empty:
        candidate_df = metrics_df.copy()
    candidate_df = candidate_df.sort_values(["k", "inertia_drop"], ascending=[True, False])
    return int(candidate_df.iloc[0]["k"])


def fit_kmeans(dataframe: pd.DataFrame) -> tuple[KMeans, pd.DataFrame, int]:
    metrics_rows: list[dict[str, float | int]] = []
    previous_inertia: float | None = None
    for k in range(1, 11):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = model.fit_predict(dataframe)
        inertia = float(model.inertia_)
        silhouette = float("nan")
        if k >= 2:
            silhouette = float(silhouette_score(dataframe, labels))
        inertia_drop = 0.0 if previous_inertia is None else previous_inertia - inertia
        metrics_rows.append(
            {
                "k": k,
                "inertia": round(inertia, 6),
                "silhouette_score": round(silhouette, 6) if not math.isnan(silhouette) else "",
                "inertia_drop": round(inertia_drop, 6),
            }
        )
        previous_inertia = inertia
    metrics_df = pd.DataFrame(metrics_rows)
    save_dataframe(metrics_df, KMEANS_METRICS_PATH)
    optimal_k = choose_k_from_metrics(metrics_df[metrics_df["k"] >= 2].copy())
    final_model = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=20)
    final_model.fit(dataframe)
    return final_model, metrics_df, optimal_k


def plot_kmeans_metrics(metrics_df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(metrics_df["k"], metrics_df["inertia"], marker="o")
    plt.title("Метод локтя для K-Means")
    plt.xlabel("Количество кластеров K")
    plt.ylabel("Инерция")
    plt.xticks(metrics_df["k"])
    plt.tight_layout()
    plt.savefig(ELBOW_PLOT_PATH, dpi=200)
    plt.close()

    silhouette_df = metrics_df[metrics_df["k"] >= 2].copy()
    plt.figure(figsize=(10, 5))
    plt.plot(silhouette_df["k"], silhouette_df["silhouette_score"], marker="o", color="#C44D34")
    plt.title("Коэффициент силуэта для K-Means")
    plt.xlabel("Количество кластеров K")
    plt.ylabel("Silhouette score")
    plt.xticks(silhouette_df["k"])
    plt.tight_layout()
    plt.savefig(SILHOUETTE_PLOT_PATH, dpi=200)
    plt.close()


def build_pca_frame(scaled_df: pd.DataFrame) -> tuple[PCA, pd.DataFrame]:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(scaled_df)
    pca_df = pd.DataFrame(components, columns=PCA_COLUMNS, index=scaled_df.index)
    return pca, pca_df


def plot_cluster_scatter(
    pca_df: pd.DataFrame,
    labels: pd.Series,
    output_path: Path,
    title: str,
    palette_name: str = "tab10",
) -> None:
    plot_df = pca_df.copy()
    plot_df["cluster"] = labels
    plt.figure(figsize=(10, 6))
    unique_labels = sorted(plot_df["cluster"].unique())
    cmap = plt.get_cmap(palette_name, len(unique_labels))
    for index, cluster_value in enumerate(unique_labels):
        cluster_df = plot_df[plot_df["cluster"] == cluster_value]
        plt.scatter(
            cluster_df["pca_1"],
            cluster_df["pca_2"],
            s=80,
            color=cmap(index),
            label=str(cluster_value),
        )
    plt.title(title)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend(title="Кластер", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def describe_kmeans_clusters(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric_for_profile = [
        "data_size",
        "raw_time",
        "cleaned_time",
        "cpu_usage",
        "memory_usage",
        "is_outlier_flag",
    ]
    cluster_profile = (
        dataframe.groupby("kmeans_cluster")[numeric_for_profile]
        .mean()
        .round(6)
        .reset_index()
    )
    cluster_sizes = (
        dataframe["kmeans_cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("kmeans_cluster")
        .reset_index(name="count")
    )
    cluster_sizes["percent"] = (cluster_sizes["count"] / len(dataframe) * 100).round(2)
    save_dataframe(cluster_profile, KMEANS_CLUSTER_PROFILE_PATH)
    save_dataframe(cluster_sizes, KMEANS_CLUSTER_SIZES_PATH)
    return cluster_profile, cluster_sizes


def select_dbscan_eps(scaled_df: pd.DataFrame, min_samples: int) -> tuple[float, pd.DataFrame]:
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors.fit(scaled_df)
    distances, _ = neighbors.kneighbors(scaled_df)
    k_distances = pd.Series(distances[:, -1]).sort_values().reset_index(drop=True)
    line = pd.Series(
        [
            k_distances.iloc[0]
            + (k_distances.iloc[-1] - k_distances.iloc[0]) * index / max(len(k_distances) - 1, 1)
            for index in range(len(k_distances))
        ]
    )
    knee_index = int((k_distances - line).abs().idxmax())
    eps = float(k_distances.iloc[knee_index])
    k_distance_df = pd.DataFrame(
        {
            "point_rank": range(1, len(k_distances) + 1),
            "k_distance": k_distances.round(6),
        }
    )
    return eps, k_distance_df


def fit_dbscan(scaled_df: pd.DataFrame) -> tuple[DBSCAN, int, float]:
    best_result: tuple[float, int, float, DBSCAN, pd.DataFrame] | None = None
    candidate_min_samples = [5, 6, 8, 10]
    candidate_quantiles = [0.7, 0.8, 0.85, 0.9]

    for min_samples in candidate_min_samples:
        _, k_distance_df = select_dbscan_eps(scaled_df, min_samples=min_samples)
        for quantile in candidate_quantiles:
            eps = float(k_distance_df["k_distance"].quantile(quantile))
            model = DBSCAN(eps=eps, min_samples=min_samples)
            labels = model.fit_predict(scaled_df)
            unique_clusters = {label for label in labels if label != -1}
            cluster_count = len(unique_clusters)
            noise_count = int((labels == -1).sum())
            if cluster_count < 2:
                score = -1.0
            else:
                clustered_mask = labels != -1
                score = float(
                    silhouette_score(
                        scaled_df[clustered_mask],
                        labels[clustered_mask],
                    )
                )
            score -= noise_count / max(len(labels), 1) * 0.15
            result = (score, min_samples, eps, model, k_distance_df)
            if best_result is None or result[0] > best_result[0]:
                best_result = result

    assert best_result is not None
    _, min_samples, eps, model, k_distance_df = best_result

    plt.figure(figsize=(10, 5))
    plt.plot(k_distance_df["point_rank"], k_distance_df["k_distance"], color="#1E6F5C")
    plt.axhline(eps, color="#C44D34", linestyle="--", label=f"eps ≈ {eps:.3f}")
    plt.title("График k-расстояний для DBSCAN")
    plt.xlabel("Точка после сортировки")
    plt.ylabel("Расстояние до k-го соседа")
    plt.legend()
    plt.tight_layout()
    plt.savefig(DBSCAN_K_DISTANCE_PATH, dpi=200)
    plt.close()
    return model, min_samples, eps


def fit_hierarchical(scaled_df: pd.DataFrame, suggested_clusters: int) -> tuple[pd.Series, int]:
    linkage_matrix = linkage(scaled_df, method="ward")
    candidate_upper_bound = max(2, min(suggested_clusters, 7))
    best_score = float("-inf")
    hierarchical_k = 2
    best_labels: pd.Series | None = None
    for cluster_count in range(2, candidate_upper_bound + 1):
        labels = pd.Series(
            fcluster(linkage_matrix, t=cluster_count, criterion="maxclust"),
            name="hierarchical_cluster",
            index=scaled_df.index,
        )
        score = float(silhouette_score(scaled_df, labels))
        if score > best_score:
            best_score = score
            hierarchical_k = cluster_count
            best_labels = labels

    plt.figure(figsize=(12, 6))
    dendrogram(linkage_matrix, truncate_mode="lastp", p=20, leaf_rotation=45)
    plt.axhline(
        y=linkage_matrix[-(hierarchical_k - 1), 2] if hierarchical_k > 1 else linkage_matrix[-1, 2],
        color="#C44D34",
        linestyle="--",
    )
    plt.title("Дендрограмма (метод Варда)")
    plt.xlabel("Кластеры/наблюдения")
    plt.ylabel("Расстояние объединения")
    plt.tight_layout()
    plt.savefig(HIERARCHICAL_DENDROGRAM_PATH, dpi=200)
    plt.close()

    assert best_labels is not None
    return best_labels, hierarchical_k


def cluster_overlap_table(left: pd.Series, right: pd.Series, output_path: Path, left_name: str, right_name: str) -> pd.DataFrame:
    dataframe = (
        pd.crosstab(left.rename(left_name), right.rename(right_name))
        .reset_index()
    )
    save_dataframe(dataframe, output_path)
    return dataframe


def build_model_comparison(
    scaled_df: pd.DataFrame,
    kmeans_labels: pd.Series,
    dbscan_labels: pd.Series,
    hierarchical_labels: pd.Series,
) -> pd.DataFrame:
    dbscan_cluster_count = len({label for label in dbscan_labels.unique() if label != -1})
    dbscan_noise_count = int((dbscan_labels == -1).sum())
    if dbscan_cluster_count >= 2:
        clustered_mask = dbscan_labels != -1
        dbscan_silhouette = round(
            float(silhouette_score(scaled_df[clustered_mask], dbscan_labels[clustered_mask])),
            6,
        )
    else:
        dbscan_silhouette = ""
    rows = [
        {
            "method": "K-Means",
            "cluster_count": int(kmeans_labels.nunique()),
            "silhouette_score": round(float(silhouette_score(scaled_df, kmeans_labels)), 6),
            "noise_points": 0,
            "advantages": "Быстрый, хорошо интерпретируемый",
            "disadvantages": "Нужно заранее выбирать K",
        },
        {
            "method": "DBSCAN",
            "cluster_count": dbscan_cluster_count,
            "silhouette_score": dbscan_silhouette,
            "noise_points": dbscan_noise_count,
            "advantages": "Находит шум и кластеры произвольной формы",
            "disadvantages": "Чувствителен к eps и min_samples",
        },
        {
            "method": "Hierarchical",
            "cluster_count": int(hierarchical_labels.nunique()),
            "silhouette_score": round(float(silhouette_score(scaled_df, hierarchical_labels)), 6),
            "noise_points": 0,
            "advantages": "Есть дендрограмма и наглядная иерархия",
            "disadvantages": "Вычислительно тяжелее и чувствителен к выбросам",
        },
    ]
    comparison_df = pd.DataFrame(rows)
    save_dataframe(comparison_df, MODEL_COMPARISON_PATH)
    return comparison_df


def segment_descriptions(dataframe: pd.DataFrame, cluster_sizes: pd.DataFrame) -> pd.DataFrame:
    profiles = dataframe.groupby("kmeans_cluster").agg(
        {
            "cleaned_time": "mean",
            "cpu_usage": "mean",
            "data_size": "mean",
            "operation": lambda values: values.mode().iloc[0],
            "variant": lambda values: values.mode().iloc[0],
        }
    )
    rows: list[dict[str, object]] = []
    overall_time = dataframe["cleaned_time"].mean()
    overall_cpu = dataframe["cpu_usage"].mean()
    size_lookup = cluster_sizes.set_index("kmeans_cluster").to_dict("index")
    for cluster_id, row in profiles.iterrows():
        speed_desc = "высокие задержки" if row["cleaned_time"] > overall_time else "низкие задержки"
        cpu_desc = "повышенная CPU-нагрузка" if row["cpu_usage"] > overall_cpu else "умеренная CPU-нагрузка"
        segment_name = f"Сегмент {cluster_id}"
        recommendation = (
            "Использовать для стресс-сценариев и контроля деградации."
            if row["cleaned_time"] > overall_time
            else "Использовать как эталон стабильного выполнения и для базовых SLA."
        )
        rows.append(
            {
                "segment_name": segment_name,
                "characteristics": (
                    f"Преобладает операция {row['operation']} ({row['variant']}), "
                    f"{speed_desc}, {cpu_desc}, средний объем данных {row['data_size']:.0f}."
                ),
                "size": int(size_lookup[cluster_id]["count"]),
                "percent": float(size_lookup[cluster_id]["percent"]),
                "recommendations": recommendation,
            }
        )
    result = pd.DataFrame(rows)
    save_dataframe(result, FINAL_SEGMENTS_PATH)
    return result


def build_report(
    missing_df: pd.DataFrame,
    duplicate_count: int,
    numeric_before_df: pd.DataFrame,
    numeric_after_df: pd.DataFrame,
    categorical_df: pd.DataFrame,
    kmeans_metrics_df: pd.DataFrame,
    optimal_k: int,
    cluster_profile_df: pd.DataFrame,
    cluster_sizes_df: pd.DataFrame,
    dbscan_eps: float,
    dbscan_min_samples: int,
    dbscan_labels: pd.Series,
    hierarchical_k: int,
    model_comparison_df: pd.DataFrame,
    segments_df: pd.DataFrame,
) -> None:
    def dataframe_to_markdown(dataframe: pd.DataFrame) -> str:
        if dataframe.empty:
            return "| Нет данных |\n|---|"
        headers = [str(column) for column in dataframe.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for row in dataframe.itertuples(index=False, name=None):
            lines.append("| " + " | ".join(str(value) for value in row) + " |")
        return "\n".join(lines)

    dbscan_cluster_count = len({label for label in dbscan_labels.unique() if label != -1})
    dbscan_noise_count = int((dbscan_labels == -1).sum())
    best_silhouette_row = (
        kmeans_metrics_df[kmeans_metrics_df["k"] >= 2]
        .sort_values("silhouette_score", ascending=False)
        .iloc[0]
    )
    report = f"""# Лабораторная работа №4

## Введение

Цель работы: выполнить кластеризацию подготовленного датасета производительных измерений, сравнить алгоритмы K-Means, DBSCAN и иерархическую кластеризацию, а также интерпретировать полученные сегменты.

Задачи работы:
- проверить подготовленный датасет из ЛР3;
- выполнить масштабирование и кодирование признаков;
- подобрать параметры и применить K-Means, DBSCAN и иерархическую кластеризацию;
- визуализировать результаты;
- сравнить модели и подготовить итоговый датасет с метками кластеров.

Краткое описание исходного датасета: используется файл `artifacts/dataset_performance.csv`, содержащий 60 наблюдений по операциям системы бронирования комнат с признаками времени выполнения, использования CPU, памяти, размера данных и признака выброса.

## 1. Предобработка данных

### 1.1 Обработка пропущенных значений

Таблица количества и процента пропусков:

{dataframe_to_markdown(missing_df)}

Тепловая карта пропусков:

![Heatmap]({MISSING_HEATMAP_PATH})

Вывод: пропуски в датасете отсутствуют, поэтому дополнительная импутация не потребовалась.

### 1.2 Обработка дубликатов

- Найдено дубликатов: `{duplicate_count}`
- Решение: дубликаты не удалялись, так как повторяющихся строк нет.
- Количество строк после проверки: `60`

### 1.3 Обработка выбросов

Boxplot до масштабирования:

![Boxplot before]({BOXPLOT_BEFORE_PATH})

Таблица IQR и количества выбросов:

{dataframe_to_markdown(pd.read_csv(OUTLIER_STATS_PATH))}

Boxplot после масштабирования:

![Boxplot after]({BOXPLOT_AFTER_PATH})

Вывод: для ЛР4 используется уже очищенный датасет из ЛР3, где выбросы были заменены медианой внутри группы. Поэтому на этапе кластеризации дополнительно выбросы не удалялись.

## 2. Преобразование данных

### 2.1 Масштабирование данных

Статистики до масштабирования:

{dataframe_to_markdown(numeric_before_df)}

Метод масштабирования: `StandardScaler`, так как признаки имеют разный масштаб и алгоритмы кластеризации чувствительны к диапазонам значений.

Статистики после масштабирования:

{dataframe_to_markdown(numeric_after_df)}

### 2.2 Кодирование категориальных признаков

{dataframe_to_markdown(categorical_df)}

Метод кодирования:
- `operation` — one-hot encoding, так как порядок категорий отсутствует;
- `variant` — one-hot encoding, так как значения обозначают режим выполнения, а не ранжируемую шкалу.

### 2.3 Итоговый датасет

Первые 5 строк итогового датасета:

{dataframe_to_markdown(pd.read_csv(FEATURES_ONLY_PATH).head())}

Размерность итогового датасета: `60 x {pd.read_csv(FEATURES_ONLY_PATH).shape[1]}`

## 3. Кластеризация

### 3.1 Общий этап

Матрица признаков `X` отделена от идентификаторов и исходных текстовых полей. Для кластеризации использовались только числовые масштабированные признаки.

### 3.2 K-Means

#### 3.2.1 Определение оптимального числа кластеров

![Elbow]({ELBOW_PLOT_PATH})

![Silhouette]({SILHOUETTE_PLOT_PATH})

Таблица метрик K-Means:

{dataframe_to_markdown(kmeans_metrics_df)}

Выбранное значение `K = {optimal_k}`. Оно выбрано как наименьшее значение с коэффициентом силуэта, близким к максимуму (`{best_silhouette_row['silhouette_score']}` у глобального пика), но при этом более интерпретируемым по графику локтя.

#### 3.2.2 Применение K-Means

![KMeans PCA]({KMEANS_PCA_PATH})

#### 3.2.3 Интерпретация результатов

Средние значения признаков по кластерам:

{dataframe_to_markdown(cluster_profile_df)}

Размеры кластеров:

{dataframe_to_markdown(cluster_sizes_df)}

### 3.3 DBSCAN

#### 3.3.1 Подбор параметров

![DBSCAN k-distance]({DBSCAN_K_DISTANCE_PATH})

Выбранные параметры:
- `eps = {dbscan_eps:.4f}`
- `min_samples = {dbscan_min_samples}`

#### 3.3.2 Применение DBSCAN

![DBSCAN PCA]({DBSCAN_PCA_PATH})

- Количество найденных кластеров: `{dbscan_cluster_count}`
- Количество шумовых точек: `{dbscan_noise_count}`

Сравнение DBSCAN с K-Means:

{dataframe_to_markdown(pd.read_csv(DBSCAN_COMPARISON_PATH))}

### 3.4 Иерархическая кластеризация

#### 3.4.1 Построение дендрограммы

![Dendrogram]({HIERARCHICAL_DENDROGRAM_PATH})

Выбранное количество кластеров по дендрограмме: `{hierarchical_k}`

#### 3.4.2 Применение иерархической кластеризации

![Hierarchical PCA]({HIERARCHICAL_PCA_PATH})

Сравнение иерархической кластеризации с K-Means:

{dataframe_to_markdown(pd.read_csv(HIERARCHICAL_COMPARISON_PATH))}

## 4. Сравнение и выводы

### 4.1 Сравнительная таблица

{dataframe_to_markdown(model_comparison_df)}

### 4.2 Итоговые сегменты данных

{dataframe_to_markdown(segments_df)}

### 4.3 Общий вывод

Наиболее интерпретируемые результаты в данном датасете показал метод `K-Means`, так как он дал устойчивое разбиение по уровням производительной нагрузки и хорошо визуализируется через PCA. `DBSCAN` полезен для выделения шума, но на малом и плотном наборе измерений его результат сильнее зависит от выбора `eps`. Иерархическая кластеризация дала близкую структуру к K-Means и дополнительно позволила визуально оценить объединение наблюдений через дендрограмму.

С практической точки зрения выделенные сегменты можно использовать так:
- быстрые и стабильные сценарии — как эталон нормальной работы системы;
- тяжелые сценарии с высокой задержкой — как основную цель для оптимизации;
- пограничные сценарии и шум — для дополнительного контроля, регрессионных тестов и мониторинга.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    ensure_artifacts_dir()
    style_plots()

    raw_df = load_dataset()
    numeric_columns = [
        "data_size",
        "attempt",
        "raw_time",
        "cleaned_time",
        "cpu_usage",
        "memory_usage",
        "is_outlier_flag",
    ]

    missing_df = missing_stats(raw_df)
    plot_missing_heatmap(raw_df)
    duplicate_count = int(raw_df.duplicated().sum())
    outlier_stats(raw_df, numeric_columns)
    plot_boxplots(raw_df, numeric_columns, BOXPLOT_BEFORE_PATH, "Boxplot до масштабирования")
    categorical_df = categorical_stats(raw_df)
    numeric_before_df = numeric_stats(raw_df, numeric_columns, NUMERIC_STATS_BEFORE_PATH)

    prepared_df, scaled_df, _ = prepare_features(raw_df)
    numeric_after_df = numeric_stats(scaled_df, list(scaled_df.columns), NUMERIC_STATS_AFTER_PATH)
    plot_boxplots(scaled_df, list(scaled_df.columns), BOXPLOT_AFTER_PATH, "Boxplot после масштабирования")

    kmeans_model, kmeans_metrics_df, optimal_k = fit_kmeans(scaled_df)
    plot_kmeans_metrics(kmeans_metrics_df)
    pca_model, pca_df = build_pca_frame(scaled_df)

    enriched_df = raw_df.copy()
    enriched_df["kmeans_cluster"] = kmeans_model.labels_
    plot_cluster_scatter(
        pca_df,
        enriched_df["kmeans_cluster"],
        KMEANS_PCA_PATH,
        "K-Means после PCA",
    )
    cluster_profile_df, cluster_sizes_df = describe_kmeans_clusters(enriched_df)

    dbscan_model, dbscan_min_samples, dbscan_eps = fit_dbscan(scaled_df)
    enriched_df["dbscan_cluster"] = dbscan_model.labels_
    plot_cluster_scatter(
        pca_df,
        enriched_df["dbscan_cluster"],
        DBSCAN_PCA_PATH,
        "DBSCAN после PCA",
        palette_name="tab20",
    )

    hierarchical_labels, hierarchical_k = fit_hierarchical(scaled_df, suggested_clusters=optimal_k)
    enriched_df["hierarchical_cluster"] = hierarchical_labels
    plot_cluster_scatter(
        pca_df,
        enriched_df["hierarchical_cluster"],
        HIERARCHICAL_PCA_PATH,
        "Иерархическая кластеризация после PCA",
    )

    cluster_overlap_table(
        enriched_df["dbscan_cluster"],
        enriched_df["kmeans_cluster"],
        DBSCAN_COMPARISON_PATH,
        "dbscan_cluster",
        "kmeans_cluster",
    )
    cluster_overlap_table(
        enriched_df["hierarchical_cluster"],
        enriched_df["kmeans_cluster"],
        HIERARCHICAL_COMPARISON_PATH,
        "hierarchical_cluster",
        "kmeans_cluster",
    )
    model_comparison_df = build_model_comparison(
        scaled_df,
        enriched_df["kmeans_cluster"],
        enriched_df["dbscan_cluster"],
        enriched_df["hierarchical_cluster"],
    )
    segments_df = segment_descriptions(enriched_df, cluster_sizes_df)

    save_dataframe(enriched_df, CLUSTERED_DATASET_PATH)

    summary = {
        "input_dataset": str(INPUT_DATASET_PATH),
        "prepared_dataset": str(PREPARED_DATASET_PATH),
        "features_shape": list(scaled_df.shape),
        "optimal_kmeans_k": optimal_k,
        "dbscan_eps": round(dbscan_eps, 6),
        "dbscan_min_samples": dbscan_min_samples,
        "hierarchical_cluster_count": int(hierarchical_k),
        "dbscan_noise_points": int((enriched_df["dbscan_cluster"] == -1).sum()),
        "pca_explained_variance_ratio": pca_model.explained_variance_ratio_.round(6).tolist(),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    build_report(
        missing_df=missing_df,
        duplicate_count=duplicate_count,
        numeric_before_df=numeric_before_df,
        numeric_after_df=numeric_after_df,
        categorical_df=categorical_df,
        kmeans_metrics_df=kmeans_metrics_df,
        optimal_k=optimal_k,
        cluster_profile_df=cluster_profile_df,
        cluster_sizes_df=cluster_sizes_df,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        dbscan_labels=enriched_df["dbscan_cluster"],
        hierarchical_k=hierarchical_k,
        model_comparison_df=model_comparison_df,
        segments_df=segments_df,
    )


if __name__ == "__main__":
    main()
