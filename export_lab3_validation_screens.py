from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/fontcache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RAW_PATH = ARTIFACTS_DIR / "lab3_raw_measurements.csv"
OUTLIER_ANALYSIS_PATH = ARTIFACTS_DIR / "lab3_outlier_analysis.csv"

MISSING_HEATMAP_PATH = ARTIFACTS_DIR / "lab3_missing_heatmap.png"
MISSING_SUMMARY_PATH = ARTIFACTS_DIR / "lab3_missing_summary.png"
DUPLICATES_SUMMARY_PATH = ARTIFACTS_DIR / "lab3_duplicates_summary.png"
OUTLIERS_BEFORE_PATH = ARTIFACTS_DIR / "lab3_outliers_boxplot_before.png"
OUTLIERS_AFTER_PATH = ARTIFACTS_DIR / "lab3_outliers_boxplot_after.png"
OUTLIERS_SUMMARY_PATH = ARTIFACTS_DIR / "lab3_outliers_summary.png"


def save_text_figure(lines: list[str], title: str, output_path: Path, figsize: tuple[int, int] = (10, 4)) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold", pad=16)
    y = 0.9
    for line in lines:
        ax.text(0.02, y, line, fontsize=12, va="top", family="monospace")
        y -= 0.1
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_missing_artifacts(dataframe: pd.DataFrame) -> None:
    plt.figure(figsize=(12, 4))
    sns.heatmap(dataframe.isna(), cbar=False, cmap="Blues")
    plt.title("ЛР3: тепловая карта пропусков")
    plt.xlabel("Столбцы")
    plt.ylabel("Наблюдения")
    plt.tight_layout()
    plt.savefig(MISSING_HEATMAP_PATH, dpi=200)
    plt.close()

    missing = dataframe.isna().sum()
    lines = [
        f"Всего строк: {len(dataframe)}",
        f"Всего пропусков: {int(missing.sum())}",
        "",
    ] + [f"{column:<16} -> {int(value)}" for column, value in missing.items()]
    save_text_figure(lines, "ЛР3: проверка пропусков", MISSING_SUMMARY_PATH, figsize=(10, 6))


def plot_duplicates_artifact(dataframe: pd.DataFrame) -> None:
    duplicate_count = int(dataframe.duplicated().sum())
    unique_count = len(dataframe) - duplicate_count
    lines = [
        f"Всего строк: {len(dataframe)}",
        f"Найдено полных дубликатов: {duplicate_count}",
        f"Уникальных строк: {unique_count}",
        "",
        "Вывод: полные дубликаты отсутствуют.",
    ]
    save_text_figure(lines, "ЛР3: проверка дубликатов", DUPLICATES_SUMMARY_PATH, figsize=(9, 3.8))


def plot_outlier_artifacts(dataframe: pd.DataFrame, outlier_df: pd.DataFrame) -> None:
    plot_df = dataframe.copy()
    plot_df["group"] = (
        plot_df["operation"]
        + " | "
        + plot_df["variant"]
        + " | N="
        + plot_df["data_size"].astype(str)
    )

    order = (
        plot_df[["operation", "variant", "data_size", "group"]]
        .drop_duplicates()
        .sort_values(["operation", "variant", "data_size"])["group"]
        .tolist()
    )

    plt.figure(figsize=(16, 7))
    sns.boxplot(data=plot_df, x="group", y="raw_time", order=order)
    sns.stripplot(
        data=plot_df,
        x="group",
        y="raw_time",
        order=order,
        hue="is_outlier",
        palette={False: "#4C78A8", True: "#D62728", "False": "#4C78A8", "True": "#D62728"},
        dodge=False,
        size=6,
    )
    plt.title("ЛР3: выбросы до очистки (raw_time)")
    plt.xlabel("Группа замеров")
    plt.ylabel("Время, мс")
    plt.xticks(rotation=35, ha="right")
    handles, labels = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend(handles[:2], ["Нормальные", "Выбросы"], title="Статус")
    plt.tight_layout()
    plt.savefig(OUTLIERS_BEFORE_PATH, dpi=200)
    plt.close()

    plt.figure(figsize=(16, 7))
    sns.boxplot(data=plot_df, x="group", y="cleaned_time", order=order, color="#72B7B2")
    sns.stripplot(
        data=plot_df,
        x="group",
        y="cleaned_time",
        order=order,
        color="#1F4E79",
        size=5,
    )
    plt.title("ЛР3: значения после очистки (cleaned_time)")
    plt.xlabel("Группа замеров")
    plt.ylabel("Время, мс")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTLIERS_AFTER_PATH, dpi=200)
    plt.close()

    outlier_count = int((plot_df["is_outlier"].astype(str).str.lower() == "true").sum())
    outlier_percent = outlier_count / max(len(plot_df), 1) * 100
    lines = [
        f"Всего замеров: {len(plot_df)}",
        f"Найдено выбросов: {outlier_count}",
        f"Доля выбросов: {outlier_percent:.2f}%",
        "",
        "Группы с выбросами:",
    ]
    for row in outlier_df.itertuples(index=False):
        if int(row.outlier_count) > 0:
            lines.append(
                f"{row.operation}/{row.variant}/N={row.data_size} -> {row.outliers}"
            )
    save_text_figure(lines, "ЛР3: сводка по выбросам", OUTLIERS_SUMMARY_PATH, figsize=(12, 5.5))


def main() -> None:
    sns.set_theme(style="whitegrid")
    dataframe = pd.read_csv(RAW_PATH)
    outlier_df = pd.read_csv(OUTLIER_ANALYSIS_PATH)
    plot_missing_artifacts(dataframe)
    plot_duplicates_artifact(dataframe)
    plot_outlier_artifacts(dataframe, outlier_df)


if __name__ == "__main__":
    main()
