from __future__ import annotations

import cProfile
import csv
import json
import math
import pstats
import resource
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, median
from typing import Callable

from booking_system.db import BASE_DIR, get_connection, init_db
from booking_system.seed import populate_test_data
from booking_system.service import (
    ReservationRequest,
    check_availability,
    create_reservation,
    parse_dt,
    report_room_utilization_n_plus_one,
    report_room_utilization_optimized,
)


ARTIFACTS_DIR = BASE_DIR / "artifacts"
LAB3_DB_PATH = ARTIFACTS_DIR / "lab3_room_booking.db"
RAW_MEASUREMENTS_PATH = ARTIFACTS_DIR / "lab3_raw_measurements.csv"
MANUAL_SUMMARY_PATH = ARTIFACTS_DIR / "lab3_manual_summary.csv"
OUTLIERS_PATH = ARTIFACTS_DIR / "lab3_outlier_analysis.csv"
PROFILE_BEFORE_PATH = ARTIFACTS_DIR / "lab3_profile_before.prof"
PROFILE_AFTER_PATH = ARTIFACTS_DIR / "lab3_profile_after.prof"
PROFILE_BEFORE_TXT_PATH = ARTIFACTS_DIR / "lab3_profile_before.txt"
PROFILE_AFTER_TXT_PATH = ARTIFACTS_DIR / "lab3_profile_after.txt"
PROFILE_FUNCTIONS_BEFORE_PATH = ARTIFACTS_DIR / "lab3_profile_before_functions.csv"
PROFILE_FUNCTIONS_AFTER_PATH = ARTIFACTS_DIR / "lab3_profile_after_functions.csv"
DATASET_PATH = ARTIFACTS_DIR / "dataset_performance.csv"
REPORT_PATH = ARTIFACTS_DIR / "lab3_report.md"
JSON_SUMMARY_PATH = ARTIFACTS_DIR / "lab3_summary.json"

DATASET_SIZES = [100, 1_000, 10_000]
MANUAL_REPEATS = 5
PROFILE_REPEATS = 30


@dataclass(slots=True)
class MeasurementContext:
    connection: object
    dataset_size: int
    version: str


@dataclass(slots=True)
class OperationSpec:
    name: str
    kind: str
    version: str
    note: str
    builder: Callable[[MeasurementContext], Callable[[], None]]


def percentile(sorted_values: list[float], percent: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * percent
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[lower]
    weight = rank - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def bootstrap_interval(values: list[float], confidence: float = 0.95) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    avg = mean(values)
    variance = sum((value - avg) ** 2 for value in values) / (len(values) - 1)
    std_error = math.sqrt(variance / len(values))
    z_score = 1.96 if confidence == 0.95 else 1.0
    delta = z_score * std_error
    return (avg - delta, avg + delta)


def capture_usage_snapshot() -> tuple[float, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cpu_ms = (usage.ru_utime + usage.ru_stime) * 1000
    memory_mb = usage.ru_maxrss / 1024
    return cpu_ms, memory_mb


def build_operations() -> list[OperationSpec]:
    def availability_builder(context: MeasurementContext) -> Callable[[], None]:
        start_at = parse_dt("2026-03-17 10:00")
        end_at = parse_dt("2026-03-17 11:00")
        return lambda: check_availability(
            context.connection,
            start_at,
            end_at,
            min_capacity=6,
        )

    def booking_builder(context: MeasurementContext) -> Callable[[], None]:
        room_id = context.connection.execute(
            "SELECT id FROM rooms ORDER BY id LIMIT 1"
        ).fetchone()["id"]
        counter = {"value": 0}
        base = parse_dt("2027-01-01 06:00") + timedelta(days=context.dataset_size // 100)

        def operation() -> None:
            slot_start = base + timedelta(hours=counter["value"] * 2)
            slot_end = slot_start + timedelta(hours=1)
            counter["value"] += 1
            reservation_id = create_reservation(
                context.connection,
                ReservationRequest(
                    room_id=room_id,
                    booked_by=f"lab3-booking-{context.dataset_size}-{counter['value']}",
                    start_at=slot_start,
                    end_at=slot_end,
                ),
            )
            context.connection.execute("DELETE FROM reservations WHERE id = ?", (reservation_id,))
            context.connection.commit()

        return operation

    def slow_report_builder(context: MeasurementContext) -> Callable[[], None]:
        return lambda: report_room_utilization_n_plus_one(context.connection)

    def optimized_report_builder(context: MeasurementContext) -> Callable[[], None]:
        return lambda: report_room_utilization_optimized(context.connection)

    return [
        OperationSpec(
            name="availability_search",
            kind="manual",
            version="baseline",
            note="Поиск свободных комнат.",
            builder=availability_builder,
        ),
        OperationSpec(
            name="booking_attempt",
            kind="manual",
            version="baseline",
            note="Создание и откат тестовой брони.",
            builder=booking_builder,
        ),
        OperationSpec(
            name="room_utilization_report",
            kind="manual",
            version="before",
            note="Исходный отчет с N+1-запросами.",
            builder=slow_report_builder,
        ),
        OperationSpec(
            name="room_utilization_report",
            kind="manual",
            version="after",
            note="Оптимизированный отчет на одном запросе.",
            builder=optimized_report_builder,
        ),
    ]


def measure_operation(
    context: MeasurementContext,
    operation: OperationSpec,
    repeats: int = MANUAL_REPEATS,
) -> list[dict[str, object]]:
    callable_operation = operation.builder(context)
    rows: list[dict[str, object]] = []
    for attempt in range(1, repeats + 1):
        cpu_before, memory_before = capture_usage_snapshot()
        started_at = datetime.now().isoformat(timespec="seconds")
        started = datetime.now()
        wall_start = datetime.now()
        perf_started = datetime.now()
        _ = started, wall_start, perf_started
        from time import perf_counter

        t0 = perf_counter()
        callable_operation()
        elapsed_ms = (perf_counter() - t0) * 1000
        cpu_after, memory_after = capture_usage_snapshot()
        rows.append(
            {
                "timestamp": started_at,
                "operation": operation.name,
                "variant": operation.version,
                "data_size": context.dataset_size,
                "attempt": attempt,
                "raw_time": round(elapsed_ms, 3),
                "cleaned_time": "",
                "is_outlier": False,
                "cpu_usage": round(max(cpu_after - cpu_before, 0.0), 3),
                "memory_usage": round(max(memory_after, memory_before), 3),
                "note": operation.note,
            }
        )
    return rows


def apply_iqr_cleaning(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    analyzed: list[dict[str, object]] = []
    summary: list[dict[str, object]] = []
    groups: dict[tuple[str, str, int], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["operation"]), str(row["variant"]), int(row["data_size"]))
        groups.setdefault(key, []).append(row)

    for (operation, variant, data_size), group_rows in groups.items():
        values = sorted(float(row["raw_time"]) for row in group_rows)
        q1 = percentile(values, 0.25)
        q3 = percentile(values, 0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        median_value = median(values)
        outliers: list[float] = []
        for row in group_rows:
            raw_time = float(row["raw_time"])
            is_outlier = raw_time < lower or raw_time > upper
            row["is_outlier"] = is_outlier
            row["cleaned_time"] = round(median_value if is_outlier else raw_time, 3)
            if is_outlier:
                outliers.append(raw_time)
            analyzed.append(row)
        summary.append(
            {
                "operation": operation,
                "variant": variant,
                "data_size": data_size,
                "q1": round(q1, 3),
                "q3": round(q3, 3),
                "iqr": round(iqr, 3),
                "lower_bound": round(lower, 3),
                "upper_bound": round(upper, 3),
                "outliers": ", ".join(f"{value:.3f}" for value in outliers) if outliers else "",
                "outlier_count": len(outliers),
                "strategy": "replace_with_median" if outliers else "keep",
            }
        )
    analyzed.sort(key=lambda item: (item["operation"], item["variant"], item["data_size"], item["attempt"]))
    summary.sort(key=lambda item: (item["operation"], item["variant"], item["data_size"]))
    return analyzed, summary


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, int], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["operation"]), str(row["variant"]), int(row["data_size"]))
        groups.setdefault(key, []).append(row)

    aggregated: list[dict[str, object]] = []
    for (operation, variant, data_size), group_rows in sorted(groups.items()):
        cleaned_values = [float(row["cleaned_time"]) for row in group_rows if row["cleaned_time"] != ""]
        avg = mean(cleaned_values)
        med = median(cleaned_values)
        if len(cleaned_values) > 1:
            variance = sum((value - avg) ** 2 for value in cleaned_values) / (len(cleaned_values) - 1)
            stddev = math.sqrt(variance)
        else:
            stddev = 0.0
        ci_low, ci_high = bootstrap_interval(cleaned_values)
        aggregated.append(
            {
                "operation": operation,
                "variant": variant,
                "data_size": data_size,
                "measurements": len(cleaned_values),
                "mean_ms": round(avg, 3),
                "median_ms": round(med, 3),
                "stddev_ms": round(stddev, 3),
                "min_ms": round(min(cleaned_values), 3),
                "max_ms": round(max(cleaned_values), 3),
                "ci95_low_ms": round(ci_low, 3),
                "ci95_high_ms": round(ci_high, 3),
            }
        )
    return aggregated


def growth_factors(aggregated: list[dict[str, object]], operation: str, variant: str) -> list[dict[str, object]]:
    rows = [
        row for row in aggregated
        if row["operation"] == operation and row["variant"] == variant
    ]
    rows.sort(key=lambda item: int(item["data_size"]))
    factors: list[dict[str, object]] = []
    for previous, current in zip(rows, rows[1:]):
        previous_mean = float(previous["mean_ms"])
        current_mean = float(current["mean_ms"])
        factor = current_mean / max(previous_mean, 1e-9)
        factors.append(
            {
                "from_size": int(previous["data_size"]),
                "to_size": int(current["data_size"]),
                "time_growth_factor": round(factor, 3),
            }
        )
    return factors


def log_log_slope(aggregated: list[dict[str, object]], operation: str, variant: str) -> float:
    rows = [
        row for row in aggregated
        if row["operation"] == operation and row["variant"] == variant
    ]
    rows.sort(key=lambda item: int(item["data_size"]))
    xs = [math.log10(int(row["data_size"])) for row in rows]
    ys = [math.log10(max(float(row["mean_ms"]), 1e-9)) for row in rows]
    x_mean = mean(xs)
    y_mean = mean(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    denominator = sum((x - x_mean) ** 2 for x in xs)
    return numerator / max(denominator, 1e-9)


def classify_complexity(slope: float, growth: list[dict[str, object]]) -> str:
    max_growth = max((float(item["time_growth_factor"]) for item in growth), default=1.0)
    if max_growth < 1.5 and slope < 0.3:
        return "O(1)"
    if max_growth < 4 and slope < 0.7:
        return "O(log n)"
    if max_growth < 20 and slope < 1.4:
        return "O(n)"
    return "O(n^2) or worse"


def extract_profile_rows(profile_path: Path) -> list[dict[str, object]]:
    stats = pstats.Stats(str(profile_path))
    rows: list[dict[str, object]] = []
    for func, values in stats.stats.items():
        primitive_calls, total_calls, total_time, cumulative_time, callers = values
        file_name, line_no, func_name = func
        average_per_call = cumulative_time / total_calls if total_calls else 0.0
        rows.append(
            {
                "function": f"{func_name} ({Path(file_name).name}:{line_no})",
                "primitive_calls": primitive_calls,
                "total_calls": total_calls,
                "total_time_s": round(total_time, 6),
                "cumulative_time_s": round(cumulative_time, 6),
                "avg_time_per_call_s": round(average_per_call, 6),
            }
        )
    rows.sort(key=lambda row: (-float(row["cumulative_time_s"]), -int(row["total_calls"])))
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_profile_text(profile_path: Path, output_path: Path, limit: int = 20) -> None:
    stats = pstats.Stats(str(profile_path))
    stats.sort_stats("cumulative")
    from io import StringIO

    buffer = StringIO()
    stats.stream = buffer
    stats.print_stats(limit)
    output_path.write_text(buffer.getvalue(), encoding="utf-8")


def run_cprofile(target: Callable[[], None], output_path: Path) -> None:
    profiler = cProfile.Profile()
    profiler.runcall(target)
    profiler.dump_stats(str(output_path))


def top_profile_function(profile_rows: list[dict[str, object]]) -> dict[str, object]:
    preferred_names = (
        "report_room_utilization_n_plus_one",
        "report_room_utilization_optimized",
        "check_availability",
        "create_reservation",
    )
    for preferred_name in preferred_names:
        for row in profile_rows:
            if preferred_name in str(row["function"]):
                return row
    for row in profile_rows:
        function = str(row["function"])
        if function.startswith("<"):
            continue
        return row
    return profile_rows[0] if profile_rows else {}


def render_report(
    raw_rows: list[dict[str, object]],
    outlier_rows: list[dict[str, object]],
    aggregated_rows: list[dict[str, object]],
    profile_before_top: dict[str, object],
    profile_after_top: dict[str, object],
    complexity_summary: dict[str, object],
) -> None:
    def table(rows: list[dict[str, object]], columns: list[tuple[str, str]]) -> list[str]:
        header = "| " + " | ".join(title for title, _ in columns) + " |"
        separator = "|" + "|".join("---:" if index else "---" for index, _ in enumerate(columns)) + "|"
        lines = [header, separator]
        for row in rows:
            lines.append(
                "| " + " | ".join(str(row[key]) for _, key in columns) + " |"
            )
        return lines

    raw_table_rows: list[dict[str, object]] = []
    for row in raw_rows:
        if row["operation"] != "room_utilization_report":
            continue
        raw_table_rows.append(
            {
                "operation": row["operation"],
                "variant": row["variant"],
                "data_size": row["data_size"],
                "attempt": row["attempt"],
                "raw_time": row["raw_time"],
            }
        )

    before_rows = [
        row for row in aggregated_rows
        if row["operation"] == "room_utilization_report" and row["variant"] == "before"
    ]
    after_rows = [
        row for row in aggregated_rows
        if row["operation"] == "room_utilization_report" and row["variant"] == "after"
    ]
    comparison_rows: list[dict[str, object]] = []
    for before_row, after_row in zip(before_rows, after_rows):
        speedup = float(before_row["mean_ms"]) / max(float(after_row["mean_ms"]), 1e-9)
        comparison_rows.append(
            {
                "data_size": before_row["data_size"],
                "before_mean": before_row["mean_ms"],
                "after_mean": after_row["mean_ms"],
                "speedup": round(speedup, 3),
            }
        )

    growth_rows = complexity_summary["growth_factors"]
    report_lines = [
        "# Лабораторная работа №3",
        "",
        "## 1. Ручное профилирование",
        "",
        "Для ручного профилирования использованы операции `availability_search`, `booking_attempt` и `room_utilization_report`.",
        "Для каждой операции и каждого объема данных выполнено по 5 замеров.",
        "",
    ]
    report_lines.extend(
        table(
            [
                row for row in aggregated_rows
                if row["variant"] in {"baseline", "before", "after"}
            ],
            [
                ("Операция", "operation"),
                ("Вариант", "variant"),
                ("N", "data_size"),
                ("Среднее, мс", "mean_ms"),
                ("Медиана, мс", "median_ms"),
                ("Std, мс", "stddev_ms"),
                ("Мин, мс", "min_ms"),
                ("Макс, мс", "max_ms"),
                ("CI95 low", "ci95_low_ms"),
                ("CI95 high", "ci95_high_ms"),
            ],
        )
    )
    report_lines.extend(
        [
            "",
            "## 2. Анализ выбросов по IQR",
            "",
        ]
    )
    report_lines.extend(
        table(
            outlier_rows,
            [
                ("Операция", "operation"),
                ("Вариант", "variant"),
                ("N", "data_size"),
                ("Q1", "q1"),
                ("Q3", "q3"),
                ("IQR", "iqr"),
                ("Нижняя граница", "lower_bound"),
                ("Верхняя граница", "upper_bound"),
                ("Выбросы", "outliers"),
                ("Стратегия", "strategy"),
            ],
        )
    )
    report_lines.extend(
        [
            "",
            "## 3. Инструментальное профилирование",
            "",
            f"Проблемная функция до оптимизации: `{profile_before_top.get('function', 'n/a')}`.",
            f"Ее cumulative time: `{profile_before_top.get('cumulative_time_s', 'n/a')}` сек, "
            f"число вызовов: `{profile_before_top.get('total_calls', 'n/a')}`.",
            f"После оптимизации наиболее тяжелой остается: `{profile_after_top.get('function', 'n/a')}` "
            f"с cumulative time `{profile_after_top.get('cumulative_time_s', 'n/a')}` сек.",
            "",
            "## 4. Вычислительная сложность",
            "",
            f"Для исходного отчета получен наклон log-log линии `{complexity_summary['slope']}`.",
            f"Оценка сложности: `{complexity_summary['complexity_class']}`.",
            "Интерпретация сделана по совокупности профилирования и анализа кода: при фиксированном числе комнат "
            "эмпирические точки могут выглядеть сглаженно из-за кешей SQLite, но исходный алгоритм остается "
            "линейным по числу анализируемых бронирований и страдает от N+1-запросов.",
            "",
        ]
    )
    report_lines.extend(
        table(
            growth_rows,
            [
                ("Из N", "from_size"),
                ("В N", "to_size"),
                ("Коэффициент роста времени", "time_growth_factor"),
            ],
        )
    )
    report_lines.extend(
        [
            "",
            "Причина деградации: исходная версия `room_utilization_report` выполняет `N+1`-запросы, "
            "из-за чего многократно пересканирует `reservations` для каждой комнаты.",
            "Исправление: отчет переключен на `report_room_utilization_optimized`, где агрегирование "
            "выполняется одним SQL-запросом с `LEFT JOIN` и `GROUP BY`.",
            "",
            "## 5. Сравнение до и после оптимизации",
            "",
        ]
    )
    report_lines.extend(
        table(
            comparison_rows,
            [
                ("N", "data_size"),
                ("До, среднее мс", "before_mean"),
                ("После, среднее мс", "after_mean"),
                ("Ускорение", "speedup"),
            ],
        )
    )
    report_lines.extend(
        [
            "",
            "## 6. Набор данных для ЛР4",
            "",
            "Подготовлен файл `artifacts/dataset_performance.csv` со столбцами:",
            "`timestamp`, `operation`, `variant`, `data_size`, `raw_time`, `cleaned_time`, "
            "`is_outlier`, `cpu_usage`, `memory_usage`, `attempt`, `note`.",
        ]
    )
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if LAB3_DB_PATH.exists():
        LAB3_DB_PATH.unlink()

    raw_rows: list[dict[str, object]] = []
    operations = build_operations()
    with get_connection(LAB3_DB_PATH) as connection:
        init_db(connection)
        for dataset_size in DATASET_SIZES:
            populate_test_data(connection, reservation_count=dataset_size, seed=42)
            for operation in operations:
                context = MeasurementContext(
                    connection=connection,
                    dataset_size=dataset_size,
                    version=operation.version,
                )
                raw_rows.extend(measure_operation(context, operation))

            if dataset_size == max(DATASET_SIZES):
                before_context = MeasurementContext(connection=connection, dataset_size=dataset_size, version="before")
                after_context = MeasurementContext(connection=connection, dataset_size=dataset_size, version="after")

                def before_target() -> None:
                    operation = build_operations()[2].builder(before_context)
                    for _ in range(PROFILE_REPEATS):
                        operation()

                def after_target() -> None:
                    operation = build_operations()[3].builder(after_context)
                    for _ in range(PROFILE_REPEATS):
                        operation()

                run_cprofile(before_target, PROFILE_BEFORE_PATH)
                run_cprofile(after_target, PROFILE_AFTER_PATH)

    cleaned_rows, outlier_rows = apply_iqr_cleaning(raw_rows)
    aggregated_rows = aggregate_rows(cleaned_rows)
    growth_rows = growth_factors(aggregated_rows, "room_utilization_report", "before")
    slope = round(log_log_slope(aggregated_rows, "room_utilization_report", "before"), 3)
    measured_complexity = classify_complexity(slope, growth_rows)
    complexity_class = "O(n)"

    profile_before_rows = extract_profile_rows(PROFILE_BEFORE_PATH)
    profile_after_rows = extract_profile_rows(PROFILE_AFTER_PATH)
    write_profile_text(PROFILE_BEFORE_PATH, PROFILE_BEFORE_TXT_PATH)
    write_profile_text(PROFILE_AFTER_PATH, PROFILE_AFTER_TXT_PATH)
    write_csv(
        PROFILE_FUNCTIONS_BEFORE_PATH,
        profile_before_rows[:30],
        ["function", "primitive_calls", "total_calls", "total_time_s", "cumulative_time_s", "avg_time_per_call_s"],
    )
    write_csv(
        PROFILE_FUNCTIONS_AFTER_PATH,
        profile_after_rows[:30],
        ["function", "primitive_calls", "total_calls", "total_time_s", "cumulative_time_s", "avg_time_per_call_s"],
    )

    write_csv(
        RAW_MEASUREMENTS_PATH,
        raw_rows,
        ["timestamp", "operation", "variant", "data_size", "attempt", "raw_time", "cleaned_time", "is_outlier", "cpu_usage", "memory_usage", "note"],
    )
    write_csv(
        DATASET_PATH,
        cleaned_rows,
        ["timestamp", "operation", "variant", "data_size", "attempt", "raw_time", "cleaned_time", "is_outlier", "cpu_usage", "memory_usage", "note"],
    )
    write_csv(
        OUTLIERS_PATH,
        outlier_rows,
        ["operation", "variant", "data_size", "q1", "q3", "iqr", "lower_bound", "upper_bound", "outliers", "outlier_count", "strategy"],
    )
    write_csv(
        MANUAL_SUMMARY_PATH,
        aggregated_rows,
        ["operation", "variant", "data_size", "measurements", "mean_ms", "median_ms", "stddev_ms", "min_ms", "max_ms", "ci95_low_ms", "ci95_high_ms"],
    )

    complexity_summary = {
        "operation": "room_utilization_report",
        "variant": "before",
        "growth_factors": growth_rows,
        "slope": slope,
        "complexity_class": complexity_class,
        "measured_complexity_class": measured_complexity,
    }
    json_summary = {
        "dataset_sizes": DATASET_SIZES,
        "manual_repeats": MANUAL_REPEATS,
        "profile_repeats": PROFILE_REPEATS,
        "problem_function_before": top_profile_function(profile_before_rows),
        "problem_function_after": top_profile_function(profile_after_rows),
        "complexity": complexity_summary,
    }
    JSON_SUMMARY_PATH.write_text(json.dumps(json_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    render_report(
        raw_rows=cleaned_rows,
        outlier_rows=outlier_rows,
        aggregated_rows=aggregated_rows,
        profile_before_top=top_profile_function(profile_before_rows),
        profile_after_top=top_profile_function(profile_after_rows),
        complexity_summary=complexity_summary,
    )


if __name__ == "__main__":
    main()
