from __future__ import annotations

import csv
import json
import math
import resource
import sqlite3
import tracemalloc
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

from booking_system.db import BASE_DIR, DB_PATH, get_connection, init_db
from booking_system.seed import populate_test_data
from booking_system.service import (
    ReservationRequest,
    check_availability,
    create_reservation,
    parse_dt,
    report_room_utilization_n_plus_one,
    report_room_utilization_optimized,
)


RESULTS_DIR = BASE_DIR / "artifacts"
JSON_PATH = RESULTS_DIR / "benchmark_results.json"
CSV_PATH = RESULTS_DIR / "benchmark_results.csv"
REPORT_PATH = RESULTS_DIR / "performance_report.md"
SUMMARY_PATH = RESULTS_DIR / "system_characteristics.json"
BENCHMARK_DB_PATH = RESULTS_DIR / "benchmark_room_booking.db"
DATASET_SIZES = [1_000, 5_000, 10_000]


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


def measure(
    dataset_size: int,
    label: str,
    func,
    iterations: int = 10,
    notes: str = "",
) -> dict[str, float | int | str]:
    samples: list[float] = []
    tracemalloc.start()
    cpu_start = process_time()
    wall_start = perf_counter()
    started_at = datetime.now()
    for _ in range(iterations):
        iteration_start = perf_counter()
        func()
        samples.append((perf_counter() - iteration_start) * 1000)
    finished_at = datetime.now()
    total_wall_seconds = perf_counter() - wall_start
    cpu_ms = (process_time() - cpu_start) * 1000
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sorted_samples = sorted(samples)
    avg_ms = mean(samples)
    throughput = iterations / max(total_wall_seconds, 1e-9)
    stddev = math.sqrt(sum((value - avg_ms) ** 2 for value in samples) / len(samples))
    return {
        "dataset_size": dataset_size,
        "operation": label,
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "iterations": iterations,
        "avg_ms": round(avg_ms, 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
        "p50_ms": round(percentile(sorted_samples, 0.50), 3),
        "p95_ms": round(percentile(sorted_samples, 0.95), 3),
        "p99_ms": round(percentile(sorted_samples, 0.99), 3),
        "stddev_ms": round(stddev, 3),
        "throughput_ops_sec": round(throughput, 3),
        "cpu_ms": round(cpu_ms, 3),
        "peak_memory_kb": round(peak_memory / 1024, 3),
        "notes": notes,
    }


def persist_results(connection, results: list[dict[str, float | int | str]]) -> None:
    connection.execute("DELETE FROM metrics_runs")
    connection.executemany(
        """
        INSERT INTO metrics_runs (
            scenario,
            dataset_size,
            started_at,
            finished_at,
            iterations,
            avg_ms,
            min_ms,
            max_ms,
            p50_ms,
            p95_ms,
            p99_ms,
            stddev_ms,
            throughput_ops,
            cpu_ms,
            peak_memory_kb,
            notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                f"{row['operation']}@{row['dataset_size']}",
                row["dataset_size"],
                row["started_at"],
                row["finished_at"],
                row["iterations"],
                row["avg_ms"],
                row["min_ms"],
                row["max_ms"],
                row["p50_ms"],
                row["p95_ms"],
                row["p99_ms"],
                row["stddev_ms"],
                row["throughput_ops_sec"],
                row["cpu_ms"],
                row["peak_memory_kb"],
                row["notes"],
            )
            for row in results
        ],
    )
    connection.commit()


def measure_db_connection_latency(samples: int = 10) -> dict[str, float | int]:
    timings: list[float] = []
    for _ in range(samples):
        started = perf_counter()
        connection = sqlite3.connect(DB_PATH, check_same_thread=False)
        connection.execute("SELECT 1").fetchone()
        connection.close()
        timings.append((perf_counter() - started) * 1000)
    sorted_timings = sorted(timings)
    return {
        "samples": samples,
        "avg_ms": round(mean(timings), 3),
        "min_ms": round(min(timings), 3),
        "max_ms": round(max(timings), 3),
        "p95_ms": round(percentile(sorted_timings, 0.95), 3),
    }


def measure_availability(samples: int = 20) -> dict[str, float | int]:
    success_count = 0
    for _ in range(samples):
        try:
            connection = sqlite3.connect(DB_PATH, check_same_thread=False)
            connection.execute("SELECT 1").fetchone()
            connection.close()
            success_count += 1
        except sqlite3.Error:
            pass
    return {
        "samples": samples,
        "successful_probes": success_count,
        "availability_percent": round((success_count / max(samples, 1)) * 100, 3),
    }


def measure_reliability(connection, iterations: int = 10) -> dict[str, float | int]:
    room_id = connection.execute("SELECT id FROM rooms ORDER BY id LIMIT 1").fetchone()["id"]
    successful_scenarios = 0
    unexpected_failures = 0
    recovery_times: list[float] = []
    suite_started = perf_counter()

    for index in range(iterations):
        slot_start = parse_dt("2028-01-01 08:00") + timedelta(hours=index * 3)
        slot_end = slot_start + timedelta(hours=1)
        try:
            reservation_id = create_reservation(
                connection,
                ReservationRequest(
                    room_id=room_id,
                    booked_by=f"reliability-user-{index}",
                    start_at=slot_start,
                    end_at=slot_end,
                ),
            )
            conflict_rejected = False
            try:
                connection.execute(
                    """
                    INSERT INTO reservations (room_id, booked_by, start_at, end_at, status)
                    VALUES (?, ?, ?, ?, 'active')
                    """,
                    (
                        room_id,
                        f"reliability-conflict-{index}",
                        (slot_start + timedelta(minutes=10)).isoformat(timespec="minutes"),
                        (slot_end + timedelta(minutes=10)).isoformat(timespec="minutes"),
                    ),
                )
                connection.commit()
            except sqlite3.IntegrityError:
                connection.rollback()
                conflict_rejected = True

            recovery_started = perf_counter()
            connection.execute("SELECT COUNT(*) FROM rooms").fetchone()
            recovery_times.append((perf_counter() - recovery_started) * 1000)

            connection.execute(
                "UPDATE reservations SET status = 'cancelled' WHERE id = ?",
                (reservation_id,),
            )
            connection.commit()

            if conflict_rejected:
                successful_scenarios += 1
            else:
                unexpected_failures += 1
        except Exception:
            connection.rollback()
            unexpected_failures += 1

    total_elapsed_ms = (perf_counter() - suite_started) * 1000
    mtbf_ms = total_elapsed_ms if unexpected_failures == 0 else total_elapsed_ms / unexpected_failures
    mttr_ms = mean(recovery_times) if recovery_times else 0.0
    success_probability = successful_scenarios / max(iterations, 1)
    return {
        "iterations": iterations,
        "successful_scenarios": successful_scenarios,
        "unexpected_failures": unexpected_failures,
        "success_probability": round(success_probability, 3),
        "reliability_percent": round(success_probability * 100, 3),
        "observed_mtbf_ms": round(mtbf_ms, 3),
        "observed_mttr_ms": round(mttr_ms, 3),
    }


def measure_resource_efficiency(results: list[dict[str, float | int | str]]) -> dict[str, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "max_cpu_ms": round(max(float(row["cpu_ms"]) for row in results), 3),
        "max_memory_kb": round(max(float(row["peak_memory_kb"]) for row in results), 3),
        "io_input_blocks": float(usage.ru_inblock),
        "io_output_blocks": float(usage.ru_oublock),
        "network_bandwidth_kb_s": 0.0,
    }


def write_outputs(
    results: list[dict[str, float | int | str]],
    room_count: int,
    cancelled_share: float,
    system_summary: dict[str, dict[str, float | int]],
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(system_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "dataset_size",
            "operation",
            "started_at",
            "finished_at",
            "iterations",
            "avg_ms",
            "min_ms",
            "max_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "stddev_ms",
            "throughput_ops_sec",
            "cpu_ms",
            "peak_memory_kb",
            "notes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    lines: list[str] = []
    for dataset_size in DATASET_SIZES:
        lines.append(f"### Набор данных: {dataset_size} броней")
        lines.append(
            "| Операция | avg, мс | min, мс | max, мс | p95, мс | p99, мс | stddev, мс | throughput, ops/s | CPU, мс | peak RAM, KB |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in [item for item in results if item["dataset_size"] == dataset_size]:
            lines.append(
                f"| {row['operation']} | {row['avg_ms']} | {row['min_ms']} | {row['max_ms']} | "
                f"{row['p95_ms']} | {row['p99_ms']} | {row['stddev_ms']} | {row['throughput_ops_sec']} | "
                f"{row['cpu_ms']} | {row['peak_memory_kb']} |"
            )
        lines.append("")

    comparison_lines: list[str] = [
        "| Объем данных | avg slow, мс | avg fast, мс | Ускорение | throughput slow | throughput fast | CPU slow, мс | CPU fast, мс | RAM slow, KB | RAM fast, KB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset_size in DATASET_SIZES:
        slow_row = next(
            row for row in results
            if row["dataset_size"] == dataset_size and row["operation"] == "slow_report_n_plus_one"
        )
        fast_row = next(
            row for row in results
            if row["dataset_size"] == dataset_size and row["operation"] == "optimized_report"
        )
        comparison_lines.append(
            f"| {dataset_size} | {slow_row['avg_ms']} | {fast_row['avg_ms']} | "
            f"{round(float(slow_row['avg_ms']) / max(float(fast_row['avg_ms']), 0.001), 2)}x | "
            f"{slow_row['throughput_ops_sec']} | {fast_row['throughput_ops_sec']} | "
            f"{slow_row['cpu_ms']} | {fast_row['cpu_ms']} | "
            f"{slow_row['peak_memory_kb']} | {fast_row['peak_memory_kb']} |"
        )

    slow_10k = next(
        row for row in results
        if row["dataset_size"] == 10_000 and row["operation"] == "slow_report_n_plus_one"
    )
    fast_10k = next(
        row for row in results
        if row["dataset_size"] == 10_000 and row["operation"] == "optimized_report"
    )
    ratio = round(float(slow_10k["avg_ms"]) / max(float(fast_10k["avg_ms"]), 0.001), 2)
    max_throughput = max(float(row["throughput_ops_sec"]) for row in results)
    max_memory = float(system_summary["resource_efficiency"]["max_memory_kb"])
    db_connection = system_summary["db_connection_latency"]
    availability = system_summary["availability"]
    reliability = system_summary["reliability"]
    resources = system_summary["resource_efficiency"]
    report = f"""# Отчет по тестированию производительности

## 1. Назначение системы
Система решает задачу бронирования переговорных и рабочих комнат в офисе или коворкинге. Пользователь может проверить доступность комнаты на нужный интервал, создать бронь, отменить ее и посмотреть отчет по загрузке помещений.

## 2. Модель данных
В системе используются следующие сущности:
- `rooms`: комната (`id`, `name`, `capacity`, `floor`, `has_projector`);
- `reservations`: бронирование (`id`, `room_id`, `booked_by`, `start_at`, `end_at`, `status`, `created_at`);
- `metrics_runs`: результаты benchmark-запусков (`scenario`, `dataset_size`, `avg_ms`, `p95_ms`, `throughput_ops`, `cpu_ms`, `peak_memory_kb` и др.).

Хранилище данных: `SQLite`.
Интерфейс: `Streamlit`.

## 3. Реализованные функции системы
- проверка доступности комнат по времени и вместимости;
- создание бронирования;
- отмена активного бронирования;
- просмотр активных броней;
- построение отчета по загрузке комнат;
- генерация тестовых данных;
- запуск benchmark и сохранение результатов в файлы и БД.

## 4. Конфликтные ситуации в системе
- попытка забронировать уже занятую комнату на пересекающийся интервал;
- попытка отменить несуществующую или уже отмененную бронь;
- ввод некорректного диапазона времени, где `end_at <= start_at`;
- рост времени построения отчетов при увеличении числа комнат и броней.

## 5. Преднамеренная проблема производительности
В отчете по загрузке комнат намеренно реализована проблема `N+1`. Сначала из таблицы `rooms` выбирается список помещений, затем для каждой комнаты выполняются отдельные SQL-запросы на подсчет количества активных броней и суммарных часов занятости. Это приводит к лишним обращениям к БД и деградации производительности.

## 6. Подготовка тестовых данных
- количество комнат: {room_count};
- объемы тестовых наборов: 1 000, 5 000 и 10 000 броней;
- доля отмененных броней: около {cancelled_share:.0f}%;
- генерация выполняется скриптом `seed_data.py` и внутри benchmark-сценария.

## 7. Методика измерения
Для каждой операции выполняется серия из 10 запусков. Рассчитываются:
- `avg/min/max` времени отклика;
- `p50/p95/p99`;
- `stddev`;
- `throughput` в операциях в секунду;
- время CPU;
- пиковое потребление памяти.

Измеряемые операции:
- `availability_search`;
- `booking_attempt`;
- `slow_report_n_plus_one`;
- `optimized_report`.

## 8. Результаты измерений
{chr(10).join(lines)}
## 8.1. Сравнение до и после улучшения
Под "до улучшения" понимается отчет `slow_report_n_plus_one` с паттерном `N+1`.
Под "после улучшения" понимается отчет `optimized_report`, в котором агрегирование выполняется одним SQL-запросом.

{chr(10).join(comparison_lines)}

## 9. Анализ производственных характеристик
### A. Производительность
Наибольшее время отклика показывает операция `slow_report_n_plus_one`. На наборе 10 000 броней ее среднее время примерно в {ratio} раза выше, чем у `optimized_report`. Наибольшая пропускная способность зафиксирована на уровне {max_throughput:.3f} ops/s.

Локальная задержка доступа к хранилищу оценивалась через время подключения к базе `SQLite`:
- среднее время подключения: {db_connection['avg_ms']} мс;
- минимальное время подключения: {db_connection['min_ms']} мс;
- максимальное время подключения: {db_connection['max_ms']} мс;
- `p95` времени подключения: {db_connection['p95_ms']} мс.

### B. Доступность
Доступность оценивалась через серию health-check запросов к базе данных. В ходе {availability['samples']} проверок успешными оказались {availability['successful_probes']} запросов, что соответствует доступности {availability['availability_percent']}%.

### C. Надежность
Надежность оценивалась на серии из {reliability['iterations']} сценариев, включающих корректную операцию бронирования, попытку конфликтной вставки и последующий успешный запрос к системе.

Получены следующие показатели:
- успешные сценарии: {reliability['successful_scenarios']} из {reliability['iterations']};
- вероятность безотказной работы: {reliability['reliability_percent']}%;
- наблюдаемое среднее время между отказами (`MTBF`): {reliability['observed_mtbf_ms']} мс;
- наблюдаемое среднее время восстановления (`MTTR`): {reliability['observed_mttr_ms']} мс.

### D. Масштабируемость
Измерения на наборах 1 000, 5 000 и 10 000 записей показывают, как время отчетных операций растет с увеличением объема данных. Оптимизированный отчет масштабируется лучше, чем версия с `N+1`.

### E. Эффективность использования ресурсов
По результатам benchmark максимальное зафиксированное пиковое потребление памяти составило {max_memory:.3f} KB. Рост потребления CPU и памяти остается умеренным, но медленный отчет расходует больше ресурсов из-за повторяющихся SQL-запросов.

Дополнительно зафиксированы системные показатели:
- максимальное время CPU: {resources['max_cpu_ms']} мс;
- блоковые операции чтения: {resources['io_input_blocks']};
- блоковые операции записи: {resources['io_output_blocks']};
- сетевой трафик: {resources['network_bandwidth_kb_s']} KB/s, так как система работает локально без сетевого обмена.

## 10. Вывод
Система бронирования комнат соответствует требованиям лабораторной работы: хранит данные в `SQLite`, имеет генератор реалистичных тестовых данных, предоставляет пользовательский интерфейс, содержит преднамеренную проблему производительности и сохраняет результаты тестирования в `JSON`, `CSV`, `SQLite` и `Markdown`.

Наиболее проблемным местом является отчет по загрузке комнат с паттерном `N+1`. Для реальной эксплуатации его следует заменить оптимизированным SQL-запросом с `JOIN` и `GROUP BY`, который уже реализован в benchmark для сравнения.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def run_benchmark_suite(connection) -> tuple[list[dict[str, float | int | str]], int, float]:
    init_db(connection)
    room_count = connection.execute("SELECT COUNT(*) AS count FROM rooms").fetchone()["count"]
    all_results: list[dict[str, float | int | str]] = []
    cancelled_share = 0.0

    for dataset_size in DATASET_SIZES:
        populate_test_data(connection, reservation_count=dataset_size, seed=42)
        reservation_count = connection.execute(
            "SELECT COUNT(*) AS count FROM reservations"
        ).fetchone()["count"]
        cancelled_count = connection.execute(
            "SELECT COUNT(*) AS count FROM reservations WHERE status = 'cancelled'"
        ).fetchone()["count"]
        cancelled_share = (cancelled_count / max(reservation_count, 1)) * 100

        room_id = connection.execute("SELECT id FROM rooms ORDER BY id LIMIT 1").fetchone()["id"]
        start_at = parse_dt("2026-03-17 10:00")
        end_at = parse_dt("2026-03-17 11:00")
        booking_probe_counter = {"value": 0}

        def booking_probe() -> None:
            slot_start = parse_dt("2027-01-01 06:00") + timedelta(hours=booking_probe_counter["value"] * 2)
            slot_end = slot_start + timedelta(hours=1)
            booking_probe_counter["value"] += 1
            create_reservation(
                connection,
                ReservationRequest(
                    room_id=room_id,
                    booked_by="benchmark-user",
                    start_at=slot_start,
                    end_at=slot_end,
                ),
            )

        all_results.extend(
            [
                measure(
                    dataset_size,
                    "availability_search",
                    lambda: check_availability(connection, start_at, end_at, min_capacity=6),
                    notes="Поиск свободных комнат на фиксированном временном интервале.",
                ),
                measure(
                    dataset_size,
                    "booking_attempt",
                    booking_probe,
                    notes="Создание новых броней в гарантированно свободных временных слотах.",
                ),
                measure(
                    dataset_size,
                    "slow_report_n_plus_one",
                    lambda: report_room_utilization_n_plus_one(connection),
                    notes="Преднамеренно медленная версия отчета с N+1-запросами.",
                ),
                measure(
                    dataset_size,
                    "optimized_report",
                    lambda: report_room_utilization_optimized(connection),
                    notes="Оптимизированная версия отчета на одном SQL-запросе.",
                ),
            ]
        )
        connection.commit()

    return all_results, room_count, cancelled_share


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if BENCHMARK_DB_PATH.exists():
        BENCHMARK_DB_PATH.unlink()

    with get_connection(BENCHMARK_DB_PATH) as benchmark_connection:
        results, room_count, cancelled_share = run_benchmark_suite(benchmark_connection)
        system_summary = {
            "db_connection_latency": measure_db_connection_latency(),
            "availability": measure_availability(),
            "reliability": measure_reliability(benchmark_connection),
            "resource_efficiency": measure_resource_efficiency(results),
        }

    persist_warning = None
    try:
        with get_connection() as main_connection:
            init_db(main_connection)
            persist_results(main_connection, results)
    except sqlite3.OperationalError as error:
        persist_warning = str(error)

    write_outputs(
        results,
        room_count=room_count,
        cancelled_share=cancelled_share,
        system_summary=system_summary,
    )
    print(f"Benchmark results saved to {JSON_PATH}")
    print(f"Benchmark report saved to {REPORT_PATH}")
    if persist_warning:
        print(f"Warning: metrics_runs was not updated in the main database: {persist_warning}")


if __name__ == "__main__":
    main()
