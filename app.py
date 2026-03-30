from __future__ import annotations

from datetime import datetime, timedelta
import json

import pandas as pd
import streamlit as st

from benchmark import (
    BENCHMARK_DB_PATH,
    JSON_PATH,
    REPORT_PATH,
    SUMMARY_PATH,
    measure_availability,
    measure_db_connection_latency,
    measure_reliability,
    measure_resource_efficiency,
    persist_results,
    run_benchmark_suite,
    write_outputs,
)
from booking_system.db import DB_PATH, get_connection, init_db
from booking_system.service import (
    ReservationRequest,
    cancel_reservation,
    check_availability,
    create_reservation,
    get_reservation_counts,
    list_active_reservations,
    list_rooms,
    report_room_utilization_n_plus_one,
)


st.set_page_config(page_title="Room Booking System", page_icon="🏢", layout="wide")


def init_connection():
    connection = get_connection()
    init_db(connection)
    return connection


def apply_global_search(dataframe: pd.DataFrame, query: str) -> pd.DataFrame:
    if not query:
        return dataframe
    mask = dataframe.astype(str).apply(
        lambda column: column.str.contains(query, case=False, na=False)
    )
    return dataframe[mask.any(axis=1)]


def sort_dataframe(dataframe: pd.DataFrame, key_prefix: str) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe
    columns = list(dataframe.columns)
    sort_column = st.selectbox(
        "Сортировать по",
        options=columns,
        key=f"{key_prefix}_sort_column",
    )
    ascending = st.toggle("По возрастанию", value=True, key=f"{key_prefix}_sort_order")
    return dataframe.sort_values(by=sort_column, ascending=ascending, kind="stable")


def render_sidebar(connection):
    st.sidebar.title("Система бронирования комнат")
    st.sidebar.caption(f"SQLite: {DB_PATH}")
    stats = get_reservation_counts(connection)
    st.sidebar.metric("Всего броней", stats["total"])
    st.sidebar.metric("Активных", stats["active"])
    st.sidebar.metric("Отмененных", stats["cancelled"])


def render_availability(connection):
    st.subheader("Проверка доступности")
    default_start = datetime.now().replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    col1, col2, col3 = st.columns(3)
    start_date = col1.date_input("Дата начала", value=default_start.date())
    start_time = col2.time_input("Время начала", value=default_start.time())
    duration = col3.selectbox("Длительность", options=[1, 2, 3, 4], index=0)
    min_capacity = st.slider("Минимальная вместимость", min_value=1, max_value=24, value=4)

    if st.button("Найти свободные комнаты", use_container_width=True):
        start_at = datetime.combine(start_date, start_time)
        end_at = start_at + timedelta(hours=duration)
        rooms = check_availability(
            connection,
            start_at,
            end_at,
            min_capacity=min_capacity,
        )
        if rooms:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": room["id"],
                            "Комната": room["name"],
                            "Вместимость": room["capacity"],
                            "Этаж": room["floor"],
                            "Проектор": "Да" if room["has_projector"] else "Нет",
                        }
                        for room in rooms
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.warning("Свободных комнат под выбранные параметры не найдено.")


def render_booking(connection):
    st.subheader("Создание бронирования")
    rooms = list_rooms(connection)
    room_map = {f"{room['name']} | {room['capacity']} мест | этаж {room['floor']}": room["id"] for room in rooms}
    with st.form("booking_form"):
        booked_by = st.text_input("Сотрудник", value="Иванов И.И.")
        room_label = st.selectbox("Комната", options=list(room_map))
        start_at = st.text_input("Начало", value="2026-03-17 10:00")
        end_at = st.text_input("Окончание", value="2026-03-17 11:00")
        submitted = st.form_submit_button("Забронировать", use_container_width=True)
    if submitted:
        try:
            reservation_id = create_reservation(
                connection,
                ReservationRequest(
                    room_id=room_map[room_label],
                    booked_by=booked_by,
                    start_at=datetime.strptime(start_at, "%Y-%m-%d %H:%M"),
                    end_at=datetime.strptime(end_at, "%Y-%m-%d %H:%M"),
                ),
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.success(f"Бронирование создано. ID: {reservation_id}")


def render_cancellation(connection):
    st.subheader("Отмена бронирования")
    active = list_active_reservations(connection, limit=None)
    active_df = pd.DataFrame(
        [
            {
                "ID": row["id"],
                "Комната": row["room_name"],
                "Сотрудник": row["booked_by"],
                "Начало": row["start_at"],
                "Окончание": row["end_at"],
            }
            for row in active
        ]
    )
    filter_col1, filter_col2, filter_col3 = st.columns(3)
    id_query = filter_col1.text_input(
        "ID брони",
        placeholder="Например: 125",
        key="cancellation_id_query",
    ).strip()
    employee_query = filter_col2.text_input(
        "Сотрудник",
        placeholder="Например: Иванов",
        key="cancellation_employee_query",
    ).strip()
    room_query = filter_col3.text_input(
        "Комната",
        placeholder="Например: A101",
        key="cancellation_room_query",
    ).strip()
    search_query = st.text_input(
        "Общий поиск активной брони",
        placeholder="Например: 125, Иванов, A101",
        key="cancellation_search_query",
    ).strip()
    if id_query:
        active_df = active_df[active_df["ID"].astype(str).str.contains(id_query, case=False, na=False)]
    if employee_query:
        active_df = active_df[active_df["Сотрудник"].str.contains(employee_query, case=False, na=False)]
    if room_query:
        active_df = active_df[active_df["Комната"].str.contains(room_query, case=False, na=False)]
    active_df = apply_global_search(active_df, search_query)
    active_df = sort_dataframe(active_df, "cancellation")
    st.dataframe(active_df, use_container_width=True, hide_index=True)
    if active_df.empty:
        st.info("По текущему поисковому запросу активные брони не найдены.")
        selected_id = 1
    else:
        selected_row = st.selectbox(
            "Выбрать бронь для автозаполнения ID",
            options=active_df["ID"].tolist(),
            format_func=lambda item: (
                f"ID {item} | "
                f"{active_df.loc[active_df['ID'] == item, 'Комната'].iloc[0]} | "
                f"{active_df.loc[active_df['ID'] == item, 'Сотрудник'].iloc[0]}"
            ),
            key="cancellation_selected_id",
        )
        selected_id = int(selected_row)
    reservation_id = st.number_input(
        "ID брони для отмены",
        min_value=1,
        step=1,
        value=selected_id,
        key="cancellation_id_input",
    )
    if st.button("Отменить бронирование", use_container_width=True):
        if cancel_reservation(connection, int(reservation_id)):
            st.success("Бронирование отменено.")
        else:
            st.error("Активная бронь с таким ID не найдена.")


def render_report(connection):
    st.subheader("Отчет по загрузке комнат")
    st.caption("Этот отчет содержит преднамеренную проблему производительности N+1.")
    report = report_room_utilization_n_plus_one(connection)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Комната": row["room_name"],
                    "Вместимость": row["capacity"],
                    "Активных броней": row["reservation_count"],
                    "Часы занятости": row["reserved_hours"],
                }
                for row in report
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )


def load_benchmark_results(connection) -> pd.DataFrame:
    try:
        rows = connection.execute(
            """
            SELECT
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
            FROM metrics_runs
            ORDER BY dataset_size, scenario
            """
        ).fetchall()
        if rows:
            dataframe = pd.DataFrame([dict(row) for row in rows])
            dataframe["operation"] = dataframe["scenario"].str.split("@").str[0]
            return dataframe
    except Exception:
        pass

    if JSON_PATH.exists():
        payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        dataframe = pd.DataFrame(payload)
        if not dataframe.empty:
            dataframe["scenario"] = (
                dataframe["operation"] + "@" + dataframe["dataset_size"].astype(str)
            )
            dataframe["throughput_ops"] = dataframe["throughput_ops_sec"]
        return dataframe
    return pd.DataFrame()


def load_system_summary() -> dict:
    if not SUMMARY_PATH.exists():
        return {}
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def render_benchmarks(connection):
    st.subheader("Бенчмарки и аналитика")
    st.caption("Здесь можно запускать benchmark, смотреть графики и читать итоговый Markdown-отчет.")

    if st.button("Запустить benchmark", use_container_width=True):
        with st.spinner("Выполняем benchmark и обновляем артефакты..."):
            BENCHMARK_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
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

            persist_error = None
            try:
                persist_results(connection, results)
            except Exception as error:
                persist_error = str(error)

            write_outputs(
                results,
                room_count=room_count,
                cancelled_share=cancelled_share,
                system_summary=system_summary,
            )
        st.success("Benchmark завершен. Таблицы, графики и Markdown-отчет обновлены.")
        if persist_error:
            st.warning(
                "Основная таблица metrics_runs не обновилась из-за блокировки базы, "
                "но файлы benchmark_results/performance_report/system_characteristics обновлены."
            )

    benchmark_df = load_benchmark_results(connection)
    if benchmark_df.empty:
        st.info("Результатов benchmark пока нет. Нажми кнопку выше, чтобы выполнить замеры.")
        return

    system_summary = load_system_summary()

    latest_10k = benchmark_df[benchmark_df["dataset_size"] == benchmark_df["dataset_size"].max()]
    slow_row = latest_10k[latest_10k["operation"] == "slow_report_n_plus_one"].iloc[0]
    fast_row = latest_10k[latest_10k["operation"] == "optimized_report"].iloc[0]
    best_throughput_row = benchmark_df.loc[benchmark_df["throughput_ops"].idxmax()]
    peak_memory_row = benchmark_df.loc[benchmark_df["peak_memory_kb"].idxmax()]

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("Наборов benchmark", int(benchmark_df["dataset_size"].nunique()))
    metric_col2.metric("Slow/Fast @ max dataset", f"{slow_row['avg_ms'] / max(fast_row['avg_ms'], 0.001):.2f}x")
    metric_col3.metric("Лучшая throughput", f"{best_throughput_row['throughput_ops']:.1f} ops/s")
    metric_col4.metric("Пиковая память", f"{peak_memory_row['peak_memory_kb']:.1f} KB")

    if system_summary:
        st.markdown("#### Системные характеристики")
        sys_col1, sys_col2, sys_col3, sys_col4 = st.columns(4)
        sys_col1.metric(
            "DB connect avg",
            f"{system_summary['db_connection_latency']['avg_ms']:.3f} мс",
        )
        sys_col2.metric(
            "Availability",
            f"{system_summary['availability']['availability_percent']:.2f}%",
        )
        sys_col3.metric(
            "Reliability",
            f"{system_summary['reliability']['reliability_percent']:.2f}%",
        )
        sys_col4.metric(
            "I/O blocks",
            f"{system_summary['resource_efficiency']['io_input_blocks']:.0f}/"
            f"{system_summary['resource_efficiency']['io_output_blocks']:.0f}",
        )

    st.markdown("#### До улучшения и после улучшения")
    st.caption(
        "До улучшения: `slow_report_n_plus_one` с N+1-запросами. "
        "После улучшения: `optimized_report` на одном SQL-запросе."
    )

    comparison_df = benchmark_df[
        benchmark_df["operation"].isin(["slow_report_n_plus_one", "optimized_report"])
    ][
        [
            "dataset_size",
            "operation",
            "avg_ms",
            "p95_ms",
            "throughput_ops",
            "cpu_ms",
            "peak_memory_kb",
        ]
    ].copy()
    comparison_df["Версия"] = comparison_df["operation"].map(
        {
            "slow_report_n_plus_one": "До улучшения",
            "optimized_report": "После улучшения",
        }
    )
    comparison_df["Операция"] = comparison_df["operation"]

    before_df = comparison_df[comparison_df["Версия"] == "До улучшения"][
        ["dataset_size", "Операция", "avg_ms", "p95_ms", "throughput_ops", "cpu_ms", "peak_memory_kb"]
    ].rename(
        columns={
            "dataset_size": "Объем данных",
            "avg_ms": "avg, мс",
            "p95_ms": "p95, мс",
            "throughput_ops": "throughput, ops/s",
            "cpu_ms": "CPU, мс",
            "peak_memory_kb": "RAM peak, KB",
        }
    )
    after_df = comparison_df[comparison_df["Версия"] == "После улучшения"][
        ["dataset_size", "Операция", "avg_ms", "p95_ms", "throughput_ops", "cpu_ms", "peak_memory_kb"]
    ].rename(
        columns={
            "dataset_size": "Объем данных",
            "avg_ms": "avg, мс",
            "p95_ms": "p95, мс",
            "throughput_ops": "throughput, ops/s",
            "cpu_ms": "CPU, мс",
            "peak_memory_kb": "RAM peak, KB",
        }
    )

    before_col, after_col = st.columns(2)
    with before_col:
        st.markdown("##### До улучшения")
        st.dataframe(before_df, use_container_width=True, hide_index=True)
    with after_col:
        st.markdown("##### После улучшения")
        st.dataframe(after_df, use_container_width=True, hide_index=True)

    improvement_rows = []
    for dataset_size in sorted(comparison_df["dataset_size"].unique()):
        slow_entry = comparison_df[
            (comparison_df["dataset_size"] == dataset_size)
            & (comparison_df["Версия"] == "До улучшения")
        ].iloc[0]
        fast_entry = comparison_df[
            (comparison_df["dataset_size"] == dataset_size)
            & (comparison_df["Версия"] == "После улучшения")
        ].iloc[0]
        improvement_rows.append(
            {
                "Объем данных": dataset_size,
                "Ускорение (avg)": round(float(slow_entry["avg_ms"]) / max(float(fast_entry["avg_ms"]), 0.001), 2),
                "Снижение p95, %": round((1 - float(fast_entry["p95_ms"]) / max(float(slow_entry["p95_ms"]), 0.001)) * 100, 2),
                "Рост throughput, %": round((float(fast_entry["throughput_ops"]) / max(float(slow_entry["throughput_ops"]), 0.001) - 1) * 100, 2),
                "Снижение CPU, %": round((1 - float(fast_entry["cpu_ms"]) / max(float(slow_entry["cpu_ms"]), 0.001)) * 100, 2),
                "Снижение RAM, %": round((1 - float(fast_entry["peak_memory_kb"]) / max(float(slow_entry["peak_memory_kb"]), 0.001)) * 100, 2),
            }
        )
    improvement_df = pd.DataFrame(improvement_rows)
    st.markdown("#### Что улучшилось после оптимизации")
    st.dataframe(improvement_df, use_container_width=True, hide_index=True)

    st.markdown("#### Полная таблица результатов")
    display_df = benchmark_df[
        [
            "dataset_size",
            "operation",
            "iterations",
            "avg_ms",
            "min_ms",
            "max_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "stddev_ms",
            "throughput_ops",
            "cpu_ms",
            "peak_memory_kb",
            "notes",
        ]
    ].rename(
        columns={
            "dataset_size": "Объем данных",
            "operation": "Операция",
            "iterations": "Итерации",
            "avg_ms": "avg, мс",
            "min_ms": "min, мс",
            "max_ms": "max, мс",
            "p50_ms": "p50, мс",
            "p95_ms": "p95, мс",
            "p99_ms": "p99, мс",
            "stddev_ms": "stddev, мс",
            "throughput_ops": "throughput, ops/s",
            "cpu_ms": "CPU, мс",
            "peak_memory_kb": "RAM peak, KB",
            "notes": "Описание",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("#### Графики: до и после улучшения")
    slow_fast_df = benchmark_df[
        benchmark_df["operation"].isin(["slow_report_n_plus_one", "optimized_report"])
    ]

    avg_chart_df = slow_fast_df.pivot(index="dataset_size", columns="operation", values="avg_ms").rename(
        columns={
            "slow_report_n_plus_one": "До улучшения",
            "optimized_report": "После улучшения",
        }
    )
    p95_chart_df = slow_fast_df.pivot(index="dataset_size", columns="operation", values="p95_ms").rename(
        columns={
            "slow_report_n_plus_one": "До улучшения",
            "optimized_report": "После улучшения",
        }
    )
    throughput_chart_df = slow_fast_df.pivot(index="dataset_size", columns="operation", values="throughput_ops").rename(
        columns={
            "slow_report_n_plus_one": "До улучшения",
            "optimized_report": "После улучшения",
        }
    )
    cpu_chart_df = slow_fast_df.pivot(index="dataset_size", columns="operation", values="cpu_ms").rename(
        columns={
            "slow_report_n_plus_one": "До улучшения",
            "optimized_report": "После улучшения",
        }
    )
    ram_chart_df = slow_fast_df.pivot(index="dataset_size", columns="operation", values="peak_memory_kb").rename(
        columns={
            "slow_report_n_plus_one": "До улучшения",
            "optimized_report": "После улучшения",
        }
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.markdown("##### Среднее время выполнения")
        st.line_chart(avg_chart_df)
        st.markdown("##### Пропускная способность")
        st.line_chart(throughput_chart_df)
        st.markdown("##### Время CPU")
        st.line_chart(cpu_chart_df)
    with chart_col2:
        st.markdown("##### 95-й перцентиль")
        st.line_chart(p95_chart_df)
        st.markdown("##### Пиковая память")
        st.line_chart(ram_chart_df)

    gain_chart_df = improvement_df.set_index("Объем данных")[
        ["Ускорение (avg)", "Рост throughput, %", "Снижение CPU, %", "Снижение RAM, %"]
    ]
    st.markdown("#### График эффекта оптимизации")
    st.bar_chart(gain_chart_df)

    st.markdown("#### Markdown-отчет")
    if REPORT_PATH.exists():
        report_text = REPORT_PATH.read_text(encoding="utf-8")
        st.download_button(
            "Скачать отчет .md",
            data=report_text,
            file_name="performance_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        with st.expander("Показать содержимое отчета", expanded=False):
            st.markdown(report_text)
    else:
        st.info("Файл Markdown-отчета пока не создан.")


def main():
    connection = init_connection()
    render_sidebar(connection)

    st.title("Корпоративная система бронирования переговорных")
    st.write(
        "Система предназначена для офисного центра: поиск свободных комнат, создание и отмена броней,"
        " а также построение отчета по загрузке помещений."
    )

    tabs = st.tabs(["Доступность", "Бронирование", "Отмена", "Отчет", "Бенчмарки"])
    with tabs[0]:
        render_availability(connection)
    with tabs[1]:
        render_booking(connection)
    with tabs[2]:
        render_cancellation(connection)
    with tabs[3]:
        render_report(connection)
    with tabs[4]:
        render_benchmarks(connection)


if __name__ == "__main__":
    main()
