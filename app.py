from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from booking_system.db import DB_PATH, get_connection, init_db
from booking_system.service import (
    ReservationRequest,
    cancel_reservation,
    check_availability,
    create_reservation,
    get_reservation_counts,
    list_active_reservations,
    list_rooms,
    report_room_utilization_optimized,
)
from lab3_analysis import (
    DATASET_PATH as LAB3_DATASET_PATH,
    JSON_SUMMARY_PATH as LAB3_SUMMARY_PATH,
    MANUAL_SUMMARY_PATH as LAB3_MANUAL_SUMMARY_PATH,
    OUTLIERS_PATH as LAB3_OUTLIERS_PATH,
    PROFILE_FUNCTIONS_AFTER_PATH as LAB3_PROFILE_AFTER_PATH,
    PROFILE_FUNCTIONS_BEFORE_PATH as LAB3_PROFILE_BEFORE_PATH,
    REPORT_PATH as LAB3_REPORT_PATH,
    main as run_lab3_analysis,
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
    st.caption("Используется оптимизированный вариант отчета без N+1-запросов.")
    report = report_room_utilization_optimized(connection)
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


def load_csv_dataframe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_lab3_summary() -> dict:
    if not LAB3_SUMMARY_PATH.exists():
        return {}
    return json.loads(LAB3_SUMMARY_PATH.read_text(encoding="utf-8"))


def render_benchmarks(connection):
    _ = connection
    st.subheader("Лабораторная работа №3")
    st.caption("Ручное профилирование, cProfile, очистка выбросов и сравнение до/после оптимизации.")

    if st.button("Запустить анализ ЛР3", use_container_width=True):
        with st.spinner("Собираем замеры и обновляем артефакты ЛР3..."):
            run_lab3_analysis()
        st.success("Анализ ЛР3 завершен. Таблицы и файлы обновлены.")

    manual_df = load_csv_dataframe(LAB3_MANUAL_SUMMARY_PATH)
    outliers_df = load_csv_dataframe(LAB3_OUTLIERS_PATH)
    dataset_df = load_csv_dataframe(LAB3_DATASET_PATH)
    profile_before_df = load_csv_dataframe(LAB3_PROFILE_BEFORE_PATH)
    profile_after_df = load_csv_dataframe(LAB3_PROFILE_AFTER_PATH)
    summary = load_lab3_summary()

    if manual_df.empty or outliers_df.empty or dataset_df.empty or not summary:
        st.info("Артефакты ЛР3 пока не найдены. Нажми кнопку выше, чтобы выполнить анализ.")
        return

    comparison_df = manual_df[
        manual_df["operation"] == "room_utilization_report"
    ][["variant", "data_size", "mean_ms", "median_ms", "stddev_ms", "min_ms", "max_ms"]].copy()
    comparison_pivot = comparison_df.pivot(index="data_size", columns="variant", values="mean_ms")
    comparison_rows = []
    if {"before", "after"}.issubset(comparison_pivot.columns):
        for data_size, row in comparison_pivot.iterrows():
            before = float(row["before"])
            after = float(row["after"])
            comparison_rows.append(
                {
                    "Объем данных": int(data_size),
                    "До оптимизации, мс": round(before, 3),
                    "После оптимизации, мс": round(after, 3),
                    "Ускорение": round(before / max(after, 0.001), 2),
                }
            )
    comparison_table_df = pd.DataFrame(comparison_rows)

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("Размеры наборов", len(summary["dataset_sizes"]))
    metric_col2.metric("Проблемная функция", summary["problem_function_before"]["function"].split(" ")[0])
    metric_col3.metric("Сложность", summary["complexity"]["complexity_class"])
    metric_col4.metric(
        "Выбросов",
        int(pd.to_numeric(outliers_df["outlier_count"], errors="coerce").fillna(0).sum()),
    )

    st.markdown("#### Ключевой вывод")
    st.write(
        f"Самая медленная функция до оптимизации: `{summary['problem_function_before']['function']}`. "
        f"После исправления используется `{summary['problem_function_after']['function']}`. "
        f"По анализу кода и профилирования проблемный алгоритм классифицирован как "
        f"`{summary['complexity']['complexity_class']}`."
    )

    if not comparison_table_df.empty:
        st.markdown("#### Сравнение до и после оптимизации")
        st.dataframe(comparison_table_df, use_container_width=True, hide_index=True)
        chart_df = comparison_table_df.set_index("Объем данных")[
            ["До оптимизации, мс", "После оптимизации, мс"]
        ]
        st.line_chart(chart_df)

    st.markdown("#### Агрегированные данные после очистки")
    display_manual_df = manual_df.rename(
        columns={
            "operation": "Операция",
            "variant": "Вариант",
            "data_size": "Объем данных",
            "measurements": "Замеров",
            "mean_ms": "Среднее, мс",
            "median_ms": "Медиана, мс",
            "stddev_ms": "Std, мс",
            "min_ms": "Мин, мс",
            "max_ms": "Макс, мс",
            "ci95_low_ms": "CI95 low",
            "ci95_high_ms": "CI95 high",
        }
    )
    st.dataframe(display_manual_df, use_container_width=True, hide_index=True)

    st.markdown("#### Анализ выбросов по IQR")
    display_outliers_df = outliers_df.rename(
        columns={
            "operation": "Операция",
            "variant": "Вариант",
            "data_size": "Объем данных",
            "q1": "Q1",
            "q3": "Q3",
            "iqr": "IQR",
            "lower_bound": "Нижняя граница",
            "upper_bound": "Верхняя граница",
            "outliers": "Выбросы",
            "outlier_count": "Количество",
            "strategy": "Стратегия",
        }
    )
    st.dataframe(display_outliers_df, use_container_width=True, hide_index=True)

    st.markdown("#### cProfile: проблемные функции")
    profile_before_col, profile_after_col = st.columns(2)
    with profile_before_col:
        st.markdown("##### До оптимизации")
        st.dataframe(profile_before_df.head(10), use_container_width=True, hide_index=True)
    with profile_after_col:
        st.markdown("##### После оптимизации")
        st.dataframe(profile_after_df.head(10), use_container_width=True, hide_index=True)

    st.markdown("#### Датасет для ЛР4")
    st.caption(f"Файл: {LAB3_DATASET_PATH}")
    st.dataframe(dataset_df, use_container_width=True, hide_index=True)

    if LAB3_REPORT_PATH.exists():
        st.markdown("#### Текстовый отчет")
        st.code(LAB3_REPORT_PATH.read_text(encoding="utf-8"), language="markdown")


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
