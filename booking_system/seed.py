from __future__ import annotations

from datetime import datetime, timedelta
import random
import sqlite3

from booking_system.db import init_db


EMPLOYEES = [
    "Иванов И.И.",
    "Петров П.П.",
    "Сидорова А.А.",
    "Кузнецов Д.Д.",
    "Орлова Е.В.",
    "Смирнов Н.Н.",
    "Лебедева О.О.",
    "Фролов В.С.",
    "Алексеева Т.Т.",
    "Морозов К.Л.",
]


def populate_test_data(
    connection: sqlite3.Connection,
    reservation_count: int = 10_000,
    seed: int = 42,
) -> None:
    init_db(connection)
    random.seed(seed)

    room_ids = [row["id"] for row in connection.execute("SELECT id FROM rooms").fetchall()]
    connection.execute("DELETE FROM reservations")

    base = datetime.now().replace(minute=0, second=0, microsecond=0) - timedelta(days=45)
    reservations: list[tuple[int, str, str, str, str]] = []
    room_schedules: dict[int, list[tuple[datetime, datetime]]] = {room_id: [] for room_id in room_ids}

    def has_overlap(room_id: int, start_at: datetime, end_at: datetime) -> bool:
        return any(
            existing_start < end_at and existing_end > start_at
            for existing_start, existing_end in room_schedules[room_id]
        )

    for _ in range(reservation_count):
        status = "cancelled" if random.random() < 0.12 else "active"
        room_id = random.choice(room_ids)

        for _attempt in range(200):
            day_offset = random.randint(0, 89)
            start_hour = random.randint(8, 19)
            duration_hours = random.randint(1, 3)
            start_at = base + timedelta(days=day_offset, hours=start_hour)
            end_at = start_at + timedelta(hours=duration_hours)
            if status == "cancelled" or not has_overlap(room_id, start_at, end_at):
                break
        else:
            room_id = min(room_schedules, key=lambda key: len(room_schedules[key]))
            start_at = base + timedelta(days=random.randint(0, 89), hours=random.randint(8, 19))
            end_at = start_at + timedelta(hours=1)
            while has_overlap(room_id, start_at, end_at):
                start_at += timedelta(hours=2)
                end_at = start_at + timedelta(hours=1)

        if status == "active":
            room_schedules[room_id].append((start_at, end_at))

        reservations.append(
            (
                room_id,
                random.choice(EMPLOYEES),
                start_at.isoformat(timespec="minutes"),
                end_at.isoformat(timespec="minutes"),
                status,
            )
        )

    connection.executemany(
        """
        INSERT INTO reservations (room_id, booked_by, start_at, end_at, status)
        VALUES (?, ?, ?, ?, ?)
        """,
        reservations,
    )
    connection.commit()
