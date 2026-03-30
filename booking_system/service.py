from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import sqlite3


DATETIME_FORMAT = "%Y-%m-%d %H:%M"


@dataclass(slots=True)
class ReservationRequest:
    room_id: int
    booked_by: str
    start_at: datetime
    end_at: datetime


def parse_dt(value: str) -> datetime:
    return datetime.strptime(value, DATETIME_FORMAT)


def validate_range(start_at: datetime, end_at: datetime) -> None:
    if end_at <= start_at:
        raise ValueError("Время окончания должно быть позже времени начала.")


def list_rooms(connection: sqlite3.Connection) -> list[sqlite3.Row]:
    return connection.execute(
        "SELECT id, name, capacity, floor, has_projector FROM rooms ORDER BY floor, name"
    ).fetchall()


def check_availability(
    connection: sqlite3.Connection,
    start_at: datetime,
    end_at: datetime,
    min_capacity: int = 1,
) -> list[sqlite3.Row]:
    validate_range(start_at, end_at)
    return connection.execute(
        """
        SELECT r.id, r.name, r.capacity, r.floor, r.has_projector
        FROM rooms r
        WHERE r.capacity >= ?
          AND NOT EXISTS (
              SELECT 1
              FROM reservations res
              WHERE res.room_id = r.id
                AND res.status = 'active'
                AND res.start_at < ?
                AND res.end_at > ?
          )
        ORDER BY r.capacity, r.name
        """,
        (min_capacity, end_at.isoformat(timespec="minutes"), start_at.isoformat(timespec="minutes")),
    ).fetchall()


def create_reservation(connection: sqlite3.Connection, request: ReservationRequest) -> int:
    validate_range(request.start_at, request.end_at)
    conflict = connection.execute(
        """
        SELECT id
        FROM reservations
        WHERE room_id = ?
          AND status = 'active'
          AND start_at < ?
          AND end_at > ?
        LIMIT 1
        """,
        (
            request.room_id,
            request.end_at.isoformat(timespec="minutes"),
            request.start_at.isoformat(timespec="minutes"),
        ),
    ).fetchone()
    if conflict:
        raise ValueError("Комната уже занята в выбранный интервал.")

    cursor = connection.execute(
        """
        INSERT INTO reservations (room_id, booked_by, start_at, end_at, status)
        VALUES (?, ?, ?, ?, 'active')
        """,
        (
            request.room_id,
            request.booked_by.strip(),
            request.start_at.isoformat(timespec="minutes"),
            request.end_at.isoformat(timespec="minutes"),
        ),
    )
    connection.commit()
    return int(cursor.lastrowid)


def cancel_reservation(connection: sqlite3.Connection, reservation_id: int) -> bool:
    cursor = connection.execute(
        "UPDATE reservations SET status = 'cancelled' WHERE id = ? AND status = 'active'",
        (reservation_id,),
    )
    connection.commit()
    return cursor.rowcount > 0


def list_active_reservations(
    connection: sqlite3.Connection,
    limit: int | None = 100,
) -> list[sqlite3.Row]:
    query = """
        SELECT res.id, rooms.name AS room_name, res.booked_by, res.start_at, res.end_at, res.status
        FROM reservations res
        JOIN rooms ON rooms.id = res.room_id
        WHERE res.status = 'active'
        ORDER BY res.created_at DESC, res.id DESC
    """
    if limit is None:
        return connection.execute(query).fetchall()
    return connection.execute(f"{query} LIMIT ?", (limit,)).fetchall()


def get_reservation_counts(connection: sqlite3.Connection) -> dict[str, int]:
    total = connection.execute("SELECT COUNT(*) AS count FROM reservations").fetchone()["count"]
    active = connection.execute(
        "SELECT COUNT(*) AS count FROM reservations WHERE status = 'active'"
    ).fetchone()["count"]
    cancelled = total - active
    return {"total": total, "active": active, "cancelled": cancelled}


def report_room_utilization_n_plus_one(connection: sqlite3.Connection) -> list[dict[str, object]]:
    rooms = list_rooms(connection)
    report: list[dict[str, object]] = []
    for room in rooms:
        reservation_count = connection.execute(
            "SELECT COUNT(*) AS count FROM reservations WHERE room_id = ? AND status = 'active'",
            (room["id"],),
        ).fetchone()["count"]
        total_hours = connection.execute(
            """
            SELECT COALESCE(SUM((julianday(end_at) - julianday(start_at)) * 24), 0) AS hours
            FROM reservations
            WHERE room_id = ? AND status = 'active'
            """,
            (room["id"],),
        ).fetchone()["hours"]
        report.append(
            {
                "room_name": room["name"],
                "capacity": room["capacity"],
                "reservation_count": reservation_count,
                "reserved_hours": round(float(total_hours or 0), 2),
            }
        )
    return report


def report_room_utilization_optimized(connection: sqlite3.Connection) -> list[dict[str, object]]:
    rows = connection.execute(
        """
        SELECT
            rooms.name AS room_name,
            rooms.capacity AS capacity,
            COUNT(res.id) AS reservation_count,
            COALESCE(SUM((julianday(res.end_at) - julianday(res.start_at)) * 24), 0) AS reserved_hours
        FROM rooms
        LEFT JOIN reservations res
            ON res.room_id = rooms.id
           AND res.status = 'active'
        GROUP BY rooms.id, rooms.name, rooms.capacity
        ORDER BY rooms.name
        """
    ).fetchall()
    return [
        {
            "room_name": row["room_name"],
            "capacity": row["capacity"],
            "reservation_count": row["reservation_count"],
            "reserved_hours": round(float(row["reserved_hours"] or 0), 2),
        }
        for row in rows
    ]
