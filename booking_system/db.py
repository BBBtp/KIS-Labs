from __future__ import annotations

import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "room_booking.db"


def build_default_rooms() -> list[tuple[str, int, int, int]]:
    rooms: list[tuple[str, int, int, int]] = []
    capacities = [4, 6, 8, 10, 12, 14]
    for floor in range(1, 11):
        for index in range(1, 9):
            name = f"{chr(64 + min(floor, 26))}{floor:01d}{index:02d}"
            capacity = capacities[(floor + index) % len(capacities)]
            has_projector = 1 if index % 2 == 0 else 0
            rooms.append((name, capacity, floor, has_projector))
    return rooms


DEFAULT_ROOMS = build_default_rooms()


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path or DB_PATH, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


def init_db(connection: sqlite3.Connection) -> None:
    cursor = connection.cursor()
    cursor.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS rooms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            capacity INTEGER NOT NULL,
            floor INTEGER NOT NULL,
            has_projector INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS reservations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            room_id INTEGER NOT NULL,
            booked_by TEXT NOT NULL,
            start_at TEXT NOT NULL,
            end_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (room_id) REFERENCES rooms(id)
        );

        CREATE INDEX IF NOT EXISTS idx_reservations_room_time
            ON reservations (room_id, start_at, end_at, status);
        CREATE INDEX IF NOT EXISTS idx_reservations_status
            ON reservations (status);

        CREATE TABLE IF NOT EXISTS metrics_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scenario TEXT NOT NULL,
            dataset_size INTEGER NOT NULL,
            started_at TEXT NOT NULL,
            finished_at TEXT NOT NULL,
            iterations INTEGER NOT NULL,
            avg_ms REAL NOT NULL,
            min_ms REAL NOT NULL,
            max_ms REAL NOT NULL,
            p50_ms REAL NOT NULL,
            p95_ms REAL NOT NULL,
            p99_ms REAL NOT NULL,
            stddev_ms REAL NOT NULL,
            throughput_ops REAL NOT NULL,
            cpu_ms REAL NOT NULL,
            peak_memory_kb REAL NOT NULL,
            notes TEXT
        );

        CREATE TRIGGER IF NOT EXISTS trg_no_overlap_on_insert
        BEFORE INSERT ON reservations
        FOR EACH ROW
        WHEN NEW.status = 'active'
        BEGIN
            SELECT
                CASE
                    WHEN EXISTS (
                        SELECT 1
                        FROM reservations
                        WHERE room_id = NEW.room_id
                          AND status = 'active'
                          AND start_at < NEW.end_at
                          AND end_at > NEW.start_at
                    )
                    THEN RAISE(ABORT, 'Active reservation overlaps with an existing reservation')
                END;
        END;

        CREATE TRIGGER IF NOT EXISTS trg_no_overlap_on_update
        BEFORE UPDATE OF room_id, start_at, end_at, status ON reservations
        FOR EACH ROW
        WHEN NEW.status = 'active'
        BEGIN
            SELECT
                CASE
                    WHEN EXISTS (
                        SELECT 1
                        FROM reservations
                        WHERE room_id = NEW.room_id
                          AND status = 'active'
                          AND id != OLD.id
                          AND start_at < NEW.end_at
                          AND end_at > NEW.start_at
                    )
                    THEN RAISE(ABORT, 'Active reservation overlaps with an existing reservation')
                END;
        END;
        """
    )
    existing_names = {
        row["name"] for row in cursor.execute("SELECT name FROM rooms").fetchall()
    }
    missing_rooms = [room for room in DEFAULT_ROOMS if room[0] not in existing_names]
    if missing_rooms:
        cursor.executemany(
            "INSERT INTO rooms (name, capacity, floor, has_projector) VALUES (?, ?, ?, ?)",
            missing_rooms,
        )
    connection.commit()
