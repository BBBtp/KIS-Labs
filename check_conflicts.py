from __future__ import annotations

from booking_system.db import DB_PATH, get_connection, init_db


CHECKS = {
    "invalid_time_ranges": """
        SELECT id, room_id, booked_by, start_at, end_at, status
        FROM reservations
        WHERE end_at <= start_at
        ORDER BY id
    """,
    "overlapping_active_reservations": """
        SELECT
            r1.room_id,
            rooms.name AS room_name,
            r1.id AS reservation_1,
            r2.id AS reservation_2,
            r1.start_at AS start_1,
            r1.end_at AS end_1,
            r2.start_at AS start_2,
            r2.end_at AS end_2
        FROM reservations r1
        JOIN reservations r2
            ON r1.room_id = r2.room_id
           AND r1.id < r2.id
           AND r1.status = 'active'
           AND r2.status = 'active'
           AND r1.start_at < r2.end_at
           AND r1.end_at > r2.start_at
        JOIN rooms ON rooms.id = r1.room_id
        ORDER BY r1.room_id, r1.start_at
    """,
    "orphan_reservations": """
        SELECT res.id, res.room_id, res.booked_by
        FROM reservations res
        LEFT JOIN rooms ON rooms.id = res.room_id
        WHERE rooms.id IS NULL
        ORDER BY res.id
    """,
    "duplicate_room_names": """
        SELECT name, COUNT(*) AS duplicates
        FROM rooms
        GROUP BY name
        HAVING COUNT(*) > 1
        ORDER BY name
    """,
}


def print_rows(rows, limit: int = 10) -> None:
    for index, row in enumerate(rows[:limit], start=1):
        print(f"  {index}. {dict(row)}")
    if len(rows) > limit:
        print(f"  ... and {len(rows) - limit} more")


def main() -> int:
    with get_connection() as connection:
        init_db(connection)
        print(f"Database: {DB_PATH}")
        print("Running conflict checks...\n")

        found_issues = False
        for check_name, query in CHECKS.items():
            rows = connection.execute(query).fetchall()
            if rows:
                found_issues = True
                print(f"[FAIL] {check_name}: found {len(rows)} issue(s)")
                print_rows(rows)
            else:
                print(f"[OK]   {check_name}: no issues found")
            print()

    if found_issues:
        print("Conflict check finished: issues were found.")
        return 1

    print("Conflict check finished: database is clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
