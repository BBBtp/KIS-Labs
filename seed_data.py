from booking_system.db import get_connection
from booking_system.seed import populate_test_data


def main() -> None:
    with get_connection() as connection:
        populate_test_data(connection)
    print("Test data generated: 10000 reservations")


if __name__ == "__main__":
    main()
