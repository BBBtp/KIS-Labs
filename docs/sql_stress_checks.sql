-- Набор SQL-запросов для проверки проблемных сценариев в системе бронирования комнат.
-- Запуск:
-- sqlite3 /Users/bogdan/PycharmProjects/lab2KIS/data/room_booking.db < /Users/bogdan/PycharmProjects/lab2KIS/docs/sql_stress_checks.sql

.headers on
.mode column

-- 1. Проверка структуры БД
.print '=== TABLES ==='
.tables

.print '=== SCHEMA: rooms ==='
.schema rooms

.print '=== SCHEMA: reservations ==='
.schema reservations

.print '=== SCHEMA: metrics_runs ==='
.schema metrics_runs

-- 2. Проверка общего состояния данных
.print '=== COUNTS ==='
SELECT 'rooms' AS table_name, COUNT(*) AS rows_count FROM rooms
UNION ALL
SELECT 'reservations', COUNT(*) FROM reservations
UNION ALL
SELECT 'metrics_runs', COUNT(*) FROM metrics_runs;

-- 3. Проверка на некорректные интервалы
.print '=== INVALID TIME RANGES ==='
SELECT id, room_id, booked_by, start_at, end_at, status
FROM reservations
WHERE end_at <= start_at
LIMIT 20;

-- 4. Проверка пересекающихся активных броней одной комнаты
.print '=== OVERLAPPING ACTIVE RESERVATIONS ==='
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
LIMIT 50;

-- 5. Проверка "висячих" броней без комнаты
.print '=== ORPHAN RESERVATIONS ==='
SELECT res.id, res.room_id, res.booked_by
FROM reservations res
LEFT JOIN rooms ON rooms.id = res.room_id
WHERE rooms.id IS NULL
LIMIT 20;

-- 6. Проверка дублей комнат
.print '=== DUPLICATE ROOM NAMES ==='
SELECT name, COUNT(*) AS duplicates
FROM rooms
GROUP BY name
HAVING COUNT(*) > 1;

-- 7. Самые загруженные комнаты
.print '=== TOP LOADED ROOMS ==='
SELECT
    rooms.name AS room_name,
    COUNT(res.id) AS active_reservations,
    ROUND(COALESCE(SUM((julianday(res.end_at) - julianday(res.start_at)) * 24), 0), 2) AS reserved_hours
FROM rooms
LEFT JOIN reservations res
    ON res.room_id = rooms.id
   AND res.status = 'active'
GROUP BY rooms.id, rooms.name
ORDER BY active_reservations DESC, reserved_hours DESC
LIMIT 10;

-- 8. Медленный отчет в стиле N+1, но в одном запросе для сверки результата
.print '=== OPTIMIZED REPORT SNAPSHOT ==='
SELECT
    rooms.name AS room_name,
    rooms.capacity,
    COUNT(res.id) AS reservation_count,
    ROUND(COALESCE(SUM((julianday(res.end_at) - julianday(res.start_at)) * 24), 0), 2) AS reserved_hours
FROM rooms
LEFT JOIN reservations res
    ON res.room_id = rooms.id
   AND res.status = 'active'
GROUP BY rooms.id, rooms.name, rooms.capacity
ORDER BY rooms.name
LIMIT 20;

-- 9. Проверка результатов benchmark
.print '=== BENCHMARK RESULTS ==='
SELECT
    dataset_size,
    scenario,
    avg_ms,
    p95_ms,
    throughput_ops,
    cpu_ms,
    peak_memory_kb
FROM metrics_runs
ORDER BY dataset_size, scenario;

-- 10. Сравнение медленного и оптимизированного отчетов
.print '=== SLOW VS FAST REPORT ==='
SELECT
    slow.dataset_size,
    slow.avg_ms AS slow_avg_ms,
    fast.avg_ms AS fast_avg_ms,
    ROUND(slow.avg_ms / fast.avg_ms, 3) AS slowdown_ratio,
    slow.throughput_ops AS slow_throughput,
    fast.throughput_ops AS fast_throughput
FROM metrics_runs slow
JOIN metrics_runs fast
    ON slow.dataset_size = fast.dataset_size
WHERE slow.scenario = 'slow_report_n_plus_one@' || slow.dataset_size
  AND fast.scenario = 'optimized_report@' || fast.dataset_size
ORDER BY slow.dataset_size;

-- 11. Проверка броней конкретного сотрудника
.print '=== EMPLOYEE RESERVATIONS SAMPLE ==='
SELECT id, room_id, booked_by, start_at, end_at, status
FROM reservations
WHERE booked_by LIKE '%Иванов%'
ORDER BY created_at DESC, id DESC
LIMIT 20;

-- 12. Тестовый конфликт бронирования без сохранения в БД
.print '=== CONFLICT DEMO (ROLLBACK) ==='
BEGIN TRANSACTION;
INSERT INTO reservations (room_id, booked_by, start_at, end_at, status)
SELECT room_id, 'TEST-CONFLICT-1', start_at, end_at, 'active'
FROM reservations
WHERE status = 'active'
LIMIT 1;

INSERT INTO reservations (room_id, booked_by, start_at, end_at, status)
SELECT room_id, 'TEST-CONFLICT-2', start_at, end_at, 'active'
FROM reservations
WHERE booked_by = 'TEST-CONFLICT-1'
LIMIT 1;

SELECT
    r1.room_id,
    r1.id AS first_insert_id,
    r2.id AS second_insert_id,
    r1.start_at,
    r1.end_at
FROM reservations r1
JOIN reservations r2
    ON r1.room_id = r2.room_id
   AND r1.id < r2.id
   AND r1.booked_by = 'TEST-CONFLICT-1'
   AND r2.booked_by = 'TEST-CONFLICT-2';
ROLLBACK;
