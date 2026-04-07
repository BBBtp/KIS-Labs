# Room Booking KIS

Учебная информационная система для бронирования переговорных комнат.

## Что решает система
Система используется в офисе или коворкинге, где сотрудники постоянно пересекаются при бронировании переговорных. Она позволяет:
- искать свободные комнаты по времени и вместимости;
- создавать бронирование;
- отменять активную бронь;
- просматривать активные брони;
- строить отчет по загрузке комнат;
- запускать benchmark и сохранять результаты анализа.

## Сущности системы
- `rooms`:
  комнаты, их вместимость, этаж и наличие проектора.
- `reservations`:
  бронирования с указанием комнаты, сотрудника, интервала и статуса.
- `metrics_runs`:
  результаты запусков benchmark с метриками производительности и ресурсов.

## Технологии
- Python 3.12
- SQLite
- Streamlit

## Преднамеренная проблема производительности
В отчете реализована проблема `N+1`: после получения списка комнат приложение делает дополнительные SQL-запросы по каждой комнате для подсчета числа броней и часов загрузки.

## Конфликтные ситуации
- попытка забронировать уже занятую комнату;
- попытка задать некорректный временной интервал;
- попытка отменить уже отмененную или несуществующую бронь;
- рост времени построения отчета при увеличении числа записей.

## Запуск
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python seed_data.py
streamlit run app.py
```

## Генерация данных
```bash
python seed_data.py
```

Скрипт создаёт 10 000 тестовых бронирований.

## Измерение производительности
```bash
python benchmark.py
```

Результаты будут сохранены в:
- `artifacts/benchmark_results.json`
- `artifacts/benchmark_results.csv`
- `artifacts/performance_report.md`

Дополнительно результаты benchmark сохраняются в таблицу `metrics_runs` внутри `SQLite`.

## Лабораторная работа №3
```bash
python3 lab3_analysis.py
```

Скрипт выполняет:
- ручное профилирование для `100`, `1000` и `10000` записей;
- инструментальное профилирование через `cProfile`;
- очистку выбросов по `IQR`;
- агрегацию очищенных измерений;
- сравнение исходного и оптимизированного варианта отчета;
- подготовку файла [artifacts/dataset_performance.csv](/Users/bogdan/PycharmProjects/lab2KIS/artifacts/dataset_performance.csv) для следующей лабораторной работы.

Основные артефакты ЛР3:
- [artifacts/lab3_report.md](/Users/bogdan/PycharmProjects/lab2KIS/artifacts/lab3_report.md)
- [artifacts/lab3_manual_summary.csv](/Users/bogdan/PycharmProjects/lab2KIS/artifacts/lab3_manual_summary.csv)
- [artifacts/lab3_outlier_analysis.csv](/Users/bogdan/PycharmProjects/lab2KIS/artifacts/lab3_outlier_analysis.csv)
- [artifacts/lab3_profile_before_functions.csv](/Users/bogdan/PycharmProjects/lab2KIS/artifacts/lab3_profile_before_functions.csv)
- [artifacts/lab3_profile_after_functions.csv](/Users/bogdan/PycharmProjects/lab2KIS/artifacts/lab3_profile_after_functions.csv)

## Измеряемые метрики
- `avg`, `min`, `max`
- `p50`, `p95`, `p99`
- `stddev`
- `throughput (ops/sec)`
- `cpu_ms`
- `peak_memory_kb`

## Масштабы тестирования
Benchmark запускается на трех объемах данных:
- `1 000` броней
- `5 000` броней
- `10 000` броней
