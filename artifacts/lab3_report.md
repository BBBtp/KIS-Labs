# Лабораторная работа №3

## 1. Ручное профилирование

Для ручного профилирования использованы операции `availability_search`, `booking_attempt` и `room_utilization_report`.
Для каждой операции и каждого объема данных выполнено по 5 замеров.

| Операция | Вариант | N | Среднее, мс | Медиана, мс | Std, мс | Мин, мс | Макс, мс | CI95 low | CI95 high |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| availability_search | baseline | 100 | 0.081 | 0.081 | 0.003 | 0.079 | 0.086 | 0.079 | 0.084 |
| availability_search | baseline | 1000 | 0.104 | 0.104 | 0.003 | 0.101 | 0.109 | 0.101 | 0.107 |
| availability_search | baseline | 10000 | 0.318 | 0.321 | 0.018 | 0.296 | 0.344 | 0.302 | 0.334 |
| booking_attempt | baseline | 100 | 0.944 | 0.806 | 0.312 | 0.642 | 1.381 | 0.671 | 1.217 |
| booking_attempt | baseline | 1000 | 1.024 | 1.042 | 0.335 | 0.674 | 1.446 | 0.73 | 1.317 |
| booking_attempt | baseline | 10000 | 0.737 | 0.753 | 0.098 | 0.627 | 0.882 | 0.651 | 0.823 |
| room_utilization_report | after | 100 | 0.16 | 0.158 | 0.008 | 0.154 | 0.175 | 0.153 | 0.168 |
| room_utilization_report | after | 1000 | 0.37 | 0.374 | 0.054 | 0.317 | 0.45 | 0.322 | 0.417 |
| room_utilization_report | after | 10000 | 2.344 | 2.336 | 0.15 | 2.137 | 2.545 | 2.212 | 2.475 |
| room_utilization_report | before | 100 | 0.984 | 0.978 | 0.028 | 0.955 | 1.031 | 0.959 | 1.009 |
| room_utilization_report | before | 1000 | 1.141 | 1.141 | 0.029 | 1.108 | 1.186 | 1.116 | 1.166 |
| room_utilization_report | before | 10000 | 3.093 | 3.12 | 0.109 | 2.919 | 3.218 | 2.998 | 3.188 |

## 2. Анализ выбросов по IQR

| Операция | Вариант | N | Q1 | Q3 | IQR | Нижняя граница | Верхняя граница | Выбросы | Стратегия |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| availability_search | baseline | 100 | 0.08 | 0.086 | 0.006 | 0.071 | 0.095 | 0.152 | replace_with_median |
| availability_search | baseline | 1000 | 0.101 | 0.109 | 0.008 | 0.089 | 0.121 | 0.218 | replace_with_median |
| availability_search | baseline | 10000 | 0.308 | 0.344 | 0.036 | 0.254 | 0.398 | 0.472 | replace_with_median |
| booking_attempt | baseline | 100 | 0.736 | 1.155 | 0.419 | 0.107 | 1.784 |  | keep |
| booking_attempt | baseline | 1000 | 0.711 | 1.246 | 0.535 | -0.092 | 2.048 |  | keep |
| booking_attempt | baseline | 10000 | 0.669 | 0.882 | 0.213 | 0.35 | 1.202 | 2.071 | replace_with_median |
| room_utilization_report | after | 100 | 0.156 | 0.175 | 0.019 | 0.128 | 0.203 | 0.206 | replace_with_median |
| room_utilization_report | after | 1000 | 0.323 | 0.384 | 0.061 | 0.232 | 0.476 |  | keep |
| room_utilization_report | after | 10000 | 2.294 | 2.407 | 0.113 | 2.125 | 2.577 |  | keep |
| room_utilization_report | before | 100 | 0.978 | 1.031 | 0.053 | 0.899 | 1.11 | 1.121 | replace_with_median |
| room_utilization_report | before | 1000 | 1.128 | 1.186 | 0.058 | 1.041 | 1.273 | 1.310 | replace_with_median |
| room_utilization_report | before | 10000 | 3.088 | 3.218 | 0.13 | 2.893 | 3.413 | 3.458 | replace_with_median |

## 3. Инструментальное профилирование

Проблемная функция до оптимизации: `report_room_utilization_n_plus_one (service.py:131)`.
Ее cumulative time: `0.09182` сек, число вызовов: `31`.
После оптимизации наиболее тяжелой остается: `report_room_utilization_optimized (service.py:158)` с cumulative time `0.065397` сек.

## 4. Вычислительная сложность

Для исходного отчета получен наклон log-log линии `0.249`.
Оценка сложности: `O(n)`.
Интерпретация сделана по совокупности профилирования и анализа кода: при фиксированном числе комнат эмпирические точки могут выглядеть сглаженно из-за кешей SQLite, но исходный алгоритм остается линейным по числу анализируемых бронирований и страдает от N+1-запросов.

| Из N | В N | Коэффициент роста времени |
|---|---:|---:|
| 100 | 1000 | 1.16 |
| 1000 | 10000 | 2.711 |

Причина деградации: исходная версия `room_utilization_report` выполняет `N+1`-запросы, из-за чего многократно пересканирует `reservations` для каждой комнаты.
Исправление: отчет переключен на `report_room_utilization_optimized`, где агрегирование выполняется одним SQL-запросом с `LEFT JOIN` и `GROUP BY`.

## 5. Сравнение до и после оптимизации

| N | До, среднее мс | После, среднее мс | Ускорение |
|---|---:|---:|---:|
| 100 | 0.984 | 0.16 | 6.15 |
| 1000 | 1.141 | 0.37 | 3.084 |
| 10000 | 3.093 | 2.344 | 1.32 |

## 6. Набор данных для ЛР4

Подготовлен файл `artifacts/dataset_performance.csv` со столбцами:
`timestamp`, `operation`, `variant`, `data_size`, `raw_time`, `cleaned_time`, `is_outlier`, `cpu_usage`, `memory_usage`, `attempt`, `note`.