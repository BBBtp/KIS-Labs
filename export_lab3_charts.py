from __future__ import annotations

import csv
import math
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
MANUAL_SUMMARY_PATH = BASE_DIR / "artifacts" / "lab3_manual_summary.csv"
COMPLEXITY_CHART_PATH = BASE_DIR / "artifacts" / "lab3_complexity_chart.svg"
COMPARISON_CHART_PATH = BASE_DIR / "artifacts" / "lab3_optimization_comparison.svg"


def load_summary() -> list[dict[str, str]]:
    with MANUAL_SUMMARY_PATH.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def polyline_points(values: list[tuple[float, float]], width: int, height: int, padding: int) -> str:
    xs = [item[0] for item in values]
    ys = [item[1] for item in values]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    def scale_x(x: float) -> float:
        if x_max == x_min:
            return padding
        return padding + (x - x_min) / (x_max - x_min) * (width - 2 * padding)

    def scale_y(y: float) -> float:
        if y_max == y_min:
            return height - padding
        return height - padding - (y - y_min) / (y_max - y_min) * (height - 2 * padding)

    return " ".join(f"{scale_x(x):.1f},{scale_y(y):.1f}" for x, y in values)


def circle_marks(values: list[tuple[float, float]], width: int, height: int, padding: int, color: str) -> str:
    xs = [item[0] for item in values]
    ys = [item[1] for item in values]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    def scale_x(x: float) -> float:
        if x_max == x_min:
            return padding
        return padding + (x - x_min) / (x_max - x_min) * (width - 2 * padding)

    def scale_y(y: float) -> float:
        if y_max == y_min:
            return height - padding
        return height - padding - (y - y_min) / (y_max - y_min) * (height - 2 * padding)

    parts = []
    for x, y in values:
        parts.append(
            f'<circle cx="{scale_x(x):.1f}" cy="{scale_y(y):.1f}" r="4" fill="{color}" />'
        )
    return "\n".join(parts)


def axis_labels(x_labels: list[tuple[float, str]], y_labels: list[tuple[float, str]], width: int, height: int, padding: int,
                x_min: float, x_max: float, y_min: float, y_max: float) -> str:
    def scale_x(x: float) -> float:
        if x_max == x_min:
            return padding
        return padding + (x - x_min) / (x_max - x_min) * (width - 2 * padding)

    def scale_y(y: float) -> float:
        if y_max == y_min:
            return height - padding
        return height - padding - (y - y_min) / (y_max - y_min) * (height - 2 * padding)

    parts = []
    for x, label in x_labels:
        parts.append(
            f'<text x="{scale_x(x):.1f}" y="{height - padding + 24}" text-anchor="middle" font-size="12">{label}</text>'
        )
    for y, label in y_labels:
        parts.append(
            f'<text x="{padding - 10}" y="{scale_y(y):.1f}" text-anchor="end" dominant-baseline="middle" font-size="12">{label}</text>'
        )
    return "\n".join(parts)


def chart_frame(title: str, subtitle: str, width: int, height: int, padding: int) -> str:
    return f"""
<rect x="0" y="0" width="{width}" height="{height}" fill="white" />
<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-size="18" font-weight="bold">{title}</text>
<text x="{width / 2:.1f}" y="48" text-anchor="middle" font-size="12" fill="#555">{subtitle}</text>
<line x1="{padding}" y1="{height - padding}" x2="{width - padding}" y2="{height - padding}" stroke="#333" stroke-width="1.5" />
<line x1="{padding}" y1="{padding}" x2="{padding}" y2="{height - padding}" stroke="#333" stroke-width="1.5" />
"""


def write_complexity_chart(rows: list[dict[str, str]]) -> None:
    width, height, padding = 840, 420, 70
    before_rows = [
        row for row in rows
        if row["operation"] == "room_utilization_report" and row["variant"] == "before"
    ]
    before_rows.sort(key=lambda row: int(row["data_size"]))
    regular_values = [(float(row["data_size"]), float(row["mean_ms"])) for row in before_rows]
    log_values = [(math.log10(x), math.log10(y)) for x, y in regular_values]

    half = width // 2

    regular_points = polyline_points(regular_values, half, height, padding)
    regular_marks = circle_marks(regular_values, half, height, padding, "#C44D34")
    log_points = polyline_points(log_values, half, height, padding)
    log_marks = circle_marks(log_values, half, height, padding, "#1E6F5C")

    rx = [item[0] for item in regular_values]
    ry = [item[1] for item in regular_values]
    lx = [item[0] for item in log_values]
    ly = [item[1] for item in log_values]

    regular_labels = axis_labels(
        [(100, "100"), (1000, "1000"), (10000, "10000")],
        [(min(ry), f"{min(ry):.2f}"), (max(ry), f"{max(ry):.2f}")],
        half,
        height,
        padding,
        min(rx),
        max(rx),
        min(ry),
        max(ry),
    )
    log_labels = axis_labels(
        [(math.log10(100), "2.0"), (math.log10(1000), "3.0"), (math.log10(10000), "4.0")],
        [(min(ly), f"{min(ly):.2f}"), (max(ly), f"{max(ly):.2f}")],
        half,
        height,
        padding,
        min(lx),
        max(lx),
        min(ly),
        max(ly),
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
{chart_frame("Рисунок 1. График сложности", "Слева: T(n), справа: log10(T) от log10(N)", width, height, 0)}
<g transform="translate(0,0)">
<text x="{half / 2:.1f}" y="72" text-anchor="middle" font-size="14" font-weight="bold">Обычная шкала</text>
<line x1="{padding}" y1="{height - padding}" x2="{half - padding}" y2="{height - padding}" stroke="#333" stroke-width="1.5" />
<line x1="{padding}" y1="{padding+20}" x2="{padding}" y2="{height - padding}" stroke="#333" stroke-width="1.5" />
<polyline fill="none" stroke="#C44D34" stroke-width="3" points="{regular_points}" />
{regular_marks}
{regular_labels}
<text x="{half / 2:.1f}" y="{height - 12}" text-anchor="middle" font-size="12">N</text>
<text x="18" y="{height / 2:.1f}" transform="rotate(-90 18 {height / 2:.1f})" text-anchor="middle" font-size="12">T(n), мс</text>
</g>
<g transform="translate({half},0)">
<text x="{half / 2:.1f}" y="72" text-anchor="middle" font-size="14" font-weight="bold">Логарифмическая шкала</text>
<line x1="{padding}" y1="{height - padding}" x2="{half - padding}" y2="{height - padding}" stroke="#333" stroke-width="1.5" />
<line x1="{padding}" y1="{padding+20}" x2="{padding}" y2="{height - padding}" stroke="#333" stroke-width="1.5" />
<polyline fill="none" stroke="#1E6F5C" stroke-width="3" points="{log_points}" />
{log_marks}
{log_labels}
<text x="{half / 2:.1f}" y="{height - 12}" text-anchor="middle" font-size="12">log10(N)</text>
<text x="18" y="{height / 2:.1f}" transform="rotate(-90 18 {height / 2:.1f})" text-anchor="middle" font-size="12">log10(T)</text>
</g>
</svg>
"""
    COMPLEXITY_CHART_PATH.write_text(svg, encoding="utf-8")


def write_comparison_chart(rows: list[dict[str, str]]) -> None:
    width, height, padding = 700, 420, 70
    before_rows = [
        row for row in rows
        if row["operation"] == "room_utilization_report" and row["variant"] == "before"
    ]
    after_rows = [
        row for row in rows
        if row["operation"] == "room_utilization_report" and row["variant"] == "after"
    ]
    before_rows.sort(key=lambda row: int(row["data_size"]))
    after_rows.sort(key=lambda row: int(row["data_size"]))

    before_values = [(float(row["data_size"]), float(row["mean_ms"])) for row in before_rows]
    after_values = [(float(row["data_size"]), float(row["mean_ms"])) for row in after_rows]
    all_values = before_values + after_values
    xs = [item[0] for item in all_values]
    ys = [item[1] for item in all_values]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = 0.0, max(ys)

    def scale_x(x: float) -> float:
        return padding + (x - x_min) / (x_max - x_min) * (width - 2 * padding)

    def scale_y(y: float) -> float:
        return height - padding - (y - y_min) / (y_max - y_min) * (height - 2 * padding)

    def points(values: list[tuple[float, float]]) -> str:
        return " ".join(f"{scale_x(x):.1f},{scale_y(y):.1f}" for x, y in values)

    labels = axis_labels(
        [(100, "100"), (1000, "1000"), (10000, "10000")],
        [(0, "0"), (round(y_max / 2, 2), f"{y_max / 2:.2f}"), (round(y_max, 2), f"{y_max:.2f}")],
        width,
        height,
        padding,
        x_min,
        x_max,
        y_min,
        y_max,
    )

    before_marks = "\n".join(
        f'<circle cx="{scale_x(x):.1f}" cy="{scale_y(y):.1f}" r="4" fill="#C44D34" />' for x, y in before_values
    )
    after_marks = "\n".join(
        f'<circle cx="{scale_x(x):.1f}" cy="{scale_y(y):.1f}" r="4" fill="#1E6F5C" />' for x, y in after_values
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
{chart_frame("Рисунок 2. Сравнение до и после оптимизации", "Среднее время построения отчета по загрузке комнат", width, height, padding)}
<polyline fill="none" stroke="#C44D34" stroke-width="3" points="{points(before_values)}" />
<polyline fill="none" stroke="#1E6F5C" stroke-width="3" points="{points(after_values)}" />
{before_marks}
{after_marks}
{labels}
<text x="{width / 2:.1f}" y="{height - 12}" text-anchor="middle" font-size="12">N</text>
<text x="18" y="{height / 2:.1f}" transform="rotate(-90 18 {height / 2:.1f})" text-anchor="middle" font-size="12">Среднее время, мс</text>
<line x1="{width - 220}" y1="70" x2="{width - 190}" y2="70" stroke="#C44D34" stroke-width="3" />
<text x="{width - 180}" y="74" font-size="12">До оптимизации</text>
<line x1="{width - 220}" y1="94" x2="{width - 190}" y2="94" stroke="#1E6F5C" stroke-width="3" />
<text x="{width - 180}" y="98" font-size="12">После оптимизации</text>
</svg>
"""
    COMPARISON_CHART_PATH.write_text(svg, encoding="utf-8")


def main() -> None:
    rows = load_summary()
    write_complexity_chart(rows)
    write_comparison_chart(rows)


if __name__ == "__main__":
    main()
