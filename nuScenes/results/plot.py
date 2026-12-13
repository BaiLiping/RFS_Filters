"""Rebuild both validation charts from the archived CSV using the standard library."""

import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).parent


def render(rows: list[dict[str, str]], *, compact: bool = False) -> str:
    """Draw two aligned bar charts. Both axes start at zero and end at one."""
    overall = next(row for row in rows if row["class"] == "overall")
    classes = [row for row in rows if row["class"] != "overall"]
    classes.sort(key=lambda row: float(row["AMOTA"]), reverse=True)
    # Only the geometry changes on narrow screens. Both figures use the same
    # class order, labels and linear scales so readers can compare the bars.
    if compact:
        width, height, margin = 400, 420, 14
        header, title_y, title_size = 102, 27, 14
        value_y, label_y = 62, 85
        caption = "Archived  ·  6,019 samples  ·  Oct 2022"
        metric_x, value_size, label_size = [14, 108, 218, 308], 23, 15
        accuracy_x, error_x, bar_width, column_width = 110, 253, 76, 133
        font_size = 17
    else:
        width, height, margin = 900, 456, 30
        header, title_y, title_size = 138, 34, 18
        value_y, label_y = 87, 115
        caption = "Archived run  ·  6,019 samples  ·  12 October 2022"
        metric_x, value_size, label_size = [30, 250, 484, 704], 40, 18
        accuracy_x, error_x, bar_width, column_width = 175, 545, 255, 325
        font_size = 18
    right = width - margin
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        '<title id="title">nuScenes validation results from October 2022</title>',
        '<desc id="description">Archived results for seven tracking classes. '
        "Higher AMOTA and lower AMOTP are better. The accompanying CSV contains "
        "the values for all metrics.</desc>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#f3f7fa"/>',
        f'<path d="M0 14 Q0 0 14 0 H{width - 14} Q{width} 0 {width} 14 V{header} H0 Z" '
        'fill="#102f40"/>',
        f'<g font-family="Arial, Helvetica, sans-serif" font-size="{font_size}" fill="#18374a">',
        f'<text x="{margin}" y="{title_y}" font-size="{title_size}" '
        'font-weight="bold" fill="#9aebd2">nuScenes  /  val</text>',
        f'<text x="{right}" y="{title_y}" font-size="{title_size}" '
        f'text-anchor="end" fill="#e1edf3">{caption}</text>',
    ]
    metrics = [
        ("AMOTA", overall["AMOTA"]),
        ("AMOTP", overall["AMOTP"] + " m"),
        ("Recall", f"{100 * float(overall['RECALL']):.1f}%"),
        ("ID switches", overall["IDS"]),
    ]
    for x, (label, value) in zip(metric_x, metrics, strict=True):
        elements.append(
            f'<text x="{x}" y="{value_y}" fill="#ffffff" '
            f'font-size="{value_size}" font-weight="bold">{value}</text>'
        )
        elements.append(
            f'<text x="{x}" y="{label_y}" '
            f'font-size="{label_size}" fill="#d2e3eb">{label}</text>'
        )

    elements.extend(
        [
            f'<text x="{margin}" y="{header + 37}" font-weight="bold">Class</text>',
            f'<text x="{accuracy_x}" y="{header + 37}" font-weight="bold" '
            'fill="#006956">AMOTA ↑</text>',
            f'<text x="{error_x}" y="{header + 37}" font-weight="bold" '
            'fill="#185c9c">AMOTP (m) ↓</text>',
            f'<path d="M{margin} {header + 51} H{right}" stroke="#c6d6de"/>',
        ]
    )
    columns = [("AMOTA", accuracy_x, "#087d69"), ("AMOTP", error_x, "#347ab7")]
    for i, row in enumerate(classes):
        y = header + 78 + 36 * i
        label = escape(row["class"].capitalize())
        elements.append(f'<text x="{margin}" y="{y}">{label}</text>')
        for metric, x, fill in columns:
            value = float(row[metric])
            if not 0 <= value <= 1:
                raise ValueError(f"{metric} for {label} exceeds this figure's fixed scale")
            for length, color in [(bar_width, "#dce6ec"), (bar_width * value, fill)]:
                elements.append(
                    f'<rect x="{x}" y="{y - 14}" width="{length:.2f}" height="15" '
                    f'rx="4" fill="{color}"/>'
                )
            elements.append(
                f'<text x="{x + column_width}" y="{y}" text-anchor="end" '
                f'font-weight="bold">{value:.3f}</text>'
            )
    return "\n".join([*elements, "</g>", "</svg>", ""])


if __name__ == "__main__":
    with (HERE / "val.csv").open(encoding="utf-8", newline="") as file:
        data = list(csv.DictReader(file))
    (HERE / "val.svg").write_text(render(data), encoding="utf-8")
    (HERE / "val-compact.svg").write_text(render(data, compact=True), encoding="utf-8")
