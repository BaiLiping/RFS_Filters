"""Rebuild val.svg from the archived metrics using only the Python standard library."""

import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).parent


def render(rows: list[dict[str, str]]) -> str:
    """Draw two aligned bar charts. Both axes start at zero and end at one."""
    overall = next(row for row in rows if row["class"] == "overall")
    classes = [row for row in rows if row["class"] != "overall"]
    classes.sort(key=lambda row: float(row["AMOTA"]), reverse=True)
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="456" '
        'viewBox="0 0 900 456" role="img" aria-labelledby="title description">',
        '<title id="title">nuScenes validation results from October 2022</title>',
        '<desc id="description">Archived results for seven tracking classes. '
        "Higher AMOTA and lower AMOTP are better. The accompanying CSV contains "
        "the values for all metrics.</desc>",
        '<rect width="900" height="456" rx="14" fill="#f3f7fa"/>',
        '<path d="M0 14 Q0 0 14 0 H886 Q900 0 900 14 V138 H0 Z" fill="#102f40"/>',
        '<g font-family="Arial, Helvetica, sans-serif" font-size="18" fill="#18374a">',
        '<text x="30" y="34" font-weight="bold" fill="#9aebd2">nuScenes  /  val</text>',
        '<text x="870" y="34" text-anchor="end" fill="#e1edf3">'
        "Archived run  ·  6,019 samples  ·  12 October 2022</text>",
    ]
    metrics = [
        ("AMOTA", overall["AMOTA"]),
        ("AMOTP", overall["AMOTP"] + " m"),
        ("Recall", f"{100 * float(overall['RECALL']):.1f}%"),
        ("ID switches", overall["IDS"]),
    ]
    for x, (label, value) in zip([30, 250, 484, 704], metrics, strict=True):
        elements.append(
            f'<text x="{x}" y="87" fill="#ffffff" font-size="40" font-weight="bold">{value}</text>'
        )
        elements.append(f'<text x="{x}" y="115" fill="#d2e3eb">{label}</text>')

    elements.extend(
        [
            '<text x="30" y="175" font-weight="bold">Class</text>',
            '<text x="175" y="175" font-weight="bold" fill="#006956">AMOTA ↑</text>',
            '<text x="545" y="175" font-weight="bold" fill="#185c9c">AMOTP (m) ↓</text>',
            '<path d="M30 189 H870" stroke="#c6d6de"/>',
        ]
    )
    for i, row in enumerate(classes):
        y = 216 + 36 * i
        label = escape(row["class"].capitalize())
        elements.append(f'<text x="30" y="{y}">{label}</text>')
        for metric, x, fill in [("AMOTA", 175, "#087d69"), ("AMOTP", 545, "#347ab7")]:
            value = float(row[metric])
            if not 0 <= value <= 1:
                raise ValueError(f"{metric} for {label} exceeds this figure's fixed scale")
            for width, color in [(255, "#dce6ec"), (255 * value, fill)]:
                elements.append(
                    f'<rect x="{x}" y="{y - 14}" width="{width:.2f}" height="15" '
                    f'rx="4" fill="{color}"/>'
                )
            elements.append(
                f'<text x="{x + 325}" y="{y}" text-anchor="end" '
                f'font-weight="bold">{value:.3f}</text>'
            )
    return "\n".join([*elements, "</g>", "</svg>", ""])


if __name__ == "__main__":
    with (HERE / "val.csv").open(encoding="utf-8", newline="") as file:
        figure = render(list(csv.DictReader(file)))
    (HERE / "val.svg").write_text(figure, encoding="utf-8")
