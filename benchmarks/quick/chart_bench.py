"""Draw one standalone SVG per dataset. Run with Python 3, results.csv and an output directory."""

import argparse
import csv
import math
import re
import textwrap
from html import escape
from pathlib import Path

MODELS = (
    "MorphTree 2.3.0", "MorphTree 2.2.0", "XGBoost", "LightGBM",
    "CatBoost", "Random Forest", "HistGradientBoosting", "Linear",
)
TASKS = {"binary": "Binary classification", "multiclass": "Multiclass classification",
         "regression": "Regression"}
COLORS = ("#54295E", "#9366BF")
INK, MUTED, RULE = "#222337", "#53586B", "#D9DDE6"


def number(row, field):
    raw = row[field].strip()
    if not raw and row["status"].strip() == "partial":
        return None
    value = float(raw)
    if not math.isfinite(value) or value < 0 or (field == "accuracy" and value > 1):
        raise ValueError(f"Invalid {field} for {row['dataset']} / {row['model']}")
    return value


def panels(stream):
    """Keep the same model order and expose absent, partial and failed rows."""
    data = {}
    reader = csv.DictReader(stream)
    fields = reader.fieldnames or []
    required = {"dataset", "task", "model", "status", "log_loss", "rmse", "accuracy", "mae", "fit_s"}
    if required.difference(fields) or len(fields) != len(set(fields)):
        raise ValueError("Missing or repeated CSV column")
    for row in reader:
        name, task, model, status = (row[k].strip() for k in ("dataset", "task", "model", "status"))
        slug = re.sub("[^a-z0-9]+", "-", name.lower()).strip("-")
        if not slug or task not in TASKS or model not in MODELS:
            raise ValueError(f"Unknown dataset, task or model on line {reader.line_num}")
        title, kind, rows = data.setdefault(slug, (name, task, {}))
        if name != title or task != kind or model in rows:
            raise ValueError(f"Conflicting or duplicate result on line {reader.line_num}")
        if status in ("error", "unavailable"):
            rows[model] = (status, None, None, None)
        elif status in ("partial", "ok"):
            keys = ("rmse", "mae") if task == "regression" else ("log_loss", "accuracy")
            rows[model] = (status, *(number(row, k) for k in (*keys, "fit_s")))
        else:
            raise ValueError(f"Unknown status on line {reader.line_num}")
    if not data:
        raise ValueError("Empty results CSV")
    return data


def compact(value):
    if value is None:
        return "—"
    if 1e-2 <= value < 1e4 or value == 0:
        return f"{value:.4g}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def render(name, task, rows):
    regression = task == "regression"
    primary, secondary = ("RMSE", "MAE") if regression else ("Log loss", "Accuracy")
    title = textwrap.wrap(name.replace("_", " "), width=21)
    top = 140 + 31 * (len(title) - 1)
    bottom = top + 55 * len(MODELS)
    height = bottom + 45
    done = sum(row[0] == "ok" for row in rows.values())
    peak = max((row[1] for row in rows.values() if row[1] is not None), default=None)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="460" height="{height}" '
        f'viewBox="0 0 460 {height}" role="img" aria-labelledby="title description">',
        f'<title id="title">{escape(name)} — {TASKS[task]}</title>',
        f'<desc id="description">Dots show {primary} on a linear scale from zero. '
        f'Lower {primary} is better. Each row also shows {secondary} and training seconds.</desc>',
        f'<rect width="460" height="{height}" fill="#FFFFFF"/>',
        '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, value, size=17, color=INK, bold=False, right=False):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{"end" if right else "start"}" '
                     f'font-size="{size}" font-weight="{700 if bold else 400}" '
                     f'fill="{color}">{escape(value)}</text>')

    label(18, 28, TASKS[task], 16, COLORS[0], True)
    label(442, 28, f"{done} of {len(MODELS)} complete", 15, MUTED, right=True)
    for i, line in enumerate(title):
        label(18, 64 + 31*i, line, 29, bold=True)
    label(18, top-41, f"{primary} · Lower is better", 16, MUTED, True)
    if peak is not None:
        label(18, top-14, "0", 15, MUTED)
        label(270, top-14, compact(peak or 1), 15, MUTED, right=True)
    label(358, top-14, secondary, 15, MUTED, True, True)
    label(442, top-14, "Fit (s)", 15, MUTED, True, True)
    parts.append(f'<path d="M18 {top-5}H442" stroke="{RULE}"/>')
    for i, model in enumerate(MODELS):
        state, loss, other, seconds = rows.get(model, ("missing", None, None, None))
        y = top + i*55 + 21
        hue = COLORS[i] if i < 2 else "#405C71"
        parts.append("<g>")
        label(18, y, model + ("*" if state == "partial" else ""), bold=i < 2)
        if state in ("ok", "partial"):
            label(270, y, compact(loss), right=True)
            score = compact(other) if regression or other is None else f"{other:.1%}"
            label(358, y, score, right=True)
            label(442, y, compact(seconds), right=True)
        if loss is None:
            label(18, y+21, "No score" if state == "partial" else state.capitalize(), 15, "#874119")
        else:
            x = 18 + 252 * (loss / (peak or 1))
            parts.append(f'<path d="M18 {y+17}H270" stroke="{RULE}" stroke-width="2"/>')
            parts.append(f'<path d="M18 {y+17}H{x:.3f}" stroke="{hue}" stroke-width="3"/>')
            parts.append(f'<circle cx="{x:.3f}" cy="{y+17}" r="5" fill="{hue}"/>')
        parts.append("</g>")
    parts.append(f'<path d="M18 {bottom}H442" stroke="{RULE}"/>')
    note = "* Partial run" if any(r[0] == "partial" for r in rows.values()) else "MorphTree"
    label(18, bottom+27, note, 15, COLORS[0], True)
    label(442, bottom+27, f"{secondary} · {'Lower' if regression else 'Higher'} is better", 15, MUTED, right=True)
    return "\n".join([*parts, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("destdir", type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        data = panels(stream)
    args.destdir.mkdir(parents=True, exist_ok=True)
    for slug, values in sorted(data.items()):
        (args.destdir / f"{slug}.svg").write_text(render(*values), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
