"""Render only the saved public benchmark table. No fit, model or target reads.

Uses ReportLab's standard chart implementation. ReportLab is an optional
documentation dependency, not a MorphTree runtime dependency.
"""
from pathlib import Path
import json
import math
from reportlab.graphics.shapes import Drawing, String, Rect
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics import renderSVG
from reportlab.lib import colors

ROOT = Path(__file__).absolute().parent
LABELS = {
    'morphtree_220': 'MorphTree 2.2 reference', 'morphtree_210': 'MorphTree 2.1',
    'morphtree_static_parent': 'Static parent', 'morphtree_blind': 'Fixed-order blind',
    'xgboost': 'XGBoost', 'lightgbm': 'LightGBM', 'catboost': 'CatBoost',
    'random_forest': 'Random Forest', 'hist_gradient_boosting': 'HistGradientBoosting'}


def figure(rows, key, title, filename, units):
    drawing = Drawing(1100, 830)
    drawing.add(Rect(0, 0, 1100, 830, fillColor=colors.white, strokeColor=None))
    drawing.add(String(20, 805, title, fontName='Helvetica-Bold', fontSize=17))
    drawing.add(String(20, 784,
        'Previous qualified reference engine; one exposed fixed-seed preliminary panel. Assembled-engine evaluation pending.',
        fontName='Helvetica', fontSize=10, fillColor=colors.HexColor('#374151')))
    for panel, dataset in enumerate(('diabetes', 'breast_cancer', 'iris', 'wine')):
        selected = [r for r in rows if r['dataset'] == dataset]
        known = [r for r in selected if isinstance(r.get(key), (int, float)) and math.isfinite(r[key])]
        known.sort(key=lambda r: (r[key], r['method']), reverse=True)
        x, y = 175 + (panel % 2) * 540, 440 - (panel // 2) * 370
        chart = HorizontalBarChart()
        chart.x, chart.y, chart.width, chart.height = x, y, 320, 265
        chart.data = [tuple(r[key] for r in known)]
        chart.categoryAxis.categoryNames = [LABELS[r['method']] for r in known]
        chart.categoryAxis.labels.fontName = 'Helvetica'
        chart.categoryAxis.labels.fontSize = 9
        chart.valueAxis.labels.fontName = 'Helvetica'
        chart.valueAxis.labels.fontSize = 8
        chart.valueAxis.valueMin = 0
        chart.valueAxis.valueMax = max((r[key] for r in known), default=1) * 1.12 or 1
        chart.barLabels.fontName = 'Helvetica'
        chart.barLabels.fontSize = 8
        chart.barLabelFormat = '%.4g'
        chart.barLabels.boxAnchor = 'w'
        chart.barLabels.dx = 3
        for i, row in enumerate(known):
            chart.bars[(0, i)].fillColor = colors.HexColor(
                '#2563eb' if row['method'] == 'morphtree_220' else
                '#64748b' if row['method'] == 'morphtree_210' else '#0f766e')
        drawing.add(chart)
        metric = selected[0]['primary_metric'] if key == 'primary_loss' else units
        drawing.add(String(x - 145, y + 292, dataset.replace('_', ' ').title(),
                           fontName='Helvetica-Bold', fontSize=13))
        drawing.add(String(x, y - 27, metric + ' — lower is better', fontSize=9))
        missing = [LABELS[r['method']] for r in selected if r not in known]
        if missing:
            drawing.add(String(x - 145, y - 44, 'Unknown: ' + ', '.join(missing), fontSize=8))
    drawing.add(String(20, 20,
        'All recorded methods retained. Private commit is not aggregate RSS. No new evaluation or training performed to draw this figure.',
        fontSize=9, fillColor=colors.HexColor('#374151')))
    renderSVG.drawToFile(drawing, str(ROOT / 'results' / filename))


def main():
    rows = json.loads((ROOT / 'results/preliminary_reference_20261127.json').read_text('utf8'))['rows']
    figure(rows, 'primary_loss', 'Predictive loss', 'predictive_loss.svg', '')
    figure(rows, 'worker_wall_s', 'Complete worker wall time', 'worker_wall_time.svg', 'seconds')
    figure(rows, 'private_commit_peak_MiB', 'Observed peak Windows Job private commit', 'private_commit.svg', 'MiB private commit')


if __name__ == '__main__':
    main()
