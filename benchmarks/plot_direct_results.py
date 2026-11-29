"""Render direct benchmark SVGs from public summary only (stdlib, no fitting)."""
import json
from pathlib import Path
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parent/'results'
DATA=json.loads((ROOT/'direct_no_optuna_20261129.json').read_text('utf8'))
NAMES={'morphtree_220':'MorphTree 2.2.0','catboost':'CatBoost','random_forest':'Random Forest','lightgbm':'LightGBM','hist_gradient_boosting':'HistGradientBoosting','xgboost':'XGBoost'}

def plot(filename,title,subtitle,key,maxval,formatter,order):
    W,H=820,365; left=210; width=510
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img">',f'<title>{escape(title)}</title>','<rect width="820" height="365" fill="#fff"/>',f'<text x="24" y="34" font-size="21" font-weight="bold" fill="#182534">{escape(title)}</text>',f'<text x="24" y="57" font-size="13" fill="#475569">{escape(subtitle)}</text>']
    for i,r in enumerate(order):
        k=r['method'];v=r[key];y=83+i*42;color='#176e69' if k=='morphtree_220' else '#8193a7'
        parts.extend([f'<text x="24" y="{y+17}" font-size="15" fill="#182534">{escape(NAMES[k])}</text>',f'<rect x="{left}" y="{y}" width="{width}" height="25" rx="3" fill="#edf1f5"/>',f'<rect x="{left}" y="{y}" width="{width*v/maxval:.2f}" height="25" rx="3" fill="{color}"/>',f'<text x="{left+width+12}" y="{y+17}" font-size="14" font-weight="bold" fill="#182534">{formatter(v)}</text>'])
    parts.append('<text x="24" y="350" font-size="12" fill="#475569">Exploratory FIT/SEARCH holdout; no Optuna; not independent EVAL/P9.</text></svg>')
    (ROOT/filename).write_text('\n'.join(parts)+'\n',encoding='utf8')

if __name__=='__main__':
    rows=DATA['rankings']['all']['methods']
    plot('direct_first_places.svg','First places on 222 common allocations','Ties included; MorphTree completed 222/248, other methods 248/248.','first_places_including_ties',max(r['first_places_including_ties'] for r in rows),str,sorted(rows,key=lambda r:-r['first_places_including_ties']))
    plot('direct_mean_rank.svg','Mean rank on 222 common allocations','Lower is better; exact ties receive the average rank.','mean_midrank',6,lambda v:f'{v:.2f}',rows)
