"""Read-only public views over fitted weights and recorded training events."""
import csv
from io import StringIO
import json
from .artifact_paths import local_artifact_path
from .persistence import atomic_text


_REPORT_CSS = """
:root {color-scheme:light dark;--paper:#fff;--ink:#172d39;--muted:#465e69;
       --accent:#066b62;--rule:#d8e2e4;--wash:#f3f8f8}
@media (prefers-color-scheme:dark) {
 :root {--paper:#111d23;--ink:#eef5f7;--muted:#b9c9d2;--accent:#69e0c9;
        --rule:#344851;--wash:#192c34}
}
body {background:var(--paper);color:var(--ink);font:1rem/1.5 system-ui,sans-serif;
      margin:0;padding:clamp(1rem,5vw,3.5rem);overflow-wrap:anywhere}
main {max-width:56rem;margin:auto}
header {border-top:.25rem solid var(--accent);padding-top:1.15rem}
header strong {color:var(--accent);letter-spacing:.025em}
h1,h2 {line-height:1.2;letter-spacing:-.02em;margin:.4rem 0}
h1 {font-size:clamp(1.7rem,5vw,2.4rem)}
h2 {font-size:1.18rem;margin:1.75rem 0 .65rem}
p {color:var(--muted);max-width:68ch;margin:.65rem 0}
table {border-collapse:collapse;table-layout:fixed;width:100%;text-align:left}
caption {text-align:left;break-after:avoid}
th,td {padding:.6rem .8rem;border-bottom:1px solid var(--rule);vertical-align:top}
th {width:39%;font-weight:550;color:var(--muted)}
td {font-variant-numeric:tabular-nums}
tr:nth-child(odd) {background:var(--wash)}
summary {cursor:pointer;color:var(--accent);font-weight:550}
summary:focus-visible {outline:2px solid currentColor;outline-offset:3px}
pre {font-size:.875rem;tab-size:2}
@media(max-width:30rem) {th,td {padding:.5rem .3rem;font-size:.925rem}}
@media print {
 :root {color-scheme:light;--ink:#111;--muted:#333;--accent:#164a45;
        --rule:#bbb;--paper:#fff;--wash:#fff}
 body {padding:0;font-size:10pt}
 tr {break-inside:avoid}
 pre {max-height:none!important;overflow:visible!important}
}
"""


class TrainingReport(dict):
    """Portable snapshot. Does not include input rows, model weights or predictions."""
    def __repr__(self):
        from .product_quality import _text_report
        return _text_report('MorphTree training summary', self['summary'])

    def _tables(self, *, standalone=False):
        from .product_quality import table
        overview = 'Model summary' if standalone else 'MorphTree training summary'
        selection = {k: self[k] for k in ('evolution', 'optimization')}
        return ''.join(table(name, data, standalone=standalone) for name, data in (
            (overview, self['summary']), ('Recorded costs', self['costs']),
            ('Internal selection', selection),
        ))

    def _repr_html_(self):
        return self._tables()

    def _document(self):
        return (
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>MorphTree training report</title>'
            f'<style>{_REPORT_CSS}</style></head><body><main>'
            '<header><strong>MorphTree</strong><h1>Training report</h1>'
            '<p>SEARCH measures internal model selection. Use held-out data to assess '
            'performance on new observations.</p></header>'
            f'{self._tables(standalone=True)}</main></body></html>'
        )

    def export(self, path, *, overwrite=False):
        """Write a standalone report. CSV uses one JSON value per section/key."""
        path = local_artifact_path(path)
        extension = path.suffix.lower()
        if type(overwrite) is not bool:
            raise TypeError('overwrite must be a bool')
        if extension == '.json':
            text = json.dumps(self, ensure_ascii=False, indent=2, allow_nan=False)
        elif extension == '.csv':
            stream = StringIO(newline='')
            writer = csv.writer(stream)
            writer.writerow(('section', 'key', 'value_json'))
            for name, section in self.items():
                for key, value in (section.items() if isinstance(section, dict) else enumerate(section)):
                    writer.writerow((name, key, json.dumps(value, ensure_ascii=False, allow_nan=False)))
            text = stream.getvalue()
        elif extension == '.html':
            text = self._document()
        else:
            raise ValueError('Choose an .html, .csv or .json file')
        atomic_text(path, text, replace_existing=overwrite)
        return path


def _axis(ax, *, figsize=(8, 4.5)):
    if ax is None:
        try:
            from matplotlib import pyplot
        except ImportError as exc:
            raise ImportError('Install matplotlib to create plots') from exc
        _, ax = pyplot.subplots(figsize=figsize, layout='constrained')
    return ax


def _bars(pairs, title, xlabel, ax, top, *, by_magnitude=False):
    if type(top) is not int or top < 1:
        raise ValueError('top must be a positive integer')
    # Loss increases are ranked by signed value. Local effects use magnitude.
    items = sorted(pairs, key=lambda p: abs(p[1]) if by_magnitude else p[1],
                   reverse=True)[:top][::-1]
    ax = _axis(ax)
    positions = range(len(items))
    ax.barh(positions, [v for k, v in items], color=['#177e77' if v >= 0 else '#c45b42' for k,v in items])
    # Feature and class names are literal labels, even if they contain dollar signs.
    ax.set_yticks(positions, [str(k) for k, _ in items], parse_math=False)
    ax.set_title(title if items else title + ' (no observations)', parse_math=False)
    ax.set_xlabel(xlabel)
    return ax


class Inspection:
    """User-facing inspection methods. Training never invokes this mixin."""
    @property
    def feature_importances_(self):
        """Normalized split counts in original input order."""
        if not hasattr(self, 'model_'):
            raise AttributeError('feature_importances_ requires a fitted model')
        from .feature_inspection import feature_importances
        return feature_importances(self)

    def get_feature_report(self, *, variant='selected'):
        from .feature_inspection import get_feature_report
        return get_feature_report(self, variant=variant)

    def get_feature_importance(self, X=None, y=None, *, method='split', **kwargs):
        from .feature_inspection import get_feature_importance
        return get_feature_importance(self, X, y, method=method, **kwargs)

    def get_feature_interactions(self, *, variant='selected'):
        from .feature_inspection import get_feature_interactions
        return get_feature_interactions(self, variant=variant)

    def permutation_importance(self, X, y, **kwargs):
        from .feature_inspection import permutation_importance
        return permutation_importance(self, X, y, **kwargs)

    def explain_prediction(self, X, *, reference, **kwargs):
        from .feature_inspection import explain_prediction
        return explain_prediction(self, X, reference=reference, **kwargs)

    def training_report(self):
        """Summarize the original fit. SEARCH values precede refit."""
        costs = self.cost_report()
        summary = self.summary()
        keys = ('task', 'family', 'fit_status', 'final_scalar_trees', 'mutations_accepted',
                'active_variant', 'active_training_role', 'active_model_SEARCH_loss',
                'selection_metric', 'SEARCH_loss', 'SEARCH_loss_applies_to_active_model',
                'SEARCH_is_independent_TEST', 'Optuna_outcome',
                'stop_reason', 'total_seconds')
        evolution = [{k: row.get(k) for k in ('generation','decision','parent_SEARCH','child_SEARCH')}
                     for row in self.get_mutation_history()]
        numeric = [dict(trial=e.get('number'), loss=e.get('SEARCH')) for e in self.report_.get('events', ())
                   if e['event'] in ('NUMERIC_BASELINE', 'OPTUNA_COMPLETE')]
        return TrainingReport(summary={k: summary[k] for k in keys}, costs=costs,
                              evolution=evolution, optimization=numeric)

    def plot_importance(self, *, report=None, top=15, ax=None):
        """Supply a computed permutation report to plot predictive loss changes."""
        if report is None:
            report = self.get_feature_report()
        if report.get('method') not in ('split', 'permutation'):
            raise ValueError('Supply a split or permutation importance report')
        if report['method'] == 'split':
            title, label = 'Feature usage', 'Share of splits'
        else:
            title, label = 'Permutation importance', 'Mean increase in loss'
        return _bars([(r['feature'], r['importance']) for r in report['features']],
                     title, label, ax, top)

    def plot_interactions(self, *, top=15, ax=None):
        rows = self.get_feature_interactions()['interactions']
        return _bars([(f"{r['feature_a']} × {r['feature_b']}", r['tree_count']) for r in rows],
                     'Shared decision paths', 'Trees containing the pair on a path', ax, top)

    def plot_training(self, *, ax=None):
        cost = self.cost_report()
        stages = cost.get('wall_seconds_by_stage')
        title = 'Training time by stage' if stages else 'Native fit time only'
        times = stages or cost['native_fit_seconds_by_phase']
        return _bars(list(times.items()), title, 'Seconds', ax, max(len(times), 1))

    def plot_evolution(self, *, ax=None):
        rows = self.training_report()['evolution']
        ax = _axis(ax)
        observations = False
        for key, label, marker in [('parent_SEARCH','Parent','o'), ('child_SEARCH','Candidate','x')]:
            pairs = [(i, r[key]) for i,r in enumerate(rows,1) if r[key] is not None]
            if pairs:
                ax.scatter(*zip(*pairs, strict=True), label=label, marker=marker)
                observations = True
        if observations:
            ax.legend()
        ax.set(title='Structural search' if observations else 'No recorded mutation losses',
               xlabel='Attempt', ylabel='Internal SEARCH loss')
        return ax

    def plot_optimization(self, *, ax=None):
        rows = [r for r in self.training_report()['optimization'] if r['loss'] is not None]
        ax = _axis(ax)
        ax.plot(range(len(rows)), [r['loss'] for r in rows], 'o-', color='#177e77')
        step = max(1, (len(rows)+11)//12)
        ax.set_xticks(range(0,len(rows),step), ['Baseline' if r['trial'] is None else str(r['trial'])
                                                for r in rows[::step]])
        ax.set(title='Numerical selection' if rows else 'No recorded trials or baseline',
               xlabel='Trial', ylabel='Internal SEARCH loss')
        return ax

    def plot_tree(self, tree_index=0, *, member=0, max_depth=3, ax=None):
        """Display a bounded tree in encoded bins. L/R denote child edges."""
        self._ordinary_context_guard()
        fitted = getattr(self, 'model_', None)
        if fitted is None:
            raise RuntimeError('Not fitted')
        if any(type(n) is not int or n < 0 for n in (tree_index, member, max_depth)) or max_depth > 6:
            raise ValueError('Use nonnegative integer indices and depth up to 6')
        members = fitted.models
        if member >= len(members):
            raise IndexError(f'Member {member} is out of range for {len(members)} members')
        trees = members[member].trees
        if tree_index >= len(trees):
            raise IndexError(f'Tree {tree_index} is out of range for {len(trees)} trees in member {member}')
        tree = trees[tree_index]
        names = self.feature_names_in_
        levels = min(max_depth, max(node.depth for node in tree.nodes))
        size = (max(8, 1.65 * 2 ** levels), max(3, (levels + 1) * 1.25))
        ax = _axis(ax, figsize=size)
        def visit(i, depth, x, span):
            node = tree.nodes[i]
            if node.is_leaf:
                text = f'{node.value:.5g}'
            else:
                feature = names[node.feature] if names is not None else f'x{node.feature}'
                column = fitted.encoder.columns[node.feature]
                if column['kind'] == 'categorical':
                    # Nominal equality routes the two reserved codes independently.
                    missing = len(column['vocabulary']) + 1
                    na = 'L' if node.threshold_bin == missing else 'R'
                    unseen = 'L' if node.threshold_bin == missing + 1 else 'R'
                    rule = f'code = {node.threshold_bin}\nNA {na} · unseen {unseen}'
                else:
                    rule = f'bin ≤ {node.threshold_bin} · NA {"L" if node.missing_left else "R"}'
                text = f'{feature}\n{rule}'
                if depth == max_depth:
                    text += '\n…'
                else:
                    for side, index, shift in [('L',node.left,-span),('R',node.right,span)]:
                        ax.plot([x,x+shift], [-depth,-depth-1], color='#8799a6', zorder=0)
                        ax.text(x+shift*.5, -depth-.5, side, ha='center', va='center', fontsize=8)
                        visit(index, depth+1, x+shift, span*.5)
            ax.text(x, -depth, text, ha='center', va='center', fontsize=8, parse_math=False,
                    color='white', bbox=dict(boxstyle='round,pad=.35', fc='#177e77' if node.is_leaf else '#334965', ec='none'))
        visit(0,0,.5,.25)
        ax.set(xlim=(0,1), ylim=(-levels-.5,.5), title=f'Member {member} · scalar tree {tree_index}')
        ax.set_axis_off()
        return ax

    def plot_explanation(self, report, *, row=0, output=0, top=15, ax=None):
        """Show signed changes for one observation and one output index."""
        if report.get('method') != 'reference_contrast':
            raise ValueError('Supply an explain_prediction report')
        if any(type(i) is not int or i < 0 for i in (row, output)):
            raise ValueError('Expected nonnegative row and output indices')
        if row >= len(report['predictions']):
            raise IndexError(f"Row {row} is out of range for {len(report['predictions'])} observations")
        if output >= len(report['output_names']):
            raise IndexError(f"Output {output} is out of range for {len(report['output_names'])} outputs")
        label = report['output_names'][output]
        title = f"{label} · {report['baseline'][output]:.5g} to {report['predictions'][row][output]:.5g}"
        pairs = [(name, change[output]) for name,change in
                 zip(report['features'], report['contributions'][row], strict=True)]
        return _bars(pairs, title, 'Contribution relative to reference', ax, top, by_magnitude=True)

    def export_options(self, *, variant='selected'):
        """Check standalone export eligibility without writing or training."""
        from .autonomous_export import eligibility
        from .scalable import Family
        from .scalable_variants import resolve
        self._ordinary_context_guard()
        name, entry = resolve(self, variant)
        view = self._variant_view(variant)
        status = eligibility(view)
        return dict(variant=name, predictor_supported=type(entry['model']) is Family,
                    trainer_supported=status['supported'], reason=status['reason'],
                    qualification=status['qualification'], qualification_scope=status['qualification_scope'])
