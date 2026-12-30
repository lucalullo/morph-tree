"""Read-only tree usage and perturbation diagnostics on ordinary caller data.

Split counts describe fitted structure, not predictive importance, and neither
perturbations nor reference contrasts establish causality or independence.
"""
from array import array
from collections import Counter
from math import fsum, isfinite
import random
from statistics import mean, pstdev

from .scalable_data import Input, Table, scalar
from .scalable_target import label_scalar
from .source_markers import controlled_source


class FeatureReport(dict):
    """JSON-compatible report. Only the displayed preview is bounded."""

    @staticmethod
    def _label(value):
        # Keep long column names and control characters out of terminal layout.
        text = str(value)
        return ''.join(c if c.isprintable() else repr(c)[1:-1] for c in text[:96]) + ('…' if len(text) > 96 else '')

    def _preview(self):
        """Share the same rows and units between text and notebook output."""
        from heapq import nlargest
        limit = 20
        def count(n, unit):
            return f"{n} {unit}" + ('' if n == 1 else 's')

        method = self.get('method')
        rows = self.get('features', ())
        variant = self._label(self.get('variant', 'selected'))
        if method == 'split':
            title = 'Split usage'
            note = (f"{count(self['total_splits'], 'split')} in {count(self['total_trees'], 'tree')}. "
                    "Split shares describe how often a feature is used.")
            columns = ('Feature', 'Split share', 'Splits', 'Trees', 'Root splits', 'Mean depth')
            data = [(r['feature'], f"{r['importance']:.2%}", r['split_count'], r['tree_count'],
                     r['root_count'], 'N/A' if r['mean_depth'] is None else f"{r['mean_depth']:.4g}")
                    for r in rows[:limit]]
            if self.get('by_class'):
                note += " See by_class for the ranking within each class."
        elif method == 'permutation':
            title = 'Permutation importance'
            metric = self._label(self['metric'])
            grouping = ' within groups' if self['within_groups'] else ''
            note = (f"Baseline {metric} {self['baseline_loss']:.6g} on {count(self['observations'], 'observation')}. "
                    f"{count(self['n_repeats'], 'shuffle')} per active feature{grouping}. Negative changes indicate lower loss.")
            if self.get('by_class'):
                note += " See by_class in each feature entry for individual class estimates."
            columns = ('Feature', 'Mean loss change', 'Std. dev.')
            data = [(r['feature'], f"{r['importance']:+.6g}", f"{r['std']:.6g}") for r in rows[:limit]]
        elif method == 'structural_interactions':
            title = 'Shared decision paths'
            note = 'These pairs occur on the same path. Counts alone do not measure predictive interactions.'
            rows = self['interactions']
            columns = ('Feature pair', 'Ancestor-descendant count', 'Trees')
            data = [(f"{self._label(r['feature_a'])} × {self._label(r['feature_b'])}",
                     r['ancestor_descendant_count'], r['tree_count']) for r in rows[:limit]]
        elif method == 'reference_contrast':
            title = 'Local prediction contrast'
            outputs = self['output_names'][:3]
            width = len(outputs)
            note = (f"Observation 1 of {self['observations']} (row 0). Signed contributions compare this prediction with "
                    f"{count(self['reference_rows'], 'reference row')} using {count(self['n_orders'], 'sampled order')} per row.")
            if len(self['output_names']) > width:
                note += f" Showing the first {width} of {len(self['output_names'])} outputs."
            columns = ('Quantity', *(self._label(label) for label in outputs))
            data = [('Baseline', *(f'{value:.6g}' for value in self['baseline'][:width])),
                    ('Prediction', *(f'{value:.6g}' for value in self['predictions'][0][:width]))]
            changes = self['contributions'][0]
            indices = nlargest(limit, range(len(rows)), key=lambda i: max(map(abs, changes[i][:width])))
            data.extend(('Δ ' + self._label(rows[i]), *(f'{value:+.6g}' for value in changes[i][:width]))
                        for i in indices)
        else:
            return 'MorphTree feature inspection', 'Use the report dictionary for details.', (), []
        if len(rows) > limit:
            note += f" Showing {limit} of {len(rows)} entries. See the report dictionary for all values."
        return f'MorphTree {title} ({variant})', note, columns, data

    def __repr__(self):
        title, note, columns, rows = self._preview()
        if not rows:
            return f'{title}\n{note}' + ('\nNo feature pairs observed.' if columns else '')
        cells = [tuple(self._label(value) for value in row) for row in (columns, *rows)]
        widths = [max(map(len, values)) for values in zip(*cells, strict=True)]
        lines = [row[0].ljust(widths[0]) + ''.join('  ' + v.rjust(w) for v, w in zip(row[1:], widths[1:], strict=True))
                 for row in cells]
        return '\n'.join([title, note, *lines])

    def _repr_html_(self):
        from html import escape
        title, note, columns, rows = self._preview()
        if not rows:
            empty = ' No feature pairs observed.' if columns else ''
            return f'<p><strong>{escape(title)}</strong></p><p>{escape(note + empty)}</p>'

        def cell(tag, value, numeric, scope=''):
            align = 'right' if numeric else 'left'
            style = f'text-align:{align};padding:.35em .6em;border-bottom:1px solid rgba(127,127,127,.23)'
            return f'<{tag}{scope} style="{style}">{escape(self._label(value))}</{tag}>'

        parts = ['<div style="max-width:100%;overflow-x:auto"><table style="width:100%;border-collapse:collapse;'
                 'font-variant-numeric:tabular-nums"><caption style="caption-side:top;text-align:left;padding:.5em 0">'
                 f'<strong>{escape(title)}</strong><br>{escape(note)}</caption><thead><tr>']
        parts.extend(cell('th', value, i > 0, ' scope="col"') for i, value in enumerate(columns))
        parts.append('</tr></thead><tbody>')
        for row in rows:
            parts.extend(('<tr>', cell('th', row[0], False, ' scope="row"')))
            parts.extend(cell('td', value, True) for value in row[1:])
            parts.append('</tr>')
        parts.append('</tbody></table></div>')
        return ''.join(parts)


def _view(estimator, variant):
    from .scalable import Family
    from .scalable_variants import active_metadata
    estimator._ordinary_context_guard()
    model = estimator._variant_view(variant)
    family = model.model_
    if type(family) is not Family or not family.models:
        raise ValueError('Feature inspection requires a fitted native MorphTree family')
    names = family.encoder.names
    names = list(names) if names is not None else list(range(len(family.encoder.columns)))
    return model, family, names, active_metadata(model)['name'], model._resources()


def _active_indices(family, width, res):
    active = set()
    for member in family.models:
        for tree in member.trees:
            res.check()
            for i, node in enumerate(tree.nodes):
                if i % 1024 == 0:
                    res.check()
                if not node.is_leaf:
                    if not 0 <= node.feature < width:
                        raise ValueError('Tree feature outside fitted schema')
                    active.add(node.feature)
    return sorted(active)


def _rows(names, counts, roots, supports, depths):
    total = sum(counts)
    rows = [dict(index=i, feature=name, split_count=counts[i], root_count=roots[i],
                 tree_count=supports[i], mean_depth=depths[i] / counts[i] if counts[i] else None,
                 importance=counts[i] / total if total else 0.) for i, name in enumerate(names)]
    return sorted(rows, key=lambda row: (-row['importance'], row['index']))


def get_feature_report(estimator, *, variant='selected'):
    """Return split counts, root and tree coverage, and mean split depths.

    Multiclass trees have a recorded output position; binary models share one
    score, so no independent split-count rankings are invented for both labels.
    Counts use all retained trees, including all Bag members, without gain or
    sample-support estimation. Unused features and constant models are retained.
    """
    model, family, names, variant, res = _view(estimator, variant)
    classes = list(model.classes_) if family.task == 'multiclass' else []
    width = len(names)
    res.reserve(1024 + width * (512 + 768 * len(classes)), 'Feature structure and returned report')
    totals = [[0] * width for _ in range(4)]
    per_class = [[[0] * width for _ in range(4)] for _ in classes]
    trees = 0
    for member in family.models:
        for tree_index, tree in enumerate(member.trees):
            res.check()
            trees += 1
            class_totals = per_class[tree_index % len(classes)] if classes else None
            counters = (totals,) if class_totals is None else (totals, class_totals)
            seen = set()
            for i, node in enumerate(tree.nodes):
                if i % 1024 == 0:
                    res.check()
                if not node.is_leaf:
                    j = node.feature
                    if not 0 <= j < width:
                        raise ValueError('Tree feature outside fitted schema')
                    for counts, roots, supports, depths in counters:
                        counts[j] += 1
                        roots[j] += i == 0
                        depths[j] += node.depth
                    seen.add(j)
            for j in seen:
                for counts, roots, supports, depths in counters:
                    supports[j] += 1
    result = FeatureReport(method='split', variant=variant, family=family.family,
                           task=family.task, total_trees=trees, total_splits=sum(totals[0]),
                           scope='FITTED_TREE_STRUCTURE_NOT_PREDICTIVE_OR_CAUSAL_IMPORTANCE',
                           features=_rows(names, *totals),
                           by_class=[dict(class_label=label, total_splits=sum(counts[0]),
                                          features=_rows(names, *counts))
                                     for label, counts in zip(classes, per_class)] if classes else None)
    res.check()
    return result


def feature_importances(estimator):
    """Normalized split counts in original fitted feature order, or all zeros."""
    import numpy as np
    report = get_feature_report(estimator)
    result = np.zeros(len(report['features']), dtype=np.float64)
    for row in report['features']:
        result[row['index']] = row['importance']
    return result


def get_feature_interactions(estimator, *, variant='selected'):
    """Count distinct feature pairs along ancestor-descendant paths.

    Each descendant split contributes once per distinct ancestor feature.
    Tree count records presence, not repeated paths, and no interaction effect
    or causal claim is made from this structural co-occurrence.
    """
    model, family, names, variant, res = _view(estimator, variant)
    counts, tree_counts = Counter(), Counter()
    base = 1024 + len(names) * 256
    for member in family.models:
        for tree in member.trees:
            res.check()
            stack = [(0, frozenset())]
            seen = set()
            while stack:
                res.check()
                i, ancestors = stack.pop()
                node = tree.nodes[i]
                if node.is_leaf:
                    continue
                j = node.feature
                if not 0 <= j < len(names):
                    raise ValueError('Tree feature outside fitted schema')
                for a in ancestors:
                    if a == j:
                        continue
                    pair = (min(a, j), max(a, j))
                    if pair not in counts:
                        res.reserve(base + (len(counts) + 1) * 640, 'Feature interaction counters and output')
                    counts[pair] += 1
                    seen.add(pair)
                next_ancestors = ancestors | {j}
                stack.append((node.right, next_ancestors))
                stack.append((node.left, next_ancestors))
            tree_counts.update(seen)
    rows = [dict(index_a=a, feature_a=names[a], index_b=b, feature_b=names[b],
                 ancestor_descendant_count=counts[a, b], tree_count=tree_counts[a, b])
            for a, b in sorted(counts, key=lambda pair: (-counts[pair], pair))]
    res.check()
    return FeatureReport(method='structural_interactions', variant=variant, family=family.family,
                         scope='ANCESTOR_DESCENDANT_SPLIT_COOCCURRENCE_NOT_PREDICTIVE_INTERACTION',
                         interactions=rows)


def _ordered_table(model, X, res):
    from .scalable import _read_fitted_block
    source = Input(X)
    vocabulary = model._prediction_schema(source)
    table = _read_fitted_block(source, res, 0, source.n, fitted_vocabulary=vocabulary)
    names = model.model_.encoder.names
    if names is not None and table.names != names:
        positions = {name: j for j, name in enumerate(table.names)}
        order = [positions[name] for name in names]
        table = Table(tuple(table.columns[j] for j in order), tuple(table.kinds[j] for j in order),
                      tuple(table.vocab[j] for j in order), len(table), names)
    return table


def _vector(value, rows, label):
    if (controlled_source(value) or isinstance(value, (str, bytes, dict)) or
            getattr(value, 'ndim', 1) != 1 or not hasattr(value, '__len__') or len(value) != rows):
        raise ValueError('Provide one ordinary ' + label + ' per observation')
    from .scalable import _reject_masked
    _reject_masked(value)
    return iter(value)


def _targets(model, y, n, res):
    result = []
    classes = list(model.classes_)
    mapping = {label: i for i, label in enumerate(classes)}
    for i, value in enumerate(_vector(y, n, 'target')):
        if i >= n:
            raise ValueError('Target iterator/length mismatch')
        if i % 4096 == 0:
            res.check()
        if model.task_ == 'regression':
            value = scalar(value)
            if type(value) not in (int, float):
                raise ValueError('Finite numeric targets required')
            result.append(value)
        else:
            value = label_scalar(value)
            if value not in mapping:
                raise ValueError('Target class not present in the fitted model')
            result.append(mapping[value])
    if len(result) != n:
        raise ValueError('Target iterator/length mismatch')
    return result


def _group_indices(groups, n, res):
    if groups is None:
        return None
    result = {}
    for i, value in enumerate(_vector(groups, n, 'group identifier')):
        if i >= n:
            raise ValueError('Group iterator/length mismatch')
        if i % 4096 == 0:
            res.check()
        key = label_scalar(value)
        if key is None or key == '':
            raise ValueError('Nonempty group identifiers required')
        result.setdefault(key, []).append(i)
    if sum(map(len, result.values())) != n:
        raise ValueError('Group iterator/length mismatch')
    return list(result.values())


def _configuration(n, seed, label, maximum):
    if type(n) is not int or not 1 <= n <= maximum or type(seed) is not int:
        raise ValueError(f'{label} must be an integer in [1, {maximum}] and random_state an integer')
    return random.Random(seed)


def _prediction(family, table, resources):
    # Family owns the exact Boost/Bag aggregation and fitted preprocessing.
    # Passing one shared Resources object avoids restarting time budgets.
    resources.check()
    result = family.probabilities(table, resources)
    resources.check()
    return result


def _losses(family, table, labels, classes, res):
    from .scalable import point_loss
    try:
        values = point_loss(family.task, labels, _prediction(family, table, res))
        try:
            average = fsum(values) / len(labels)
        except OverflowError:
            # Individual squared errors can be finite even when their sum overflows.
            average = mean(values)
        if not isfinite(average):
            raise ValueError('Non-finite loss')
        by_class = None
        if classes:
            groups = [[] for _ in classes]
            for label, value in zip(labels, values, strict=True):
                groups[label].append(value)
            by_class = [fsum(v / len(g) for v in g) if g else None for g in groups]
        return average, by_class
    except (OverflowError, FloatingPointError) as error:
        raise ValueError('Feature inspection requires finite losses') from error


def permutation_importance(estimator, X, y, *, variant='selected', n_repeats=5,
                           random_state=0, groups=None):
    """Evaluate increased MSE/log-loss after shuffling each feature.

    All rows are used and data are not mutated. Optional groups restrict each
    shuffle *within* its group. Classification class-specific scores condition
    on the true class; missing classes have ``None`` scores. A negative mean
    means the perturbation reduced this loss. Scores depend on the caller's
    observations, not on independent validation automatically.
    """
    rng = _configuration(n_repeats, random_state, 'n_repeats', 100)
    model, family, names, variant, res = _view(estimator, variant)
    active = set(_active_indices(family, len(names), res))
    if len(active) * n_repeats > 4096:
        raise ValueError('Permutation inspection allows at most 4096 perturbations; reduce n_repeats')
    table = _ordered_table(model, X, res)
    n = len(table)
    classes = list(model.classes_)
    res.reserve(table.storage_bytes * 2 + n * (384 + 128 * max(1, len(classes))) +
                len(names) * (768 + n_repeats * (64 + len(classes) * 48)), 'Permutation workspace and report')
    labels = _targets(model, y, n, res)
    class_counts = Counter(labels) if classes else None
    group_indices = _group_indices(groups, n, res)
    baseline, class_baselines = _losses(family, table, labels, classes, res)
    rows = []
    for j, name in enumerate(names):
        # No tree reads an unused feature; its valid perturbations are exact no-ops.
        changes = [] if j in active else [0.] * n_repeats
        class_changes = [[] if j in active or base is None else [0.] * n_repeats
                         for base in (class_baselines or ())]
        source = table.columns[j]
        for _ in range(n_repeats if j in active else 0):
            res.check()
            ids = list(range(n))
            if group_indices is None:
                rng.shuffle(ids)
            else:
                for group in group_indices:
                    shuffled = list(group)
                    rng.shuffle(shuffled)
                    for target, original in zip(group, shuffled):
                        ids[target] = original
            columns = list(table.columns)
            columns[j] = array(source.typecode, (source[i] for i in ids))
            perturbed = Table(tuple(columns), table.kinds, table.vocab, n, table.names)
            loss, class_losses = _losses(family, perturbed, labels, classes, res)
            changes.append(loss - baseline)
            if classes:
                for i, (value, before) in enumerate(zip(class_losses, class_baselines)):
                    if before is not None:
                        class_changes[i].append(value - before)
        rows.append(dict(index=j, feature=name, importance=mean(changes),
                         std=pstdev(changes), values=changes,
                         by_class=[dict(class_label=label, importance=mean(values) if values else None,
                                        std=pstdev(values) if values else None, values=values)
                                   for label, values in zip(classes, class_changes)] if classes else None))
    rows.sort(key=lambda row: (-row['importance'], row['index']))
    res.check()
    return FeatureReport(method='permutation', variant=variant, family=family.family,
                         metric='MSE' if family.task == 'regression' else 'log-loss',
                         baseline_loss=baseline, observations=n, n_repeats=n_repeats,
                         random_state=random_state, within_groups=groups is not None,
                         evaluated_perturbations=len(active) * n_repeats,
                         group_count=None if group_indices is None else len(group_indices),
                         by_class=[dict(class_label=label, baseline_loss=loss, observations=class_counts[i])
                                   for i, (label, loss) in enumerate(zip(classes, class_baselines))] if classes else None,
                         scope='CALLER_OBSERVATIONS_INDEPENDENCE_UNVERIFIED', features=rows)


def get_feature_importance(estimator, X=None, y=None, *, method='split', variant='selected',
                           n_repeats=5, random_state=0, groups=None):
    """Dispatch explicitly between split usage and predictive permutation loss."""
    if method == 'split':
        if X is not None or y is not None or groups is not None:
            raise ValueError('Split importance does not accept observations or groups')
        return get_feature_report(estimator, variant=variant)
    if method == 'permutation':
        if X is None or y is None:
            raise ValueError('Permutation importance requires caller-supplied X and y')
        return permutation_importance(estimator, X, y, variant=variant, n_repeats=n_repeats,
                                      random_state=random_state, groups=groups)
    raise ValueError("method must be 'split' or 'permutation'")


def _outputs(family, table, res):
    import numpy as np
    from .prediction_output import probability_array
    values = np.asarray(_prediction(family, table, res), dtype=np.float64)
    if family.task == 'regression':
        if not np.isfinite(values).all():
            raise ValueError('Non-finite prediction')
        return values.reshape(-1, 1)
    if family.task == 'binary':
        values = np.column_stack((1. - values, values))
    return probability_array(values, len(values[0]), n_samples=len(table), check=res.check)


def explain_prediction(estimator, X, *, reference, variant='selected', n_orders=8, random_state=0):
    """Reference-based, order-averaged local prediction contributions.

    Each explicit reference row is progressively replaced by the query's
    features, with deterministic random orderings. Signed marginal differences
    telescope to prediction minus mean reference prediction. Probabilities are
    explained directly in classifier output space (including Bag). This is an
    order-sampled reference contrast, not exact TreeSHAP or a causal explanation.
    No training rows are retained or selected implicitly.
    """
    import numpy as np
    rng = _configuration(n_orders, random_state, 'n_orders', 64)
    model, family, names, variant, res = _view(estimator, variant)
    table = _ordered_table(model, X, res)
    background = _ordered_table(model, reference, res)
    n, width, refs = len(table), len(names), len(background)
    classes = list(model.classes_)
    outputs = max(1, len(classes))
    active = _active_indices(family, width, res)
    if refs * n_orders * max(0, len(active) - 1) > 4096 or active and refs * n_orders > 4096:
        raise ValueError('Reference explanation requires at most 4096 intermediate predictions/orders; reduce reference or n_orders')
    res.reserve((table.storage_bytes + background.storage_bytes) * 2 + n * width * outputs * 64 +
                (n + refs) * outputs * 256 + n * width * 32, 'Explanation workspace and returned contributions')
    predictions = _outputs(family, table, res)
    background_predictions = _outputs(family, background, res)
    contributions = np.zeros((n, width, outputs), dtype=np.float64)
    repeats = refs * n_orders
    # Probabilities are bounded. For regression even summing pre-divided values
    # can overflow near the largest finite float, so use an exact accumulator.
    if family.task == 'regression':
        baseline = np.array([mean(map(float, background_predictions[:, 0]))])
    else:
        baseline = background_predictions.mean(axis=0)
    for row in range(refs if active else 0):
        # Unused fields never influence any tree. Keep them at the reference.
        initial = [array(column.typecode, [column[row]]) * n for column in background.columns]
        for _ in range(n_orders):
            res.check()
            columns, vocab = list(initial), list(background.vocab)
            previous = background_predictions[row]
            order = active.copy()
            rng.shuffle(order)
            for step, feature in enumerate(order):
                res.check()
                columns[feature], vocab[feature] = table.columns[feature], table.vocab[feature]
                if step + 1 == len(active):
                    current = predictions
                else:
                    hybrid = Table(tuple(columns), table.kinds, tuple(vocab), n, table.names)
                    current = _outputs(family, hybrid, res)
                with np.errstate(over='raise', invalid='raise'):
                    try:
                        contributions[:, feature, :] += current / repeats - previous / repeats
                    except FloatingPointError as error:
                        raise ValueError('Non-finite local contributions') from error
                previous = current
    res.check()
    with np.errstate(over='ignore', invalid='ignore'):
        reconstruction = contributions.sum(axis=1) + baseline
        # A large prediction on another row cannot excuse a bad reconstruction.
        scale = np.maximum(1., np.maximum(np.abs(predictions), np.abs(baseline)))
        reconstructed = np.all(np.abs(reconstruction - predictions) <= 1e-10 * scale)
    if not np.isfinite(contributions).all() or not reconstructed:
        raise ValueError('Local explanation failed finite reconstruction')
    return FeatureReport(method='reference_contrast', variant=variant, family=family.family,
                         scope='ORDER_SAMPLED_REFERENCE_CONTRAST_NOT_EXACT_TREESHAP_OR_CAUSAL',
                         features=names, output_names=classes or ['prediction'],
                         baseline=baseline.tolist(), predictions=predictions.tolist(),
                         contributions=contributions.tolist(), observations=n, reference_rows=refs,
                         n_orders=n_orders, random_state=random_state,
                         evaluated_intermediate_predictions=refs * n_orders * max(0, len(active) - 1))
