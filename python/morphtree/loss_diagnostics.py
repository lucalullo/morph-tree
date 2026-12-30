"""Bounded leaf loss reporting on labeled observations supplied by the caller."""

from copy import copy
from itertools import islice
from types import SimpleNamespace
import math
import sys

from .scalable_data import Input, scalar
from .scalable_target import label_scalar
from .source_markers import controlled_source


_FLOAT_SCALE = 1 << 1074


def _encoded_loss(value):
    numerator, denominator = value.as_integer_ratio()
    return numerator << (1074 - (denominator.bit_length() - 1))


def _vector(value, rows, description):
    if (controlled_source(value) or isinstance(value, (str, bytes, dict))
            or getattr(value, 'ndim', 1) != 1 or not hasattr(value, '__len__') or len(value) != rows):
        raise ValueError(f'Provide one {description} per observation')
    from .scalable import _reject_masked
    _reject_masked(value)
    return iter(value)


def report(estimator, X, y, groups, *, legacy=None):
    from .experimental_introspection import _verified_leaf_route
    from .scalable import Family, _read_fitted_block, point_loss, inference_seconds

    estimator._ordinary_context_guard()
    source = Input(X)
    if legacy is None:
        family = estimator.model_
        if not isinstance(family, Family):
            raise ValueError('Leaf diagnostics require a fitted MorphTree ensemble')
        fitted_vocabulary = estimator._prediction_schema(source)
        members, task, width = family.models, family.task, source.width
        depth = family.params.max_depth
    else:
        from ._experimental.target import _NamedRows
        from .data import validate_X

        legacy._fitted()
        if source.n > 100000 or source.n * source.width > 2000000:
            raise ValueError('Historical diagnostic input exceeds the original inference limits')
        members = [model.model_ for model in legacy.model_.components]
        task, width = legacy.task_, legacy.encoder_.width_
        depth = max(member.params.max_depth for member in members)
    targets = _vector(y, source.n, 'target')
    units = _vector(groups, source.n, 'group identifier')
    classes = [] if task == 'regression' else list(estimator.classes_)
    index = {value: i for i, value in enumerate(classes)}
    trees = sum(len(member.trees) for member in members)
    resources = estimator._resources()
    if estimator.time_budget == 'auto':
        resources.configure_time(2 * inference_seconds(source.n, width, trees, depth))
    # One row block covers one traversal at a time, independent of tree count.
    # Cell storage grows with actually observed groups and is bounded separately.
    per_row = 4 * (max(width, source.width) * 72 + len(members) * (64 + len(classes)*40) + 768)
    block_size = max(1, min(source.n, 4096, resources.bytes_limit // (2 * per_row)))
    block_memory = block_size * per_row
    resources.reserve(block_memory, 'Leaf diagnostic row block')
    allowance = block_memory + trees * 192
    resources.reserve(allowance, 'Leaf diagnostic block and tree counters')
    cells = {}
    total = consumed = 0
    for start in range(0, source.n, block_size):
        resources.check()
        stop = min(start + block_size, source.n)
        rows = stop - start
        if legacy is None:
            table = _read_fitted_block(source, resources, start, stop, fitted_vocabulary=fitted_vocabulary)
        raw_targets = list(islice(targets, stop-start))
        group_block = [label_scalar(value) for value in islice(units, stop-start)]
        if (len(raw_targets) != rows or len(group_block) != rows
                or any(group is None or group == '' for group in group_block)):
            raise ValueError('Targets and nonempty group identifiers must align with observations')
        if task == 'regression':
            codes = [scalar(value) for value in raw_targets]
            if any(type(value) not in (int, float) for value in codes):
                raise ValueError('Regression diagnostics require finite numeric targets')
        else:
            try:
                codes = [index[label_scalar(value)] for value in raw_targets]
            except KeyError as error:
                raise ValueError('Diagnostic targets must belong to fitted classes') from error
        if legacy is None:
            transform = family.encoder.transform
            encoded = transform(table)
            # Share the exact fitted block locally. If prediction subdivides
            # it to fit its own allowance, encode each distinct subtable as usual.
            predictor = copy(family)
            predictor.encoder = SimpleNamespace(
                transform=lambda block, table=table, encoded=encoded, transform=transform:
                encoded if block is table else transform(block))
            predictions = predictor.probabilities(table, resources)
            del predictor, table
        else:
            columns = (source.column(j, start, stop) for j in range(source.width))
            block = _NamedRows(list(zip(*columns, strict=True)), source.names)
            legacy_rows = legacy.encoder_.transform(block)
            predictions = legacy.model_.probabilities_or_values(legacy_rows)
            encoded = validate_X(legacy_rows, width)
            if len(encoded) != rows:
                raise ValueError('Historical diagnostic input row count changed')
            del block, legacy_rows
        try:
            losses = point_loss(task, codes, predictions)
        except OverflowError as error:
            raise ValueError('Leaf diagnostics require finite point losses') from error
        if any(not math.isfinite(value) or value < 0 for value in losses):
            raise ValueError('Leaf diagnostics require finite nonnegative point losses')
        exact = [_encoded_loss(value) for value in losses]
        del raw_targets, predictions, losses
        total += sum(exact)
        consumed += rows
        labels = [None] * rows if task == 'regression' else codes
        tree_id = 0
        for member in members:
            bins = member.backend.bin(member.binner, encoded)
            for tree in member.trees:
                resources.check()
                route = _verified_leaf_route(member, tree, bins, rows, routes_only=True)
                for leaf, group, label, loss in zip(route, group_block, labels, exact, strict=True):
                    key = (tree_id, leaf, group, label)
                    cell = cells.get(key)
                    if cell is None:
                        allowance += 768 + sys.getsizeof(group)
                        resources.reserve(allowance, 'Leaf diagnostic groups, cells and returned report')
                        cell = cells[key] = [0, 0]
                    cell[0] += 1
                    cell[1] += loss
                tree_id += 1
            del bins
        del encoded, exact, labels, codes, group_block
    resources.check()
    if consumed != source.n or any(True for _ in islice(targets, 1)) or any(True for _ in islice(units, 1)):
        raise ValueError('Targets and group iterators must match the declared observation count')
    conserved = [[0, 0] for _ in range(trees)]
    result = []
    ordered = sorted(cells, key=lambda key: (key[0], key[1], isinstance(key[2], str), key[2], key[3]))
    for position, key in enumerate(ordered):
        if position % 1024 == 0:
            resources.check()
        tree, leaf, group, label = key
        count, loss = cells.pop(key)
        conserved[tree][0] += count
        conserved[tree][1] += loss
        try:
            # The exact integer ratio is rounded only when returned as a float.
            aggregate = loss / _FLOAT_SCALE
        except OverflowError as error:
            raise ValueError('Leaf diagnostic loss total exceeds the floating-point range') from error
        result.append(dict(tree=tree, leaf=leaf, group=group, target_class=None if label is None else classes[label],
                           rows=count, loss_sum=aggregate))
    resources.check()
    if any((count, loss) != (source.n, total) for count, loss in conserved):
        raise ValueError('Leaf diagnostic support or loss failed conservation')
    return dict(scope='CALLER_LABELED_OBSERVATIONS', observations=source.n, trees=trees, groups_independent=None,
                loss='MSE' if task == 'regression' else 'log-loss',
                mean_loss=total / (_FLOAT_SCALE * source.n), cells=result)
