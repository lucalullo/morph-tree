"""Fixed chronological SOURCE roles for conditional out-of-fold diagnosis."""

from array import array
from dataclasses import dataclass
import hashlib
from struct import Struct


SCOPE = 'FORWARD_CONDITIONAL_ON_SELECTED_PROGRAM'


def indices_digest(indices):
    return hashlib.sha256(array('Q', indices)).hexdigest()


@dataclass(frozen=True)
class ForwardOOF:
    """Assign whole SOURCE groups to two fixed held windows and terminal SEARCH.

    The caller supplies periods in chronological order of the underlying
    clock, using inclusive endpoints and the same units for the embargo.
    Extra groups outside the admitted TRAIN and SEARCH design are excluded
    before supplying X and y. Labels, rows and plans contain no EVAL.
    """

    row_groups: tuple
    periods: tuple
    search_groups: tuple
    held_windows: tuple
    embargo: int
    min_train_rows: int
    min_held_rows: int

    def resolve(self, targets, class_count, resources):
        if (type(self.row_groups) is not tuple or len(self.row_groups) != len(targets)
                or type(self.periods) is not tuple or not self.periods
                or type(self.embargo) is not int or self.embargo < 0
                or any(type(n) is not int or n < 1 for n in (self.min_train_rows, self.min_held_rows))
                or type(self.held_windows) is not tuple or len(self.held_windows) != 2):
            raise ValueError('Aligned chronological SOURCE roles with two held windows required')
        group_count = len(self.periods)
        code = 'I' if len(targets) < 2**32 else 'Q'
        resources.reserve((2 * array(code).itemsize + 8) * len(targets)
                          + 360 * group_count + 64 * class_count,
                          'Chronological roles, held indices and class support')
        for index, interval in enumerate(self.periods):
            if index % 4096 == 0:
                resources.check()
            if (type(interval) is not tuple or len(interval) != 2
                    or any(type(period) is not int for period in interval)
                    or interval[0] > interval[1]):
                raise ValueError('Every chronological group needs an ordered integer interval')

        def groups(ids):
            if (type(ids) is not tuple or not ids or len(ids) > group_count
                    or any(type(i) is not int or not 0 <= i < group_count for i in ids)):
                raise ValueError('Every chronological window needs declared group IDs')
            values = set(ids)
            if len(values) != len(ids):
                raise ValueError('Repeated group in a chronological window')
            return values

        search_groups = groups(self.search_groups)
        search_start = min(self.periods[i][0] for i in search_groups)
        for group, (_, end) in enumerate(self.periods):
            if group % 4096 == 0:
                resources.check()
            if group not in search_groups and end + self.embargo >= search_start:
                raise ValueError('TRAIN must precede SEARCH by the declared embargo')

        held_groups = [groups(window) for window in self.held_windows]
        if (held_groups[0] & held_groups[1]
                or any(window & search_groups for window in held_groups)):
            raise ValueError('Chronological windows overlap or contain SEARCH groups')
        bounds = tuple((min(self.periods[g][0] for g in window),
                        max(self.periods[g][1] for g in window)) for window in held_groups)
        if bounds[0][1] >= bounds[1][0]:
            raise ValueError('Held windows must be chronologically ordered and disjoint')

        train, search = array(code), array(code)
        held = [array(code), array(code)]
        counts = [0] * group_count
        first_class_end = [None] * class_count
        encoded_group = Struct('<Q')
        group_hash = hashlib.sha256()
        for index, group in enumerate(self.row_groups):
            if index % 4096 == 0:
                resources.check()
            if type(group) is not int or not 0 <= group < group_count:
                raise ValueError('SOURCE row lacks a declared chronological group')
            counts[group] += 1
            group_hash.update(encoded_group.pack(group))
            if group in search_groups:
                search.append(index)
                continue
            for roster, window in zip(held, held_groups):
                if group in window:
                    roster.append(len(train))
                    break
            train.append(index)
            if class_count:
                label = targets[index]
                end = self.periods[group][1]
                previous = first_class_end[label]
                if previous is None or end < previous:
                    first_class_end[label] = end
        if not all(counts):
            raise ValueError('Chronological group roster contains an empty group')

        windows = []
        for (start, end), roster in zip(bounds, held):
            fit_rows = 0
            latest_fit = None
            for group, (_, last) in enumerate(self.periods):
                if group % 4096 == 0:
                    resources.check()
                if last + self.embargo >= start:
                    continue
                fit_rows += counts[group]
                if latest_fit is None or last > latest_fit:
                    latest_fit = last
            if fit_rows < self.min_train_rows or len(roster) < self.min_held_rows:
                raise ValueError('Insufficient SOURCE support in a fixed chronological window')
            if any(last is None or last + self.embargo >= start for last in first_class_end):
                raise ValueError('A chronological fitting prefix lacks a fitted class')
            # Commit the fitting roster before any learner acquisition. Its
            # native unsigned-64 encoding is identical to the OOF_FOLD receipt.
            fit_indices = array('Q')
            for position, source_index in enumerate(train):
                if position % 4096 == 0:
                    resources.check()
                if self.periods[self.row_groups[source_index]][1] + self.embargo < start:
                    fit_indices.append(position)
            if len(fit_indices) != fit_rows:
                raise ValueError('Chronological prefix differs from its declared group counts')
            fit_identity = hashlib.sha256(fit_indices).hexdigest()
            del fit_indices
            windows.append(dict(fit_rows=fit_rows, held_rows=len(roster), latest_fit_period=latest_fit,
                                held_start=start, held_end=end, fit_indices_sha256=fit_identity,
                                held_indices_sha256=indices_digest(roster)))

        from .scalable_receipts import sha
        identity = sha(dict(periods=self.periods, row_group_sha256=group_hash.hexdigest(),
                            search_groups=sorted(search_groups),
                            held_windows=[sorted(window) for window in held_groups], embargo=self.embargo,
                            min_train_rows=self.min_train_rows, min_held_rows=self.min_held_rows))
        receipt = dict(scope=SCOPE, source_schedule_sha256=identity, embargo=self.embargo,
                       train_rows=len(train), search_rows=len(search), search_start=search_start,
                       scored_train_rows=sum(map(len, held)), windows=windows)
        return ResolvedForwardOOF(self, train, search, tuple(held), receipt)


@dataclass(frozen=True)
class ResolvedForwardOOF:
    schedule: ForwardOOF
    train: array
    search: array
    held: tuple
    receipt: dict

    def fold_pairs(self, resources):
        """Generate one compact fitting roster at a time."""
        groups = self.schedule.row_groups
        periods = self.schedule.periods
        embargo = self.schedule.embargo
        for held, window in zip(self.held, self.receipt['windows']):
            resources.reserve((self.train.itemsize + 8) * len(self.train) + len(periods),
                              'Chronological prefix and receipt index workspace')
            start = window['held_start']
            eligible = bytearray(end + embargo < start for _, end in periods)
            prefix = array(self.train.typecode)
            for i, index in enumerate(self.train):
                if i % 4096 == 0:
                    resources.check()
                if eligible[groups[index]]:
                    prefix.append(i)
            if len(prefix) != window['fit_rows'] or indices_digest(prefix) != window['fit_indices_sha256']:
                raise ValueError('Chronological prefix changed after SOURCE validation')
            yield prefix, held


def validate_plan_receipt(plan, *, require_fitting_identity=False):
    """Validate the chronological claims that can be read from a saved plan."""
    def hash_value(value):
        return (type(value) is str and len(value) == 64
                and all(c in '0123456789abcdef' for c in value))

    fields = {'fit_rows', 'held_rows', 'latest_fit_period', 'held_start', 'held_end',
              'held_indices_sha256'}
    windows = plan['windows']
    if (plan['scope'] != SCOPE or not hash_value(plan['source_schedule_sha256'])
            or any(type(plan[k]) is not int or plan[k] < 1
                   for k in ('train_rows', 'search_rows', 'scored_train_rows'))
            or type(plan['embargo']) is not int or plan['embargo'] < 0
            or type(plan['search_start']) is not int or type(windows) is not list or len(windows) != 2):
        raise ValueError('Typed chronological SOURCE plan required')
    # Previously completed plans preserve their original weaker custody. All
    # new plans bind both fitting rosters; mixed-strength windows are invalid.
    bound = isinstance(windows[0], dict) and 'fit_indices_sha256' in windows[0]
    if require_fitting_identity and not bound:
        raise ValueError('Current chronological SOURCE plan must bind fitting indices')
    if bound:
        fields = fields | {'fit_indices_sha256'}
    for window in windows:
        if (type(window) is not dict or set(window) != fields
                or any(type(window[k]) is not int for k in fields - {'held_indices_sha256', 'fit_indices_sha256'})
                or min(window['fit_rows'], window['held_rows']) < 1
                or window['fit_rows'] + window['held_rows'] > plan['train_rows']
                or window['latest_fit_period'] + plan['embargo'] >= window['held_start']
                or window['held_start'] > window['held_end']
                or window['held_end'] + plan['embargo'] >= plan['search_start']
                or not hash_value(window['held_indices_sha256'])
                or (bound and not hash_value(window['fit_indices_sha256']))):
            raise ValueError('Saved source window violates chronology, embargo or support')
    if (windows[0]['held_end'] >= windows[1]['held_start']
            or sum(window['held_rows'] for window in windows) != plan['scored_train_rows']
            or plan['scored_train_rows'] >= plan['train_rows']):
        raise ValueError('Saved forward OOF coverage is incompatible with its fitting prefix')


def validate_diagnosis_receipts(events, completed):
    """Tie a partial held diagnosis to the two frozen window receipts."""
    plan = None
    acquired = False
    folds = []
    for event in events:
        kind = event['event']
        if kind == 'NATIVE_FIT_STARTED':
            acquired = True
        elif kind == 'FORWARD_OOF_PLAN':
            if plan is not None or acquired:
                raise ValueError('Chronological SOURCE plan must be fixed before acquisition')
            from .scalable import _ENGINE_SHA256
            validate_plan_receipt(event, require_fitting_identity=events[0].get('engine_sha256') == _ENGINE_SHA256)
            plan = event
        elif kind == 'OOF_FOLD' and plan is not None:
            if len(folds) >= len(plan['windows']):
                raise ValueError('Extra OOF fold outside the chronological plan')
            expected = plan['windows'][len(folds)]
            if (event['disjoint'] is not True
                    or any(event[key] != expected[key]
                           for key in ('fit_rows', 'held_rows', 'held_indices_sha256'))
                    or ('fit_indices_sha256' in expected
                        and event['fit_indices_sha256'] != expected['fit_indices_sha256'])):
                raise ValueError('OOF fold does not match the fixed chronological window')
            folds.append(event)
        elif kind == 'DIAGNOSIS':
            forward = event.get('OOF_scope') == SCOPE
            if forward != (plan is not None):
                raise ValueError('Diagnostic scope differs from its SOURCE plan')
            if forward:
                if (len(folds) != len(plan['windows'])
                        or event['TRAIN_only'] is not True or event['fold_encoder_local'] is not True
                        or event.get('whole_adaptive_procedure_OOF') is not False
                        or any(fold['parent_sha256'] != event['parent_sha256'] for fold in folds)
                        or len({fold['program_sha256'] for fold in folds}) != 1
                        or event['fold_rows'] != [fold['held_rows'] for fold in folds]):
                    raise ValueError('Forward diagnosis requires both held folds for its parent')
                folds.clear()
    if completed and folds:
        raise ValueError('Completed forward OOF has no matching diagnostic receipt')
