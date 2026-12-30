"""Finite opt-in temporary parents with an explicit, unpromoted uncertainty contract.

The caller must preregister the meaningful loss difference and a known bound on
paired group loss differences. Independent original groups are an assumption,
not something inferred from rows, folds, seeds or family scores.
"""
from dataclasses import dataclass
from math import fsum, isfinite, log, sqrt


@dataclass(frozen=True)
class TemporaryParentPolicy:
    groups: tuple
    minimum_relevant_difference: float
    confidence: float
    contrast_bound: float
    independence_statement: str
    preregistration_sha256: str
    max_parents: int = 2

    def __post_init__(self):
        if not isinstance(self.groups, tuple) or not self.groups:
            raise ValueError("Aligned original-unit groups required")
        if any(type(g) not in (str, int) or isinstance(g, str) and not g for g in self.groups):
            raise ValueError("Explicit integer or nonempty string original-group identifiers required")
        try:
            set(self.groups)
        except TypeError as exc:
            raise ValueError("Hashable original group identities required") from exc
        for name in ("minimum_relevant_difference", "confidence", "contrast_bound"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not isfinite(value) or value <= 0:
                raise ValueError("Explicit finite positive uncertainty parameters required")
        if self.confidence >= 1 or type(self.max_parents) is not int or not 1 <= self.max_parents <= 2:
            raise ValueError("Finite supported family budget and confidence in (0,1) required")
        if not isinstance(self.independence_statement, str) or not self.independence_statement.strip():
            raise ValueError("No independence guarantee may be invented by the runtime")
        if (type(self.preregistration_sha256) is not str or len(self.preregistration_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.preregistration_sha256)):
            raise ValueError("Preregistered policy identity required")

    def select(self, losses, predictions, labels, task, indices):
        from .scalable import point_loss
        indices = list(indices)
        if (len(indices) != len(labels) or not indices
                or any(type(i) is not int or not 0 <= i < len(self.groups) for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("Screening units must map uniquely to the original input")
        names = sorted(losses, key=lambda f: (losses[f], f))
        best = names[0]
        receipt = dict(format="TEMPORARY_PARENTS_V1", default=False, predictive_qualification=False,
            preregistration_sha256=self.preregistration_sha256, minimum_relevant_difference=self.minimum_relevant_difference,
            confidence=self.confidence, contrast_bound=self.contrast_bound,
            independence_assumption=self.independence_statement,
            uncertainty_scope="Conditional screened programs; not OOF of the entire adaptive procedure or a future-distribution guarantee.",
            comparisons=[], selected=[best])
        selected = [best]
        for name in names[1:]:
            if predictions[name] == predictions[best]:
                receipt["comparisons"].append(dict(family=name, status="FUNCTIONALLY_REDUNDANT_ON_SEARCH", retained=False))
                continue
            first = point_loss(task, labels, predictions[best])
            second = point_loss(task, labels, predictions[name])
            cells = {}
            for i, a, b in zip(indices, first, second):
                cells.setdefault(self.groups[i], []).append(b-a)
            values = [fsum(v)/len(v) for v in cells.values()]
            if any(abs(v) > self.contrast_bound for v in values):
                raise ValueError("Observed group contrast violates the preregistered mathematical bound")
            n = len(values)
            # Uniform bound for the finite screened-family comparisons. Group
            # means are equally weighted; final single-program SEARCH is unchanged.
            alpha = (1-self.confidence)/max(1, len(names)*(len(names)-1)//2)
            radius = self.contrast_bound*sqrt(2*log(2/alpha)/n)
            mean = fsum(values)/n
            low, high = mean-radius, mean+radius
            equivalent = n >= 2 and low > -self.minimum_relevant_difference and high < self.minimum_relevant_difference
            clear = low > self.minimum_relevant_difference
            keep = equivalent and len(selected) < self.max_parents
            if keep:
                selected.append(name)
            receipt["comparisons"].append(dict(family=name, original_groups=n, mean=mean, interval=[low,high],
                status="SUPPORTED_NEAR_EQUIVALENCE" if equivalent else "CLEARLY_INFERIOR" if clear else "UNCERTAINTY_INSUFFICIENT_TO_JUSTIFY_EQUIVALENCE",
                retained=keep))
        receipt["selected"] = selected
        return selected, receipt


def enable_temporary_parents(estimator, policy):
    if not isinstance(policy, TemporaryParentPolicy):
        raise ValueError("Typed preregistered temporary-parent policy required")
    estimator._research_parent_policy = policy
    return estimator
