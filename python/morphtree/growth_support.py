"""Exact support equivalence for a single ordinary SCREEN anchor."""

from math import isfinite

from dataclasses import asdict
from .config import AlgorithmGenome, HyperParams
from .scalable_backend import ScalableBackend
from . import scalable_receipts as receipts
from .operation_limits import OperationReservationExceeded

ORDINARY = {"leafwise", "depthwise"}

def support_proof(parent, child, params, *, family, fitted_rows, backend):
    """Use occurrences per scalar tree, after the common family sampling contract."""
    if (type(parent) is not AlgorithmGenome or type(child) is not AlgorithmGenome
            or type(params) is not HyperParams or type(backend) is not ScalableBackend
            or family != "boost" or params.n_estimators != 1 or type(fitted_rows) is not int or fitted_rows < 1):
        return None
    if ({parent.growth_policy, child.growth_policy} != ORDINARY or parent.growth_program
            or parent != AlgorithmGenome(growth_policy=parent.growth_policy)
            or parent.mutate(growth_policy=child.growth_policy) != child):
        return None
    occurrences = params.row_sample_count(fitted_rows)
    limit = 4 * params.min_samples_leaf
    if occurrences >= limit:
        return None
    return {"tree_occurrences": occurrences, "strict_limit": limit,
            "backend": type(backend).__name__, "family": family,
            "rule": "ROW_SUPPORT_PREVENTS_COMPETING_ORDINARY_SPLITS"}





KIND = "MUTATION_EQUIVALENCE"
SCHEMA = "ORDINARY_GROWTH_SUPPORT_EQUIVALENCE_1"
FIELDS = frozenset(("proof_schema", "generation", "operator", "decision", "parent_model_sha256",
                    "proposed_program", "parent_program", "parameters", "SEARCH_risk",
                    "parent_prediction_sha256", "diagnosis_sha256", "TRAIN_rows", "tree_occurrences",
                    "reason", "backend", "logical_attempts", "native_components", "scalar_trees"))


def sha256(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def feasible_proof(parent, child, params, *, family, train_rows, backend, automatic_time,
                   automatic_receipt_domain, external_observer, reuse, experimental, one_lineage,
                   near_physical_limit, generation):
    """Return a theorem witness only after an eligible normal nomination."""
    configuration = (automatic_time, automatic_receipt_domain, external_observer, reuse,
                     experimental, one_lineage, near_physical_limit)
    if (any(type(v) is not bool for v in configuration)
            or configuration != (False, False, False, False, False, True, False)
            or type(generation) is not int or generation != 0 or family != "boost"
            or type(params) is not HyperParams or params.n_estimators != 1
            or type(backend) is not ScalableBackend):
        return None
    return support_proof(parent, child, params, family=family, fitted_rows=train_rows, backend=backend)


def values(event, fields):
    assert event == KIND
    if (fields["proof_schema"] != SCHEMA or fields["operator"] != "growth_policy"
            or fields["decision"] != "ROLLBACK" or fields["backend"] != "ScalableBackend"
            or fields["reason"] != "ROW_SUPPORT_PREVENTS_COMPETING_ORDINARY_SPLITS"
            or type(fields["SEARCH_risk"]) not in (int, float) or not isfinite(fields["SEARCH_risk"])
            or fields["SEARCH_risk"] < 0
            or any(not sha256(fields[k]) for k in ("parent_model_sha256", "parent_prediction_sha256", "diagnosis_sha256"))
            or any(type(fields[k]) is not int or fields[k] != expected for k, expected in
                   (("generation", 0), ("logical_attempts", 1), ("native_components", 0), ("scalar_trees", 0)))
            or type(fields["tree_occurrences"]) is not int or type(fields["TRAIN_rows"]) is not int):
        raise ValueError("Invalid, nonphysical ordinary growth proof")
    parent = AlgorithmGenome(**fields["parent_program"])
    proposed = AlgorithmGenome(**fields["proposed_program"])
    params = HyperParams(**fields["parameters"])
    proof = support_proof(parent, proposed, params, family="boost", fitted_rows=fields["TRAIN_rows"],
                          backend=ScalableBackend())
    if (proof is None or params.n_estimators != 1 or proof["tree_occurrences"] != fields["tree_occurrences"]
            or parent.to_dict() != fields["parent_program"] or proposed.to_dict() != fields["proposed_program"]):
        raise ValueError("Invalid or inapplicable structural proof witness")


def validate_lineage(report):
    """Keep old selection checking; add semantic and physical constraints for the proof."""
    events = report["events"]
    proofs = [e for e in events if e["event"] == KIND]
    if not proofs:
        return dict(proved_rollbacks=0)
    if len(proofs) != 1:
        raise ValueError("Only one generation-zero proof is admitted in an ordinary lineage")
    proof, = proofs
    prior = events[:proof["sequence"]]
    later = events[proof["sequence"]+1:]
    forbidden = {"TEMPORARY_PARENT_BRANCH_STARTED", "PIPELINE_PREVIEW", "AUTOMATIC_FINALIZATION_TIME",
                 "DIAGNOSIS_NOT_REQUESTED", "DIAGNOSIS_SKIPPED"}
    if any(e["event"] in forbidden for e in events):
        raise ValueError("A specialized policy cannot claim this ordinary proof")
    initial, = [e for e in prior if e["event"] == "INITIAL_PROGRAM"]
    if (initial["family"] != "boost" or initial["program"] != proof["parent_program"]
            or initial["parameters"] != proof["parameters"]
            or any(e["event"] in ("PROGRAM_FROZEN", "MUTATION", "MUTATION_AUDIT") for e in prior)):
        raise ValueError("The equivalence is not the first structural decision on the initial parent")
    completed_screen, = [e for e in prior if e["event"] == "SCREEN_COMPLETED"]
    losses = completed_screen["losses"]
    if (type(losses) is not dict or set(losses) != {"boost", "bag"}
            or any(type(loss) not in (int, float) or not isfinite(loss) or loss < 0 for loss in losses.values())
            or completed_screen["parent"] != "boost"
            or min(losses, key=lambda family: (losses[family], family)) != "boost"
            or losses["boost"] != proof["SEARCH_risk"]
            or report.get("screening_evaluated_losses") != losses
            or completed_screen["sequence"] >= initial["sequence"]):
        raise ValueError("Proof must retain the exact recorded screening winner and SEARCH loss")
    diagnosis, = [e for e in prior if e["event"] == "DIAGNOSIS" and e["sha256"] == proof["diagnosis_sha256"]]
    if (diagnosis["task"] != "binary" or diagnosis["parent_sha256"] != proof["parent_model_sha256"]
            or sum(diagnosis["fold_rows"]) != proof["TRAIN_rows"]):
        raise ValueError("A proof must use the recorded ordinary OOF parent and complete TRAIN size")
    screen, = [e for e in prior if e["event"] == "NATIVE_FIT_STARTED" and e["phase"] == "SCREEN" and e["family"] == "boost"]
    if (screen["role"] != "TRAIN" or screen["rows"] != proof["TRAIN_rows"]
            or screen["source_rows"] != proof["TRAIN_rows"]
            or screen["reserved_scalar_trees"] != 1 or screen["params_sha256"] != receipts.sha(proof["parameters"])
            or screen["program_sha256"] != receipts.sha(proof["parent_program"])
            or screen["sequence"] >= completed_screen["sequence"]):
        raise ValueError("TRAIN identity differs from the native SCREEN receipt")
    if (any(e["event"] == "NATIVE_FIT_STARTED" and e["phase"] == "DESCENDANT" for e in prior)
            or len(events) + 3 > receipts.MAX_OPERATION_EVENTS):
        raise ValueError("A generation-zero proof cannot erase earlier descendant work or logical receipt debt")
    for event in later:
        kind = event["event"]
        if kind == "MUTATION_AUDIT":
            comparison = event["comparison"]
            if (event["generation"] <= 0 or event["parent_model_sha256"] != proof["parent_model_sha256"]
                    or event["child_program"] == proof["proposed_program"]
                    or (type(comparison) is dict and
                        (comparison["parent_loss"], comparison["parent_prediction_sha256"]) !=
                        (proof["SEARCH_risk"], proof["parent_prediction_sha256"]))):
                raise ValueError("The next measured attempt does not inherit the proof's unchanged parent")
            break
        if kind == "NUMERIC_BASELINE":
            if (event["SEARCH"], event["program"]) != (proof["SEARCH_risk"], proof["parent_program"]):
                raise ValueError("The frozen numerical baseline does not inherit the unchanged parent")
            break
    starts = [e for e in events if e["event"] == "NATIVE_FIT_STARTED"]
    if (report["native_fits"] != len(starts) or report["OOF_fits"] != sum(e["phase"] == "OOF" for e in starts)
            or report["scalar_trees"] != sum(e["reserved_scalar_trees"] for e in starts)):
        raise ValueError("Nonphysical proofs cannot claim work or erase its counters")
    if report.get('status')=='COMPLETED' and (events[-1]['event']!='FINAL_MODEL'
            or not sha256(events[-1].get('fitted_model_sha256'))):
        raise ValueError('A completed proved mutation requires its final weight binding')
    return dict(proved_rollbacks=1)



def attempt(estimator, audit, current, proposal, *, family, train_rows, backend_factory, resources,
            current_risk, current_prediction, generation, branches, introspection):
    """Retain the nominated ordinary parent and charge all original logical receipt slots."""
    if (backend_factory is not ScalableBackend or estimator.operators is not None
            or estimator.mode != 'adaptive' or getattr(estimator, '_research_refit_guard', False)
            or getattr(estimator, '_research_use_diagnosis', True) is not True
            or current.task != 'binary' or estimator.checkpoint_dir is not None
            or getattr(estimator, '_discovering', False)
            or estimator.selection_metric != 'auto' or current.genome != AlgorithmGenome(growth_policy=current.genome.growth_policy)
            or estimator.time_budget == 'auto' or estimator.n_trials == 'auto'
            or resources.external is not None or estimator._ledger.logical_extra
            or len(branches) != 1 or introspection is not None or generation != 0
            or any(getattr(estimator, name, None) is not None for name in (
                '_research_completed_acquisitions', '_research_parent_policy', '_research_admission_shadow',
                '_research_forward_oof'))):
        return False
    proof = feasible_proof(current.genome, proposal, current.params, family=family, train_rows=train_rows,
                           backend=current.models[0].backend, automatic_time=False,
                           automatic_receipt_domain=False, external_observer=False, reuse=False,
                           experimental=False, one_lineage=True, near_physical_limit=False, generation=generation)
    if proof is None or not sha256(current_prediction):
        return False
    diagnosis = [e for e in estimator.last_attempt_['events'] if e['event'] == 'DIAGNOSIS'
                 and e['parent_sha256'] == audit['parent_model_sha256']]
    if len(diagnosis) != 1:
        return False
    try:
        estimator._ledger.ensure_capacity(4, owner=resources)
    except OperationReservationExceeded:
        # Enter the original acquire path, preserving its actual stopping point.
        return False
    resources.check()
    estimator._event(KIND, proof_schema=SCHEMA, generation=generation, operator='growth_policy',
                     decision='ROLLBACK', parent_model_sha256=audit['parent_model_sha256'],
                     proposed_program=audit['child_program'], parent_program=audit['parent_program'],
                     parameters=asdict(current.params),
                     SEARCH_risk=current_risk, parent_prediction_sha256=current_prediction,
                     diagnosis_sha256=diagnosis[0]['sha256'], TRAIN_rows=train_rows,
                     tree_occurrences=proof['tree_occurrences'], reason=proof['rule'],
                     backend='ScalableBackend', logical_attempts=1,
                     native_components=0, scalar_trees=0)
    estimator._ledger.logical_extra += 3
    return True
