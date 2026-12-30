"""Explicit private opt-in to TRAIN-only typed synthesis in ordinary fit().

No default is changed. This nomination is a falsifiable unqualified research
policy, not a transferability predictor. SEARCH owns ACCEPT/ROLLBACK unchanged.
"""
from array import array
from dataclasses import asdict
from math import fsum
from time import perf_counter, process_time
import copy

from .growth_program import GrowthProgram, compose_plan, conservation_contract
from .tree import HistogramTree


class ComposedSynthesis:
    no_OOF_reason = "TRAIN_TYPED_PROPOSAL_NO_OOF"
    def __init__(self, *, candidate_observer=None):
        self.records = []
        self._begun = False
        self.observer = candidate_observer

    def fresh_session(self):
        """Keep the explicit policy/observer,never the previous TRAIN data."""
        return type(self)(candidate_observer=self.observer)

    def _publish(self, parent, stage, record):
        if self.observer is None:
            return None
        from .scalable import digest
        identity=digest(parent.packet())
        path=self.observer.root/(identity+"-"+stage+"-"+str(len(self.records))+".json")
        return self.observer._publish(path,dict(schema="PRIVATE_TYPED_SYNTHESIS_EVIDENCE_V1",
            stage=stage,parent_sha256=identity,model=parent.packet(),TRAIN=self.train_identity,
            evidence=record,fixture=bool(getattr(self.observer,"fixture",False))))

    def attempt_limit(self, original, requested):
        return min(requested, 3)

    def begin(self, task, classes, table, y, seed):
        if self._begun:
            raise PermissionError("Fresh synthesis instance required per fit attempt")
        self._begun = True
        self.task, self.table, self.y, self.seed = task, table, list(y), seed
        from .scalable_receipts import data_identity
        self.train_identity = data_identity(table,y if isinstance(y,array) else array("d",y),"TRAIN")

    def requires_OOF(self):
        # These are TRAIN sufficient-statistic proposals, explicitly not OOF
        # predictive evidence. No hidden OOF cost or independent-group claim.
        return False

    def anchor(self, parent):
        from .scalable import digest
        self.records.append(dict(stage="ANCHOR", parent_sha256=digest(parent.packet()),
                                 family=parent.family, task=parent.task))
        self._publish(parent,"INITIAL-PARENT",self.records[-1])

    def pending(self, parent, genes, identity, seen, original):
        from .scalable import digest
        start = perf_counter(), process_time()
        hp = parent.params
        applicable = (self.task == "regression" and parent.family == "boost" and self.table.width == 3
            and all(kind == "numeric" for kind in self.table.kinds) and hp.n_estimators == 1
            and hp.max_depth == 2 and hp.max_leaves in (3, 4) and hp.feature_fraction == 1.
            and hp.row_fraction == 1. and parent.genome.split_program == ("OBJECTIVE_GAIN",))
        if not applicable:
            self.records.append(dict(stage="ABSTAIN", parent=identity, reason="OUTSIDE_P3_P5_QUALIFICATION_PROFILE"))
            return []
        reusable = (getattr(self, "_automatic_assembly_binding", False) is True
                    and self.observer is None and not parent.genome.growth_program)
        binding = getattr(self, "_pending_bank_basis", None)
        if reusable and binding is not None:
            result = self._reproject_rollback_bank(parent, identity, seen, start, binding)
            if result is not None:
                return result
        member = parent.models[0]
        columns = member.backend.bin(member.binner, parent.encoder.transform(self.table))
        if any(getattr(c, "nominal", False) or any(v == 0 for v in c) for c in columns):
            self.records.append(dict(stage="ABSTAIN", parent=identity, reason="MISSING_OR_NOMINAL_PROFILE_UNSUPPORTED"))
            return []
        if hp.max_bins > 255:
            self.records.append(dict(stage="ABSTAIN", parent=identity, reason="UNQUALIFIED_BIN_INVENTORY"))
            return []
        resources = getattr(self, "resources", None)
        if resources is not None:
            resources.reserve(len(self.y)*256 + len(columns)*(hp.max_bins+2)*64,
                              "Typed TRAIN diagnosis, gradients and bounded candidate histograms")
        prediction = list(parent.probabilities(self.table, resources))
        residual = array("d", (yy-p for yy, p in zip(self.y, prediction)))
        gradient = array("d", (-v for v in residual))
        hessian, zero = array("d", [1.] * len(residual)), array("d", [0.] * len(residual))
        sizes, rows = [len(c)+2 for c in member.binner.thresholds], list(range(len(residual)))
        proposals, details = [], []
        shared_root_builds = 0
        if parent.genome.growth_policy == "composed":
            prefix = GrowthProgram.parse(parent.genome.growth_program)
            if prefix.kind != "compose" or hp.max_leaves != 4:
                self.records.append(dict(stage="ABSTAIN", parent=identity, reason="TYPED_EXTENSION_SPACE_EXHAUSTED"))
                return []
            tree = member.trees[0]
            if len(tree.nodes) != 5 or tree.nodes[0].is_leaf:
                self.records.append(dict(stage="ABSTAIN", parent=identity, reason="PREFIX_NOT_EFFECTIVELY_COMPOSED"))
                return []
            root = tree.nodes[0]
            leaf = root.right if prefix.branch == "LEFT" else root.left
            refined = root.left if prefix.branch == "LEFT" else root.right
            if (root.feature != prefix.root or not tree.nodes[leaf].is_leaf or tree.nodes[refined].is_leaf
                    or tree.nodes[refined].feature != prefix.refine):
                raise ValueError("Accepted program does not execute its claimed typed prefix")
            left, right = member.backend.partition(columns[root.feature], rows, root.threshold_bin, root.missing_left)
            local = right if prefix.branch == "LEFT" else left
            for axis in range(3):
                if resources is not None: resources.check()
                if axis == prefix.root:
                    continue
                probe = HistogramTree(parent.genome, hp, member.backend)
                hist = probe._histograms(columns, local, gradient, hessian, residual, zero, (axis,), sizes)
                value = probe._best_split(hist, 1, (axis,))
                program = GrowthProgram("extend", prefix.root, prefix.branch, prefix.refine, axis)
                details.append((program, value[0] if value else None, probe.histogram_builds))
        else:
            # Four typed recipes share each identical root histogram. Reuse
            # within this diagnosis only; no cache crosses a parent or dataset.
            cache_tree=HistogramTree(parent.genome,hp,member.backend)
            root_histograms=cache_tree._histograms(columns,rows,gradient,hessian,residual,zero,range(3),sizes)
            shared_root_builds=cache_tree.histogram_builds
            for root in range(3):
                for branch in ("LEFT", "RIGHT"):
                    for refine in range(3):
                        if root == refine:
                            continue
                        if resources is not None: resources.check()
                        program = GrowthProgram("compose", root, branch, refine)
                        probe = HistogramTree(parent.genome, hp, member.backend)
                        plan, _ = compose_plan(probe, program, columns, rows, gradient, hessian, residual, zero, sizes,
                                               resources.check if resources is not None else lambda: None,
                                               root_histogram=root_histograms[root])
                        details.append((program, plan.gain if plan is not None else None, probe.histogram_builds))
        inventory = []
        for program, gain, work in details:
            updates = dict(growth_policy="composed", growth_program=program.instructions())
            candidate = parent.genome.mutate(**updates)
            candidate_id = digest(candidate.to_dict())
            tested = (identity, candidate_id) in seen
            inventory.append(dict(program=list(program.instructions()), gain=gain, histogram_builds=work, already_attempted=tested,
                conservation=conservation_contract(program,member.trees[0].nodes)))
            if gain is None or tested:
                continue
            proposals.append(dict(gene="growth_program", choice=candidate_id, program=candidate_id, active=True,
                inactive=None, value=program.instructions(), updates=updates, nomination_gain=gain))
        proposals.sort(key=lambda p: (-round(p["nomination_gain"], 12), p["value"]))
        self.records.append(dict(stage="SYNTHESIS", parent=identity, rows=len(rows), role="TRAIN",
            parent_prediction_sha256=digest(prediction), parent_residual_sha256=digest(list(residual)),
            candidates=inventory, proposed=len(proposals), selected=proposals[0]["choice"] if proposals else None,
            shared_root_histogram_builds=shared_root_builds,
            physical_histogram_builds=shared_root_builds+sum(item[2] for item in details),
            wall_s=perf_counter()-start[0], CPU_s=process_time()-start[1],
            uncertainty="No calibrated future-utility estimate. Conditional TRAIN Newton proposal only.",
            independent_groups=None, capacity=asdict(hp)))
        # Durable optional evidence precedes nomination and expensive child
        # training. Empty banks are saved too; no-P1 cannot erase the diagnosis.
        if reusable:
            self._pending_bank_basis = (parent, resources, self.table, self.y, self.records[-1])
        self._publish(parent,"BANK-BEFORE-NOMINATION",self.records[-1])
        return proposals

    def _reproject_rollback_bank(self, parent, identity, seen, start, binding):
        from .scalable import digest
        bound_parent, resources, table, targets, bank = binding
        decision = self.records[-1]
        if (bound_parent is not parent or table is not self.table or targets is not self.y
                or resources is not getattr(self, "resources", None) or bank["parent"] != identity
                or decision["stage"] != "DECISION" or decision["decision"] != "ROLLBACK"
                or decision["parent"] != identity or (identity, bank["selected"]) not in seen
                or (self.records[-2] is not bank
                    and (self.records[-2]["stage"] != "EXECUTION" or self.records[-3] is not bank))):
            return None
        if resources is not None:
            resources.check()
        if digest(parent.packet()) != identity:
            return None
        inventory, proposals = [], []
        for item in bank["candidates"]:
            instructions = tuple(item["program"])
            updates = dict(growth_policy="composed", growth_program=instructions)
            candidate_id = digest(parent.genome.mutate(**updates).to_dict())
            tested = (identity, candidate_id) in seen
            gain = item["gain"]
            inventory.append(dict(item, program=list(instructions), histogram_builds=0,
                                  already_attempted=tested, conservation=dict(item["conservation"])))
            if gain is not None and not tested:
                proposals.append(dict(gene="growth_program", choice=candidate_id, program=candidate_id,
                    active=True, inactive=None, value=instructions, updates=updates, nomination_gain=gain))
        proposals.sort(key=lambda p: (-round(p["nomination_gain"], 12), p["value"]))
        observed = dict(bank, candidates=inventory, proposed=len(proposals),
            selected=proposals[0]["choice"] if proposals else None, shared_root_histogram_builds=0,
            physical_histogram_builds=0, same_parent_ordinary_bank_reused=True,
            wall_s=perf_counter()-start[0], CPU_s=process_time()-start[1])
        self.records.append(observed)
        self._pending_bank_basis = (parent, resources, table, targets, observed)
        return proposals

    def nominate(self, parent, pending, order, generation):
        return tuple(p["choice"] for p in pending)

    def validate_proposal(self, parent, candidate, selected):
        if selected is None or set(selected.get("updates", {})) != {"growth_policy", "growth_program"}:
            return False
        if candidate != parent.genome.mutate(**selected["updates"]):
            return False
        return GrowthProgram.parse(candidate.growth_program).kind in ("compose", "extend")

    def candidate(self, parent, child):
        self._publish(child,"TRAINED-CANDIDATE-BEFORE-SEARCH",dict(parent_program=parent.genome.to_dict()))
        program = GrowthProgram.parse(child.genome.growth_program)
        nodes = child.models[0].trees[0].nodes
        committed = sum(not n.is_leaf for n in nodes)
        if program.kind == "extend":
            if parent.genome.growth_program != program.prefix().instructions():
                raise ValueError("P2 did not originate from its retained P1")
            old = parent.models[0].trees[0].nodes
            if len(nodes) < len(old):
                raise ValueError("P2 failed to rebuild its required accepted prefix")
            leaf = old[0].right if program.branch == "LEFT" else old[0].left
            if any(before != nodes[i] for i, before in enumerate(old) if i != leaf):
                raise ValueError("P5 extension altered an accepted prefix outside its complementary leaf")
        self.records.append(dict(stage="EXECUTION", committed_splits=committed, requested_splits=program.splits,
                                 representation_actually_used=committed == program.splits))
        return committed == program.splits

    def decision(self, parent, child, decision, reason, parent_risk, child_risk):
        from .scalable import digest
        if decision != "ROLLBACK":
            self.__dict__.pop("_pending_bank_basis", None)
        self.records.append(dict(stage="DECISION", parent=digest(parent.packet()), child=digest(child.packet()),
            decision=decision, reason=reason, parent_SEARCH=parent_risk, child_SEARCH=child_risk))

    def freeze(self, parent, reason):
        from .scalable import digest
        self.records.append(dict(stage="FREEZE", parent=digest(parent.packet()), reason=reason))
        self.release_training_state()

    def release_training_state(self):
        # No later nomination follows this freeze. Numerical tuning/export use
        # immutable receipts,not raw TRAIN rows. Also safe on an aborted fit;
        # releasing buffers does not claim that a structural freeze occurred.
        for name in ("table", "y", "resources", "_pending_bank_basis"):
            self.__dict__.pop(name, None)

    def exhaustion_reason(self, original):
        return self.records[-1].get("reason", "NO_UNTRIED_SUPPORTED_TYPED_PROGRAM") if self.records else original

    def receipt(self):
        return dict(format="PRIVATE_TYPED_SYNTHESIS_V1", default=False, predictive_qualification=False,
                    records=copy.deepcopy(self.records), SEARCH_changed=False)

    def report(self):
        result=self.receipt()
        validate_receipt(result)
        return result


def validate_receipt(value):
    """Validate this synthesis format without relabelling it as a qualified policy."""
    import json
    fields={'format','default','predictive_qualification','records','SEARCH_changed'}
    if (type(value)is not dict or set(value)!=fields or value['format']!='PRIVATE_TYPED_SYNTHESIS_V1'
            or value['default']is not False or value['predictive_qualification']is not False or value['SEARCH_changed']is not False
            or type(value['records'])is not list or len(value['records'])>4096
            or any(type(row)is not dict or row.get('stage')not in{'ANCHOR','ABSTAIN','SYNTHESIS','EXECUTION','DECISION','FREEZE'}for row in value['records'])):
        raise ValueError('Scoped unqualified typed-synthesis receipt required')
    try:json.dumps(value,allow_nan=False)
    except (TypeError,ValueError,RecursionError) as exc:raise ValueError('Finite serializable typed-synthesis metadata required')from exc
    return value


def enable_composed_research(estimator, *, candidate_observer=None):
    """Configure a subsequent ordinary .fit(); never start training here."""
    if getattr(estimator, "_research_introspection", None) is not None:
        raise ValueError("Explicitly clear an existing observer before choosing another synthesis policy")
    estimator._research_introspection = ComposedSynthesis(candidate_observer=candidate_observer)
    return estimator
