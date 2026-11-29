"""Typed, bounded atomic growth. Ordinary lookahead retains its old meaning.

This is an execution adapter, not a promoted nomination policy. The six/eight
instruction profiles preserve the P3/P5 numeric, three-feature research scope.
All committed graphs use the existing TreeNode and backend traversal ABI.
"""
from dataclasses import dataclass, replace
from math import fsum, isfinite
from contextlib import contextmanager
from contextvars import ContextVar

_OPERATION_CHECK=ContextVar('morphtree_atomic_operation_check',default=None)

@contextmanager
def operation_scope(check):
    """Propagate the owning fit deadline into atomic node/root enumeration."""
    if not callable(check):raise ValueError('Owning operation callback required')
    token=_OPERATION_CHECK.set(check)
    try:yield
    finally:_OPERATION_CHECK.reset(token)

def _tree_check(tree):
    local=getattr(tree,'_private_tree_check',None);owner=_OPERATION_CHECK.get()
    if local is None:return owner or(lambda:None)
    if owner is None or owner is local:return local
    def both():owner();local()
    return both


@dataclass(frozen=True)
class GrowthProgram:
    kind: str
    root: int = -1
    branch: str = ""
    refine: int = -1
    extension: int = -1
    root_selection: str = "gain32"

    def __post_init__(self):
        if self.kind not in ("atomic2", "atomic3", "compose", "extend", "frontier2", "frontier3"):
            raise ValueError("Unknown atomic growth program")
        if self.root_selection not in ("gain32", "partitions32") or (not self.kind.startswith("frontier") and self.root_selection!="gain32"):
            raise ValueError("Partition root allocation requires its explicit frontier program")
        if self.kind.startswith(("atomic", "frontier")):
            if (self.root, self.branch, self.refine, self.extension) != (-1, "", -1, -1):
                raise ValueError("Atomic planner does not accept hidden operands")
            return
        axes = (self.root, self.refine) + ((self.extension,) if self.kind == "extend" else ())
        if any(type(axis) is not int or not 0 <= axis < 3 for axis in axes):
            raise ValueError("P3/P5 profile requires typed feature indices 0..2")
        if self.branch not in ("LEFT", "RIGHT") or self.root == self.refine:
            raise ValueError("Distinct root/refinement and typed branch required")
        if self.kind == "compose" and self.extension != -1:
            raise ValueError("Unexpected extension operand")
        if self.kind == "extend" and self.extension == self.root:
            raise ValueError("Extension must refine a different feature")

    @property
    def splits(self):
        return 3 if self.kind in ("atomic3", "extend", "frontier3") else 2

    def instructions(self):
        if self.kind.startswith("frontier"):
            if self.root_selection=="partitions32":
                return ("FRONTIER_PARTITIONS_V1", f"SPLITS:{self.splits}", "PARTITIONS:32", "PROBES:64", "OBJECTIVE:SUM", "COMMIT:ATOMIC")
            return ("FRONTIER_V1", f"SPLITS:{self.splits}", "ROOTS:32", "OBJECTIVE:SUM", "COMMIT:ATOMIC")
        if self.kind.startswith("atomic"):
            return ("ATOMIC_V1", f"SPLITS:{self.splits}", "ROOTS:32", "OBJECTIVE:SUM", "COMMIT:ATOMIC")
        out = (f"RESERVE:{self.splits}", f"ROOT:{self.root}", f"ON:{self.branch}", f"REFINE:{self.refine}")
        if self.kind == "extend":
            other = "RIGHT" if self.branch == "LEFT" else "LEFT"
            out += (f"ON:{other}", f"REFINE:{self.extension}")
        return out + ("OBJECTIVE:SUM", "COMMIT:ATOMIC")

    def prefix(self):
        if self.kind != "extend":
            raise ValueError("Only a P5 extension names a P3 prefix")
        return GrowthProgram("compose", self.root, self.branch, self.refine)

    @classmethod
    def parse(cls, instructions):
        if not isinstance(instructions, (tuple, list)) or any(type(v) is not str for v in instructions):
            raise ValueError("Finite typed growth instructions required")
        tokens = tuple(instructions)
        if len(tokens)==6 and tokens[0]=="FRONTIER_PARTITIONS_V1":
            for kind in ("frontier2", "frontier3"):
                program=cls(kind,root_selection="partitions32")
                if tokens==program.instructions():return program
            raise ValueError("Noncanonical partition frontier instructions")
        if len(tokens) == 5:
            for kind in ("atomic2", "atomic3", "frontier2", "frontier3"):
                program = cls(kind)
                if tokens == program.instructions():
                    return program
        elif len(tokens) in (6, 8):
            try:
                # Parsing is followed by exact re-encoding: no signs, whitespace,
                # extra operands, noncanonical integers or unknown instructions.
                program = cls("compose" if len(tokens) == 6 else "extend",
                              int(tokens[1].removeprefix("ROOT:")), tokens[2].removeprefix("ON:"),
                              int(tokens[3].removeprefix("REFINE:")),
                              int(tokens[5].removeprefix("REFINE:")) if len(tokens) == 8 else -1)
                if tokens == program.instructions():
                    return program
            except (TypeError, ValueError):
                pass
        raise ValueError("Unknown or noncanonical growth instruction sequence")


def validate(policy, instructions):
    if policy == "composed":
        return GrowthProgram.parse(instructions).instructions()
    if instructions not in ((), []):
        raise ValueError("Only composed growth accepts a growth_program")
    return ()


def validate_execution(program, genome, params, columns, rows):
    """Reject unsupported profiles, rather than silently execute another learner."""
    permitted_leaves = (3, 4) if program.kind == "compose" else (program.splits + 1,)
    if (genome.split_program != ("OBJECTIVE_GAIN",) or params.max_depth != 2
            or params.max_leaves not in permitted_leaves or params.feature_fraction != 1.):
        raise ValueError("Atomic profile requires exact leaf/depth budget, all features and objective gain")
    if program.kind in ("compose", "extend"):
        if (len(columns) != 3 or params.n_estimators != 1
                or any(getattr(column, "nominal", False) for column in columns)
                or any(0 in column for column in columns)):
            raise ValueError("P3/P5 execution scope: one tree, three observed numeric features")
    if len(columns) > 64:
        raise ValueError("Bounded atomic planner feature inventory exceeded")
    if any(getattr(column, "nominal", False) for column in columns):
        raise ValueError("Atomic root enumeration supports numeric thresholds, not nominal equality")


def validate_loaded(genome, params, n_features, nominal, nodes):
    """Authenticate the declared instruction shape as well as the generic graph."""
    program = GrowthProgram.parse(genome.growth_program)
    if program.kind.startswith("frontier"):
        validate_frontier(genome, params, n_features)
        if len(nodes)>2*params.max_leaves-1 or any(node.depth>params.max_depth for node in nodes):
            raise ValueError("Persisted frontier exceeds its declared structural capacity")
        return
    if (nominal or params.max_depth != 2 or params.feature_fraction != 1.
            or genome.split_program != ("OBJECTIVE_GAIN",)):
        raise ValueError("Persisted atomic profile is incompatible with its execution contract")
    leaves = (3, 4) if program.kind == "compose" else (program.splits+1,)
    if params.max_leaves not in leaves or n_features > 64:
        raise ValueError("Persisted atomic budget is incompatible")
    if program.kind in ("compose", "extend"):
        if n_features != 3 or params.n_estimators != 1:
            raise ValueError("Persisted P3/P5 requires its three-feature one-tree profile")
        if len(nodes) == 1:
            return
        root = nodes[0]
        branch = nodes[root.left if program.branch == "LEFT" else root.right]
        complement = nodes[root.right if program.branch == "LEFT" else root.left]
        if root.feature != program.root or branch.is_leaf or branch.feature != program.refine:
            raise ValueError("Persisted graph does not execute its typed prefix")
        if not nodes[branch.left].is_leaf or not nodes[branch.right].is_leaf:
            raise ValueError("Typed prefix cannot contain hidden refinements")
        if program.kind == "compose" and not complement.is_leaf:
            raise ValueError("P3 program contains an undeclared complementary split")
        if program.kind == "extend" and not complement.is_leaf and complement.feature != program.extension:
            raise ValueError("P5 graph does not execute its declared extension")


def conservation_contract(program, nodes):
    """Sufficient global representation proof, distinct from a fitted-child claim.

    The program may choose the parent's cuts and equal child responses. This
    does not assert that its optimizer will choose them or that it improves.
    A failed sufficient proof must not be presented as impossibility.
    """
    import struct
    def form(index):
        node=nodes[index]
        if node.is_leaf:
            return ("leaf",struct.pack("!d",node.value))
        left,right=form(node.left),form(node.right)
        return left if left==right else ("cut",node.feature,node.threshold_bin,node.missing_left,left,right)
    function=form(0)
    def leaf(value):return value[0]=="leaf"
    def count(value):return 0 if leaf(value) else 1+count(value[4])+count(value[5])
    def one_axis(value,axis):return leaf(value) or (value[1]==axis and leaf(value[4]) and leaf(value[5]))
    if leaf(function):
        proven=True;reason="CONSTANT_PARENT_BY_IDENTICAL_RESPONSES"
    elif program.kind.startswith("atomic"):
        proven=count(function)<=program.splits and all(node.depth<=2 for node in nodes)
        reason="UNRESTRICTED_NUMERIC_AXES_WITHIN_RESERVED_TOPOLOGY" if proven else "SUFFICIENT_BUDGET_PROOF_NOT_AVAILABLE"
    else:
        left,right=function[4:6]
        chosen,other=(left,right) if program.branch=="LEFT" else (right,left)
        proven=(function[1]==program.root and one_axis(chosen,program.refine)
                and (leaf(other) if program.kind=="compose" else one_axis(other,program.extension)))
        reason="PARENT_CUTS_AND_RESPONSES_REPRESENTABLE_IN_TYPED_TEMPLATE" if proven else "PARENT_CONTAINMENT_NOT_PROVED_FOR_THIS_TYPED_TEMPLATE"
    return dict(parent_representable_proved=proven,reason=reason,reduced_parent_splits=count(function),
        candidate_reserved_splits=program.splits,scope="Global routing-template and exact response representation, conditional on legal parent cut support; not optimizer reachability or future utility.",
        training_must_demonstrate_benefit=True,rollback_preserves_original_parent=True)


@dataclass(frozen=True)
class Cut:
    feature: int
    threshold: int
    missing_left: bool
    gain: float

    def key(self):
        return self.feature, self.threshold, not self.missing_left


@dataclass(frozen=True)
class Plan:
    root: Cut
    left: Cut | None
    right: Cut | None

    @property
    def gain(self):
        return fsum(c.gain for c in (self.root, self.left, self.right) if c is not None)

    @property
    def splits(self):
        return 1 + (self.left is not None) + (self.right is not None)

    def key(self):
        return (-round(self.gain, 12), self.splits, self.root.key(),
                self.left.key() if self.left else (), self.right.key() if self.right else ())

    def partition(self, backend, columns, rows, *, split_slots):
        if self.splits > split_slots:
            raise ValueError("Cannot partially commit an atomic plan")
        def divide(cut, ids):
            return backend.partition(columns[cut.feature], ids, cut.threshold, cut.missing_left)
        left, right = divide(self.root, rows)
        leaves = tuple(part for cut, branch in ((self.left, left), (self.right, right))
                       for part in (divide(cut, branch) if cut else (branch,)))
        if any(not len(part) for part in leaves) or sorted(i for part in leaves for i in part) != sorted(rows):
            raise ValueError("Incomplete or overlapping atomic partition")
        return leaves


def root_cuts(tree, histograms, features, depth, *, allow_nominal=False):
    """Historical objective arithmetic, including roots with negative local gain."""
    for feature in features:
        count, gradient, hessian = histograms[feature][:3]
        n, g, h = (fsum(v) for v in (count, gradient, hessian))
        if n < 2 * tree.params.min_samples_leaf:
            continue
        score = tree.score(g, h, depth)
        if getattr(histograms[feature], "nominal", False):
            if not allow_nominal:raise ValueError("Nominal atomic roots require the explicit frontier profile")
            for code in range(1, len(count)):
                nl,gl,hl=count[code],gradient[code],hessian[code]
                if min(nl,n-nl)<tree.params.min_samples_leaf or min(hl,h-hl)<tree.params.min_hessian:continue
                gain=.5*(tree.score(gl,hl,depth+1)+tree.score(g-gl,h-hl,depth+1)-score)
                if isfinite(gain):yield Cut(feature,code,True,gain)
            continue
        policy = tree.genome.missing_policy
        directions = (True, False) if policy == "learned" and count[0] else (policy != "right",)
        cn = cg = ch = 0.
        for threshold in range(len(count)):
            if threshold:
                cn, cg, ch = cn + count[threshold], cg + gradient[threshold], ch + hessian[threshold]
            for missing_left in directions:
                nl, gl, hl = (cn + count[0], cg + gradient[0], ch + hessian[0]) if missing_left else (cn, cg, ch)
                if min(nl, n - nl) < tree.params.min_samples_leaf or min(hl, h - hl) < tree.params.min_hessian:
                    continue
                gain = .5 * (tree.score(gl, hl, depth + 1) + tree.score(g-gl, h-hl, depth+1) - score)
                if isfinite(gain):
                    yield Cut(feature, threshold, missing_left, gain)


def choose(tree, columns, rows, gradients, hessians, residual, uncertainty, features, sizes,
           *, depth, split_slots, max_roots=32, allow_nominal=False, check=lambda:None, plans_by_slots=None,
           root_selection="gain32", reserve=None):
    """Bounded P1/P5 global atomic planner; distinct from greedy-stall lookahead."""
    if (tree.genome.split_program != ("OBJECTIVE_GAIN",) or type(split_slots) is not int or split_slots < 1
            or type(max_roots) is not int or not 1 <= max_roots <= 64):
        raise ValueError("Objective-only bounded planner required")
    if root_selection not in("gain32","partitions32")or(root_selection=="partitions32"and max_roots!=32):
        raise ValueError("Explicit fixed32partition/64probe profile required")
    if plans_by_slots is not None:
        if type(plans_by_slots)is not dict or plans_by_slots or split_slots>3:raise ValueError('Empty bounded projection result required')
        plans_by_slots.update((slots,None)for slots in range(1,split_slots+1))
    if depth >= tree.params.max_depth:
        return None, dict(roots=0, expanded=0, child_histograms=0)
    features = tuple(sorted(set(features)))
    if sum(sizes[f] for f in features) > 8192:
        raise ValueError("Root bin inventory exceeds the planner scope")
    check()
    hist = tree._histograms(columns, rows, gradients, hessians, residual, uncertainty, features, sizes)
    roots = sorted(root_cuts(tree, hist, features, depth, allow_nominal=allow_nominal), key=lambda c: (-round(c.gain, 12), c.key()))
    best = min((Plan(c, None, None) for c in roots if c.gain > tree.params.min_gain), key=Plan.key, default=None)
    single=best
    if plans_by_slots is not None:plans_by_slots.update((slots,single)for slots in plans_by_slots)
    baseline, expanded = tree.histogram_builds, 0
    partitions=None;probes=hits=cache_bytes=0
    if split_slots >= 2 and depth + 1 < tree.params.max_depth:
        if root_selection=="partitions32"and roots:
            # This cache is local to exactly one node/depth/gradient call. Keys
            # contain BOTH ordered child rosters,not hashes or root metadata.
            # Programs remain distinct;only identical child computations reuse
            # an optimum. No equivalence on unseen feature values is assumed.
            if reserve is None:reserve=getattr(getattr(_OPERATION_CHECK.get(),'__self__',None),'reserve',None)
            if not callable(reserve):raise ValueError("Partition frontier requires its owning workspace reservation")
            reserve((max_roots+2)*(4*len(rows)+512)+80*len(rows)+65536,'Bounded exact frontier partition cache')
            partitions={}
        limit=64 if partitions is not None else max_roots
        for root in roots[:limit]:
            if partitions is not None and expanded==max_roots:break
            check()
            left_rows, right_rows = tree.backend.partition(columns[root.feature], rows, root.threshold, root.missing_left)
            probes+=1
            key=None
            if partitions is not None:
                from array import array
                key=(array('I',left_rows).tobytes(),array('I',right_rows).tobytes())
            if partitions is not None and key in partitions:
                branches=partitions[key];hits+=1
            else:
                expanded += 1
                branches = []
                for child_rows in (left_rows, right_rows):
                    if len(child_rows) < 2 * tree.params.min_samples_leaf:
                        branches.append(None)
                        continue
                    child_hist = tree._histograms(columns, child_rows, gradients, hessians, residual, uncertainty, features, sizes)
                    value = tree._best_split(child_hist, depth + 1, features)
                    branches.append(Cut(value[1], value[2], value[3], value[0]) if value is not None else None)
                if partitions is not None:
                    partitions[key]=tuple(branches);cache_bytes+=sum(map(len,key))
            left, right = branches
            candidates = [Plan(root, left, None), Plan(root, None, right)]
            if split_slots >= 3:
                candidates.append(Plan(root, left, right))
            for plan in candidates:
                if plans_by_slots is not None and plan.splits>1 and plan.gain>tree.params.min_gain:
                    for slots,previous in plans_by_slots.items():
                        if plan.splits<=slots and(previous is None or plan.key()<previous.key()):plans_by_slots[slots]=plan
                if plan.splits > 1 and plan.gain > tree.params.min_gain and (best is None or plan.key() < best.key()):
                    best = plan
    work=dict(roots=len(roots), expanded=expanded, child_histograms=tree.histogram_builds-baseline)
    if root_selection=="partitions32":
        work.update(root_selection=root_selection,root_probes=probes,partition_cache_hits=hits,partition_key_bytes=cache_bytes,
                    maximum_expansions=32,maximum_root_probes=64,
                    stop='EXPANSION_BUDGET'if expanded==32 else'PROBE_BUDGET'if probes==64 and len(roots)>64 else'BANK_EXHAUSTED'if split_slots>=2 and depth+1<tree.params.max_depth else'NO_REFINEMENT_CAPACITY')
    if allow_nominal:
        work['best_single_gain']=None if single is None else single.gain
        work['best_single_cut']=None if single is None else dict(feature=single.root.feature,threshold=single.root.threshold,missing_left=single.root.missing_left)
    return best, work


def compose_plan(tree, program, columns, rows, g, h, r, u, sizes, check=lambda: None, *, root_histogram=None):
    # Optional cache is call-local, for identical parent/rows/gradients only.
    # The compiler's standalone default still computes its own histogram.
    hist = tree._histograms(columns, rows, g, h, r, u, (program.root,), sizes) if root_histogram is None else {program.root:root_histogram}
    best, cuts, builds = None, 0, 0
    for root in root_cuts(tree, hist, (program.root,), 0):
        check(); cuts += 1
        left, right = tree.backend.partition(columns[root.feature], rows, root.threshold, root.missing_left)
        branch = left if program.branch == "LEFT" else right
        if len(branch) < 2 * tree.params.min_samples_leaf:
            continue
        child_hist = tree._histograms(columns, branch, g, h, r, u, (program.refine,), sizes)
        builds += 1
        value = tree._best_split(child_hist, 1, (program.refine,))
        if value is None:
            continue
        child = Cut(value[1], value[2], value[3], value[0])
        plan = Plan(root, child if program.branch == "LEFT" else None, child if program.branch == "RIGHT" else None)
        if plan.gain > tree.params.min_gain and (best is None or plan.key() < best.key()):
            best = plan
    return best, dict(root_cuts=cuts, child_histograms=builds)


def install(nodes, node_id, plan, backend, columns, rows, slots, make_node):
    """Build off graph; publish only after every promised branch is validated."""
    from .tree import TreeNode
    leaves = iter(plan.partition(backend, columns, rows, split_slots=slots))
    result = list(nodes)
    def attach(index, cut, children):
        first, depth = len(result), result[index].depth + 1
        result.extend((TreeNode(depth=depth), TreeNode(depth=depth)))
        result[index] = replace(result[index], is_leaf=False, feature=cut.feature,
                                threshold_bin=cut.threshold, missing_left=cut.missing_left, left=first, right=first+1)
        for child_id, child_cut in zip((first, first+1), children):
            if child_cut is None:
                result[child_id] = make_node(next(leaves), depth)
            else:
                attach(child_id, child_cut, (None, None))
    attach(node_id, plan.root, (plan.left, plan.right))
    nodes[:] = result


def compile_growth(tree, columns, g, h, r, u, rng, *, indices=None, sizes=None):
    """Actual training entry; zero-fit tests exercise its planners separately."""
    from .tree import TreeNode
    program = GrowthProgram.parse(tree.genome.growth_program)
    if program.kind.startswith("frontier"):
        return compile_frontier(tree, program, columns, g, h, r, u, rng, indices=indices, sizes=sizes)
    rows = list(range(len(g))) if indices is None else list(indices)
    validate_execution(program, tree.genome, tree.params, columns, rows)
    tree.root_count = len(rows)
    sizes = sizes or [max(column, default=0)+1 for column in columns]
    # Preserve the historical RNG consumption even at feature_fraction=1.
    rng.sample(range(len(columns)), len(columns))
    check = _tree_check(tree)
    def make_node(ids, depth):
        features = tuple(range(len(columns))) if program.kind.startswith("atomic") else (program.root, program.refine)
        G, H, uncertainty, missing = tree.backend.node_statistics(columns, ids, g, h, u, features,
            tree.genome.local_policy == "missing_heavy", tree.genome.leaf_policy == "uncertainty")
        return TreeNode(value=tree.leaf_value(G, H, len(ids), depth, uncertainty, missing), depth=depth)
    nodes = [make_node(rows, 0)]
    check()
    if program.kind.startswith("atomic"):
        plan, work = choose(tree, columns, rows, g, h, r, u, range(len(columns)), sizes, depth=0, split_slots=program.splits)
    else:
        prefix = program.prefix() if program.kind == "extend" else program
        plan, work = compose_plan(tree, prefix, columns, rows, g, h, r, u, sizes, check)
        if program.kind == "extend" and plan is None:
            raise ValueError("A P5 extension requires an executable two-cut prefix")
    if plan is not None:
        install(nodes, 0, plan, tree.backend, columns, rows, program.splits, make_node)
    prefix_record = None if plan is None else dict(root_bin=plan.root.threshold,
        refine_bin=(plan.left or plan.right).threshold if plan.left or plan.right else None,
        gain=plan.gain, splits=plan.splits)
    extra_leaf = None
    if program.kind == "extend" and plan is not None:
        # P5 recompiles the exact P3 prefix under the same gradients and RNG,
        # then grows only its formerly unsplit complementary branch.
        extra_leaf = nodes[0].right if program.branch == "LEFT" else nodes[0].left
        left, right = tree.backend.partition(columns[program.root], rows, plan.root.threshold, plan.root.missing_left)
        branch_rows = right if program.branch == "LEFT" else left
        hist = tree._histograms(columns, branch_rows, g, h, r, u, (program.extension,), sizes)
        value = tree._best_split(hist, 1, (program.extension,))
        if value is not None:
            cut = Cut(value[1], value[2], value[3], value[0])
            install(nodes, extra_leaf, Plan(cut, None, None), tree.backend, columns, branch_rows, 1, make_node)
    tree.nodes = tuple(nodes)
    effective = sum(not node.is_leaf for node in nodes)
    tree.plan_receipt = dict(format="MORPHTREE_ATOMIC_GROWTH_V1", instructions=list(program.instructions()),
        work=work, planned_splits=program.splits, committed_splits=effective,
        prefix=prefix_record if program.kind == "extend" else None, leaf=extra_leaf,
        compiled_child=None if not effective else dict(prefix_record or {}, splits=effective),
        all_or_none_per_plan=True, qualification="TECHNICAL_ADAPTER_REQUIRES_LIVE_PARITY")
    return tree


def validate_frontier(genome, params, n_features):
    """Explicit new scope;old numeric atomic profiles keep their exact contract."""
    if (not 1<=n_features<=64 or not 2<=params.max_depth<=16 or not 3<=params.max_leaves<=31
            or params.feature_fraction!=1. or genome.split_program!=("OBJECTIVE_GAIN",)
            or genome.leaf_policy!="newton" or genome.regularization_policy!="global" or genome.local_policy!="none"):
        raise ValueError("Frontier scope:1..64features,depth2..16,leaves3..31,allfeatures,objective/Newton/global/no local gates")


def compile_frontier(tree, program, columns, g, h, r, u, rng, *, indices=None, sizes=None):
    """Reuse choose/install on EVERY current leaf,including non-stalled leaves.

    A plan competes by total regularized quadratic gain. Its entire split cost
    is reserved before install;no root is committed on a promise of later gain.
    This bounded greedy allocation of atomic plans is not a global tree optimum.
    """
    from .tree import TreeNode
    from .backend import PythonBackend
    from .scalable_backend import ScalableBackend
    if type(tree.backend) not in(PythonBackend,ScalableBackend):
        raise ValueError("Frontier native-C qualification is not available")
    validate_frontier(tree.genome,tree.params,len(columns))
    rows=list(range(len(g)))if indices is None else list(indices)
    if not rows:raise ValueError("Nonempty frontier training rows required")
    features=tuple(sorted(rng.sample(range(len(columns)),len(columns))))
    sizes=sizes or[max(column,default=0)+1 for column in columns]
    tree.root_count=len(rows);check=_tree_check(tree)
    def make_node(ids,depth):
        G,H,unc,missing=tree.backend.node_statistics(columns,ids,g,h,u,features,False,False)
        return TreeNode(value=tree.leaf_value(G,H,len(ids),depth,unc,missing),depth=depth)
    nodes=[make_node(rows,0)];frontier={0:rows};leaves=1;cache={};receipts=[]
    search_work=None if program.root_selection=='gain32'else dict(choose_calls=0,cached_plan_requests=0,root_probes=0,unique_expansions=0,child_histograms=0,histograms_built=0)
    while frontier and leaves<tree.params.max_leaves:
        check();remaining=tree.params.max_leaves-leaves;best=None
        for node_id,ids in sorted(frontier.items()):
            depth=nodes[node_id].depth
            if depth>=tree.params.max_depth:continue
            slots=min(program.splits,remaining);key=(node_id,slots)
            if key not in cache:
                projections={}if search_work is not None else None
                histograms_before=tree.histogram_builds
                cache[key]=choose(tree,columns,ids,g,h,r,u,features,sizes,depth=depth,split_slots=slots,
                    max_roots=32,allow_nominal=True,check=check,root_selection=program.root_selection,plans_by_slots=projections)
                if search_work is not None:
                    work=cache[key][1]
                    # All smaller-budget optima were computed on the same
                    # unchanged leaf/context. Reuse them instead of repeating
                    # its root/child histograms after another leaf wins.
                    for limit,projected in projections.items():cache[(node_id,limit)]=(projected,work)
                    search_work['choose_calls']+=1
                    search_work['root_probes']+=work.get('root_probes',0)
                    search_work['unique_expansions']+=work['expanded']
                    search_work['child_histograms']+=work['child_histograms']
                    search_work['histograms_built']+=tree.histogram_builds-histograms_before
            elif search_work is not None:search_work['cached_plan_requests']+=1
            plan,work=cache[key]
            if plan is not None:
                value=(plan.key(),node_id,plan,work)
                if best is None or value[:2]<best[:2]:best=value
        if best is None:break
        _,node_id,plan,work=best;ids=frontier.pop(node_id);before=len(nodes)
        # Install is already the qualified all-or-none graph compiler.
        install(nodes,node_id,plan,tree.backend,columns,ids,remaining,make_node)
        leaves+=plan.splits
        if leaves>tree.params.max_leaves or len(nodes)!=2*leaves-1:raise ValueError("Atomic frontier capacity accounting")
        stack=[(node_id,ids)]
        while stack:
            index,subset=stack.pop();node=nodes[index]
            if node.is_leaf:frontier[index]=subset
            else:
                left,right=tree.backend.partition(columns[node.feature],subset,node.threshold_bin,node.missing_left)
                stack.extend(((node.left,left),(node.right,right)))
        receipts.append(dict(node=node_id,depth=nodes[node_id].depth,gain=plan.gain,splits=plan.splits,
            root=dict(feature=plan.root.feature,threshold=plan.root.threshold,missing_left=plan.root.missing_left,gain=plan.root.gain),
            left=None if plan.left is None else dict(feature=plan.left.feature,threshold=plan.left.threshold,missing_left=plan.left.missing_left,gain=plan.left.gain),
            right=None if plan.right is None else dict(feature=plan.right.feature,threshold=plan.right.threshold,missing_left=plan.right.missing_left,gain=plan.right.gain),
            leaves_after=leaves,nodes_added=len(nodes)-before,work=work))
        cache={key:value for key,value in cache.items()if key[0]!=node_id}
    tree.nodes=tuple(nodes)
    tree.plan_receipt=dict(format="MORPHTREE_ATOMIC_FRONTIER_V1",instructions=list(program.instructions()),
        committed_splits=leaves-1,plans=receipts,all_or_none_per_plan=True,
        approximation=("At most32distinct ordered partitions from first64ranked roots per leaf;greedy allocation,not global optimality"if program.root_selection=="partitions32"else"Top32 root candidates per leaf;greedy allocation of whole plans;not global optimality"),
        qualification="EXPERIMENTAL_AUTHENTIC_TRAINING_AND_EXPORT_PARITY_PENDING")
    if search_work is not None:
        tree.plan_receipt['search_work']=search_work
        tree.plan_receipt['work_scope']='All chooser calls including uncommitted leaves;per-plan work may be shared across slot projections and must not be summed as total cost'
    return tree


def execution_evidence(models):
    """Actual compiler execution before SEARCH;no predictions or labels read."""
    evidence=[]
    for member,model in enumerate(models):
        for index,tree in enumerate(model.trees):
            receipt=getattr(tree,'plan_receipt',None)
            if not isinstance(receipt,dict)or receipt.get('format')!='MORPHTREE_ATOMIC_FRONTIER_V1':raise ValueError('Actual frontier execution receipt missing')
            program=GrowthProgram.parse(model.genome.growth_program)
            if receipt.get('instructions')!=list(program.instructions()):raise ValueError('Executed frontier root allocation differs from the declared learner')
            if program.root_selection=='partitions32':
                totals=receipt.get('search_work')
                required={'choose_calls','cached_plan_requests','root_probes','unique_expansions','child_histograms','histograms_built'}
                if(type(totals)is not dict or set(totals)!=required or any(type(v)is not int or v<0 for v in totals.values())
                        or totals['choose_calls']<len(receipt['plans'])or totals['root_probes']>64*totals['choose_calls']
                        or not totals['unique_expansions']<=min(totals['root_probes'],32*totals['choose_calls'])
                        or totals['histograms_built']<totals['child_histograms']):
                    raise ValueError('Complete partition-frontier search work required')
                for row in receipt['plans']:
                    work=row['work']
                    if(work.get('root_selection')!='partitions32'or work.get('maximum_expansions')!=32 or work.get('maximum_root_probes')!=64
                            or any(type(work.get(k))is not int for k in('expanded','root_probes','partition_cache_hits'))
                            or not 0<=work['expanded']<=32 or not work['expanded']<=work['root_probes']<=64
                            or work['partition_cache_hits']!=work['root_probes']-work['expanded']):
                        raise ValueError('Partition frontier work exceeds its declared allocation')
            actual=sum(not node.is_leaf for node in tree.nodes)
            if receipt['committed_splits']!=actual or sum(v['splits']for v in receipt['plans'])!=actual:raise ValueError('Executed frontier does not match learned topology')
            for plan in receipt['plans']:
                root=tree.nodes[plan['node']]
                for node,cut in ((root,plan['root']),(tree.nodes[root.left],plan['left']),(tree.nodes[root.right],plan['right'])):
                    if cut is not None and(node.is_leaf or(node.feature,node.threshold_bin,node.missing_left)!=(cut['feature'],cut['threshold'],cut['missing_left'])):
                        raise ValueError('Executed frontier cuts differ from the committed plan')
            evidence.append(dict(member=member,scalar_tree=index,nodes=len(tree.nodes),committed_splits=actual,
                multistep_plans=sum(v['splits']>1 for v in receipt['plans']),
                proactive_multistep_plans=sum(v['splits']>1 and(v['work'].get('best_single_gain')or 0)>0 for v in receipt['plans']),
                plans=receipt['plans']))
    return evidence


def migrate_legacy(genome, *, historical_profile):
    """Explicit semantic migration: labels alone cannot identify old lookahead."""
    if type(genome) is not dict or historical_profile not in ("P1_TWO_SPLIT", "P3_COMPOSE", "P5_SUCCESSIVE"):
        raise ValueError("Named, authenticated historical profile required")
    from .config import AlgorithmGenome
    data = dict(genome)
    if data.get("growth_policy") == "lookahead":
        if data.get("growth_program") not in (None, (), []):
            raise ValueError("Unexpected historical lookahead operands")
        if historical_profile == "P3_COMPOSE":
            raise ValueError("P3 composition migration needs its actual program")
        data.update(growth_policy="composed", growth_program=GrowthProgram(
            "atomic3" if historical_profile == "P5_SUCCESSIVE" else "atomic2").instructions())
    elif data.get("growth_policy") == "composed":
        program = GrowthProgram.parse(data.get("growth_program"))
        if program.kind not in (("compose", "extend") if historical_profile == "P5_SUCCESSIVE" else ("compose",)):
            raise ValueError("Historical program does not match its declared profile")
    else:
        data.setdefault("growth_program", ())
    return AlgorithmGenome(**data)
