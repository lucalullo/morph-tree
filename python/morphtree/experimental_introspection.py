"""Opt-in mutation diagnostics, with explicit limits on pre-fit identification.

No learner, OOF fit, new mutation family, SEARCH rule or utility ranker lives here.
Empirical function-space bounds are not predictions of a refitted algorithm.
"""
from collections import Counter,defaultdict
from contextlib import contextmanager
from dataclasses import replace
from .scalable_backend import Column,ScalableBackend
from .tree import TreeNode
import copy,math,time
from numbers import Integral,Real
from collections.abc import Sequence

SCHEMA="PRIVATE_MUTATION_INTROSPECTION_1"
POLICY="ACTIVE_BEFORE_PROVED_NO_OP_1"
ALLOWED_ROLES={"TRAIN","OOF"}
_SCALABLE_TREE_TRAVERSAL = ScalableBackend.predict_tree


def _loss(task,y,p):
    from .scalable import point_loss
    return list(point_loss(task,y,p))


def contrast_summary(points,groups=None,*,unit="rows_not_independent"):
    if not points or any(not math.isfinite(x) for x in points):raise ValueError("Finite paired contrasts required")
    if groups is None:groups=[0]*len(points)
    if len(groups)!=len(points):raise ValueError("Aligned group identity")
    cells=defaultdict(list)
    for g,value in zip(groups,points):cells[g].append(value)
    means=[math.fsum(v)/len(v) for v in cells.values()]
    average=math.fsum(means)/len(means)
    sd=None if len(means)<2 else math.sqrt(math.fsum((v-average)**2 for v in means)/(len(means)-1))
    return dict(mean=math.fsum(points)/len(points),block_means=means,block_rows=[len(v) for v in cells.values()],
        block_SD=sd,negative_blocks=sum(v<0 for v in means),zero_blocks=sum(v==0 for v in means),
        declared_blocks=len(means),independent_units=None,unit=unit,confidence_interval=None,
        uncertainty_reason="Block identities do not establish independence. Conditional OOF folds and rows are not independent sources.")


def response_evidence(task,y,parent,child,*,role,groups=None):
    """Exact observed loss contrast; task-specific alignment/curvature identity.

    Regression: gain=2 E[(y-p)h]-E[h²]. Classification: with logit change d,
    gain=E[(onehot(y)-p)·d]-E[KL(p||q)]. The latter is not an MSE identity.
    """
    if role not in ALLOWED_ROLES:raise PermissionError("Proposal evidence may use TRAIN or genuine OOF only")
    lp,lq=_loss(task,y,parent),_loss(task,y,child)
    gains=[a-b for a,b in zip(lp,lq)]
    exact_same=parent==child
    alignment=[];penalty=[];scope="EXACT_OBSERVED_RESPONSE_NOT_UNTRAINED_MUTATION"
    if task=="regression":
        for yy,p,q in zip(y,parent,child):
            h=q-p;alignment.append(2*(yy-p)*h);penalty.append(h*h)
        identity="QUADRATIC_RESIDUAL_ALIGNMENT_MINUS_AMPLITUDE"
    else:
        compact = (type(task) is str and type(role) is str
                   and task == "binary" and role == "TRAIN" and groups is None
                   and type(y) is list and type(parent) is list and type(child) is list
                   and all(type(v) is int for v in y)
                   and all(type(v) is float for v in parent) and all(type(v) is float for v in child))
        if compact:
            from itertools import chain
            clipped=any(not (1e-15<1-v<1-1e-15 and 1e-15<v<1-1e-15) for v in chain(parent,child))
        else:
            pp=[[1-v,v] for v in parent] if task=="binary" else parent
            qq=[[1-v,v] for v in child] if task=="binary" else child
            clipped=any(not 1e-15<v<1-1e-15 for row in pp+qq for v in row)
        if clipped:
            # Clipped point-loss remains exactly measurable, but it is not the
            # same differentiable objective at its clipping boundary.
            return dict(scope=scope,role=role,identity="POINT_LOSS_ONLY_AT_CLIP_BOUNDARY",alignment=None,penalty=None,
                gain=math.fsum(gains)/len(gains),exact_prediction_identity=exact_same,
                uncertainty=contrast_summary(gains,groups,unit="conditional_OOF" if role=="OOF" else "TRAIN_descriptive"))
        if compact:
            for yy,p1,q1 in zip(y,parent,child):
                p0,q0=1-p1,1-q1
                d0,d1=math.log(q0/p0),math.log(q1/p1)
                expectation=math.fsum((p0*d0,p1*d1))
                alignment.append((d1 if yy else d0)-expectation)
                penalty.append(-expectation)
        else:
            for yy,p,q in zip(y,pp,qq):
                d=[math.log(b/a) for a,b in zip(p,q)]
                expectation=math.fsum(a*b for a,b in zip(p,d))
                alignment.append(d[yy]-expectation);penalty.append(-expectation)
        identity="LOG_LOSS_SCORE_ALIGNMENT_MINUS_KL_CURVATURE"
    a=math.fsum(alignment)/len(y);b=math.fsum(penalty)/len(y);gain=math.fsum(gains)/len(y)
    # A floating-point error allowance for a derived identity only. Never used
    # to declare identical predictions, choose a winner, or change SEARCH.
    error=abs(gain-(a-b));roundoff=64*math.ulp(max(1.,abs(a),abs(b),abs(gain)))
    if error>roundoff:raise ArithmeticError("Loss decomposition outside numerical operation bound")
    cause=("EXACT_NO_OP" if exact_same else "WRONG_OBSERVED_DIRECTION" if a<=0 and gain<0 else
           "AMPLITUDE_OR_CURVATURE_EXCEEDS_ALIGNMENT" if a>0 and gain<0 else
           "OBSERVED_BENEFIT" if gain>0 else "NO_OBSERVED_GAIN")
    return dict(scope=scope,role=role,identity=identity,alignment=a,penalty=b,gain=gain,cause=cause,
        identity_error=error,roundoff_allowance=roundoff,exact_prediction_identity=exact_same,
        uncertainty=contrast_summary(gains,groups,unit="conditional_OOF" if role=="OOF" else "TRAIN_descriptive"))


def _key(v):
    if isinstance(v,float) and math.isnan(v):return ("missing",)
    if isinstance(v,float) and not math.isfinite(v):raise ValueError("Finite diagnostic features")
    return ("value",v)


def partition_floor(task,y,keys):
    """Closed-form optimistic empirical floor, not fitted model coefficients.

    It permits one unconstrained constant response per occupied cell, often
    many more parameters than either permitted native mutation can construct.
    """
    if not y or len(y)!=len(keys) or len(y)>=10**12:raise ValueError("Bounded aligned empirical cells")
    cells=defaultdict(list)
    for key,value in zip(keys,y):cells[key].append(value)
    total=0.
    for values in cells.values():
        if task=="regression":
            mean=math.fsum(v/len(values) for v in values)
            total+=math.fsum((v-mean)**2 for v in values)
        else:
            counts=Counter(values);n=len(values)
            total+=math.fsum(-c*math.log(c/n) for c in counts.values())
    return dict(empirical_loss_lower_bound=total/len(y),occupied_cells=len(cells),
        free_responses=len(cells) if task=="regression" else None,
        scope="Unrestricted cell responses; not a capacity-matched descendant or achievable native-fit estimate")


def _canonical_complete_routing(nodes, bins, rows):
    if not bins or any(type(column) is not Column or len(column)!=rows for column in bins):
        return False
    for i,node in enumerate(nodes):
        if type(node) is not TreeNode or type(node.is_leaf) is not bool:
            return False
        if not node.is_leaf and (type(node.feature) is not int or not 0<=node.feature<len(bins)
                or type(node.threshold_bin) is not int or type(node.missing_left) is not bool
                or type(node.left) is not int or type(node.right) is not int
                or not i<node.left<len(nodes) or not i<node.right<len(nodes)):
            return False
    return True


def _verified_leaf_route(member,tree,xb,n,*,routes_only):
    if not tree.nodes:raise ValueError("Authentic learned tree nodes required")
    predict=member.backend.predict_tree
    # The full-view evidence at 1024 rows covered up to 4 columns and 9
    # nodes per tree. A bin-column check, node check and a possible node
    # tag contribute at most width + 2*nodes structural visits. Keep at
    # least the measured row-to-structure ratio and preserve small views.
    if ((routes_only or 1024<=n<=4096) and type(member.backend) is ScalableBackend
            and getattr(predict,"__func__",None) is _SCALABLE_TREE_TRAVERSAL
            and (all(type(node) is TreeNode for node in tree.nodes) if routes_only
                 else (type(xb) is list and 1024*(len(xb)+2*len(tree.nodes))<=22*n
                       and _canonical_complete_routing(tree.nodes,xb,n)))):
        # The canonical traversal reads value only at the terminal leaf.
        tagged=tuple(replace(node,value=i) if node.is_leaf else node for i,node in enumerate(tree.nodes))
        return predict(tagged,xb)
    leaf_ids=[];leaves=[]
    for i in range(n):
        node_id=0
        for _ in range(len(tree.nodes)+1):
            node=tree.nodes[node_id]
            if node.is_leaf:break
            col=xb[node.feature];b=col[i]
            left=(b==node.threshold_bin) if getattr(col,"nominal",False) else node.missing_left if b==0 else b<=node.threshold_bin
            node_id=node.left if left else node.right
        else:raise ValueError("Cyclic diagnostic routing")
        leaf_ids.append(node_id);leaves.append(node.value)
    if leaves!=list(predict(tree.nodes,xb)):raise ValueError("Diagnostic routing differs from executable prediction")
    return leaf_ids


def routing_view(parent,table,res,*,routes_only=False):
    """Use actual fitted encoders/binners and native nominal/missing semantics."""
    n=len(table);trees=sum(len(m.trees) for m in parent.models)
    if n>4096 or trees>512:raise ValueError("P8 experimental diagnostic shape not qualified")
    res.reserve(n*max(1,trees)*48+n*table.width*40,"P8 routing/cell diagnostic workspace")
    encoded=parent.encoder.transform(table);keys=[[] for _ in range(n)];first_bins=None
    for member in parent.models:
        xb=member.backend.bin(member.binner,encoded)
        if not routes_only and first_bins is None:first_bins=xb
        for tree in member.trees:
            for path,leaf_id in zip(keys,_verified_leaf_route(member,tree,xb,n,routes_only=routes_only),strict=True):
                path.append(leaf_id)
        del xb
    for i,route in enumerate(keys):keys[i]=tuple(route)
    if routes_only:return dict(route_keys=keys)
    columns=[list(encoded.column(j)) for j in range(table.width)]
    raw_keys=[tuple(_key(col[i]) for col in columns) for i in range(n)]
    bins=[tuple(col[i] for col in first_bins) for i in range(n)]
    return dict(route_keys=keys,feature_keys=raw_keys,bins=bins,
        scalar_trees=trees,rows=n,features=table.width,preprocessing="Actual fitted TRAIN encoder and binner; native category equality and missing codes")


def parent_profile(parent,table,y,prediction,res):
    from .scalable import digest
    view=routing_view(parent,table,res);task=parent.task
    constant={}
    for route,p in zip(view["route_keys"],prediction):
        key=tuple(p) if isinstance(p,(tuple,list)) else p
        if route in constant and constant[route]!=key:raise ValueError("Parent predictions are not constant on full executable routing cells")
        constant[route]=key
    loss=math.fsum(_loss(task,y,prediction))/len(y)
    route=partition_floor(task,y,view["route_keys"]);features=partition_floor(task,y,view["feature_keys"])
    # Feature equality must refine every executable routing distinction.
    mapping=defaultdict(set)
    for f,r in zip(view["feature_keys"],view["route_keys"]):mapping[f].add(r)
    if any(len(v)>1 for v in mapping.values()):raise ValueError("Feature-identical rows take different routes")
    probes=[]
    for feature in range(min(4,table.width)):
        keys=[(r,b[feature]) for r,b in zip(view["route_keys"],view["bins"])]
        floor=partition_floor(task,y,keys)
        probes.append(dict(features=[feature],floor=floor,additional_cells=floor["occupied_cells"]-route["occupied_cells"],
            optimistic_additional_routing_gain=route["empirical_loss_lower_bound"]-floor["empirical_loss_lower_bound"]))
    for a in range(min(4,table.width)):
        for b in range(a+1,min(4,table.width)):
            keys=[(r,v[a],v[b]) for r,v in zip(view["route_keys"],view["bins"])]
            floor=partition_floor(task,y,keys)
            probes.append(dict(features=[a,b],floor=floor,additional_cells=floor["occupied_cells"]-route["occupied_cells"],
                optimistic_additional_routing_gain=route["empirical_loss_lower_bound"]-floor["empirical_loss_lower_bound"]))
    return dict(parent_sha256=digest(parent.packet()),task=task,TRAIN_loss=loss,routing=route,features=features,
        response_headroom_relaxation=loss-route["empirical_loss_lower_bound"],
        routing_headroom_relaxation=route["empirical_loss_lower_bound"]-features["empirical_loss_lower_bound"],
        irreducible_on_observed_identical_features=features["empirical_loss_lower_bound"],
        routing_sha256=digest(view["route_keys"]),probes=probes,
        candidate_utility="NOT_IDENTIFIED: global split/growth refits do not supply a fixed correction response",
        uncertainty="TRAIN bounds are not future gain or statistical confidence. Probe maxima incur selection; no positive-effect threshold is inferred.",
        capacity="Cell relaxation may exceed native tree/leaf budget and is never submitted as a new learned program"),view


def lineage_information(previous,current,old_prediction,new_prediction,y,task):
    mapping=defaultdict(set)
    for old,new in zip(previous["route_keys"],current["route_keys"]):mapping[new].add(old)
    return dict(observed_partition_refines_parent=all(len(v)==1 for v in mapping.values()),
        merged_ancestor_distinctions=sum(len(v)-1 for v in mapping.values()),
        previous_cells=len(set(previous["route_keys"])),current_cells=len(set(current["route_keys"])),
        response=response_evidence(task,y,old_prediction,new_prediction,role="TRAIN"),
        scope="Observed TRAIN support only, not proof of global functional containment; a direct method with the same fitted parent has the same information")


def validate_oof(task,oof,folds,y,rows):
    """Validate coverage before any routing, prediction or snapshot publication.

    This checks the supplied conditional OOF packet, not whether an adaptive
    training prefix was out of fold. That provenance remains a separate claim.
    """
    if rows<1 or len(y)!=rows or len(oof)!=rows or not isinstance(folds,Sequence) or not folds:
        raise ValueError("Incomplete genuine OOF")
    fold_ids=[None]*rows
    for j,held in enumerate(folds):
        if not isinstance(held,Sequence) or not held:raise ValueError("Nonempty replayable genuine OOF fold required")
        for i in held:
            if isinstance(i,bool) or not isinstance(i,Integral) or not 0<=i<rows or fold_ids[i] is not None:
                raise ValueError("Invalid genuine OOF coverage")
            fold_ids[i]=j
    if any(v is None for v in fold_ids):raise ValueError("Incomplete genuine OOF")
    def finite(value):return isinstance(value,Real) and not isinstance(value,bool) and math.isfinite(value)
    if task=="multiclass":
        if not isinstance(oof[0],(list,tuple)) or len(oof[0])<2:raise ValueError("Typed multiclass OOF rows")
        width=len(oof[0])
        if any(not isinstance(p,(list,tuple)) or len(p)!=width or any(not finite(v) or not 0<=v<=1 for v in p) for p in oof):
            raise ValueError("Aligned finite multiclass OOF probabilities")
        # Same probability contract as the downstream target decomposition.
        # Reject before prediction/routing or diagnostic evidence is recorded.
        if any(not math.isclose(math.fsum(p),1.,rel_tol=0.,abs_tol=1e-12) for p in oof):
            raise ValueError("Multiclass OOF rows must be probability simplexes")
        if any(isinstance(v,bool) or not isinstance(v,Integral) or not 0<=v<width for v in y):
            raise ValueError("Encoded multiclass targets must match OOF columns")
    elif task in ("regression","binary"):
        if any(not finite(v) for v in oof):raise ValueError("Finite scalar OOF predictions")
        if task=="binary" and any(not 0<=v<=1 for v in oof):raise ValueError("Binary OOF probabilities")
        if task=="binary" and any(isinstance(v,bool) or not isinstance(v,Integral) or v not in (0,1) for v in y):
            raise ValueError("Binary OOF targets must be encoded classes 0 and 1")
        if task=="regression" and any(not finite(v) for v in y):raise ValueError("Finite regression OOF targets")
    else:raise ValueError("Known OOF task required")
    return fold_ids


class MutationIntrospection:
    """Instrument the existing public fit; nomination correction is opt-in.

    Active-first uses a semantic proof already supplied by the engine. It
    does not infer utility from high error or turn unknown mutations into NO_OP.
    """
    def __init__(self,*,nomination="shadow",candidate_observer=None):
        if nomination not in ("shadow","active_first"):raise ValueError("Known experimental nomination policy")
        self.nomination=nomination;self.observer=candidate_observer;self.records=[];self.parents={};self.ids={};self.wall_CPU=[0.,0.];self._begun=False;self._session_consumed=False
    def fresh_session(self):
        if type(self)is not MutationIntrospection:
            raise ValueError('Custom introspection must define how its configuration starts a fresh fit session')
        return type(self)(nomination=self.nomination,candidate_observer=self.observer)
    @contextmanager
    def _timed(self):
        start=time.perf_counter(),time.process_time()
        try:yield
        finally:
            self.wall_CPU[0]+=time.perf_counter()-start[0];self.wall_CPU[1]+=time.process_time()-start[1]
    def begin(self,task,classes,table,y,seed):
        from .scalable_receipts import data_identity
        if self._begun:raise PermissionError("One introspection session per genuine fit attempt")
        self._begun=True;self._session_consumed=True;self.task=task;self.classes=copy.deepcopy(classes);self.seed=seed
        self.train_identity=data_identity(table,y,"TRAIN");self.y=list(y)
        self.records.append(dict(stage="BEGIN",task=task,classes=self.classes,TRAIN=self.train_identity,source_role="TRAIN"))
    def attempt_limit(self,original,requested):return original
    def requires_OOF(self):return True
    def pending(self,parent,genes,parent_identity,seen,original):return original
    def exhaustion_reason(self,original):return original
    def anchor(self,parent):
        from .scalable import digest
        with self._timed():
            identity=digest(parent.packet());pin=None
            if self.observer is not None:pin=self.observer._publish(self.observer.root/(identity+"-INITIAL-PARENT.json"),
                dict(schema="PRIVATE_INITIAL_PARENT_1",model=parent.packet(),parent_sha256=identity,TRAIN=self.train_identity,
                    classes=self.classes,stage="BEFORE_ANY_DIAGNOSIS",fixture=self.observer.fixture))
            self.records.append(dict(stage="INITIAL_PARENT",parent=identity,packet_saved=pin is not None,sha256=pin))
    def unavailable(self,parent,support):
        from .scalable import digest
        self.records.append(dict(stage="UNAVAILABLE",parent=digest(parent.packet()),reason=support["reason"],support=support,decision="KEEP_PARENT_STRUCTURAL_STAGE"))
    def diagnose(self,parent,oof,folds,pending,table,y,res):
        from .scalable import digest
        with self._timed():
            fold_id=validate_oof(parent.task,oof,folds,y,len(table))
            loss=_loss(parent.task,list(y),list(oof))
            pred=list(parent.probabilities(table,res));profile,view=parent_profile(parent,table,list(y),pred,res)
            identity=profile["parent_sha256"]
            # This process-local binding is never serialized as evidence. Bins
            # may be consumed only for this actual parent and TRAIN table.
            view["_binding"]=(identity,id(parent),id(table),len(table),table.width)
            profile["OOF"]=dict(prediction_sha256=digest(list(oof)),fold_ids_sha256=digest(fold_id),
                fold_losses=[math.fsum(loss[i] for i in held)/len(held) for held in folds],
                residual_score_energy=math.fsum((yy-p)**2 for yy,p in zip(y,oof))/len(y) if parent.task!="multiclass" else
                    math.fsum(math.fsum((int(yy==c)-p[c])**2 for c in range(len(p))) for yy,p in zip(y,oof))/len(y),
                scope="Software fixture, not genuine OOF evidence" if self.observer is not None and self.observer.fixture else "Genuine conditional OOF of selected program, not OOF of whole adaptive prefix",
                independent_sources=1)
            if self.parents:
                # Accepted parents are the only subsequent diagnosis inputs.
                last=next(reversed(self.parents.values()))
                profile["generation_information"]=lineage_information(last["view"],view,last["prediction"],pred,list(y),parent.task)
            self.parents[identity]=dict(profile=profile,view=view,prediction=pred,OOF=list(oof),fold_ids=fold_id)
            if self.observer is not None:
                # Keep the genuine conditional OOF values, folds and actual
                # parent weights even when no child is ever admitted. Never
                # persist raw targets or invent whole-prefix OOF provenance.
                payload=dict(schema="PRIVATE_PARENT_DIAGNOSTIC_SNAPSHOT_1",model=parent.packet(),parent_sha256=identity,
                    TRAIN=self.train_identity,classes=self.classes,TRAIN_prediction=pred,OOF_prediction=list(oof),fold_ids=fold_id,
                    profile=profile,stage="BEFORE_NOMINATION",whole_adaptive_procedure_OOF=False,fixture=self.observer.fixture)
                profile["diagnostic_snapshot_sha256"]=self.observer._publish(self.observer.root/(identity+"-PARENT-DIAGNOSIS.json"),payload)
            self.records.append(dict(stage="PRE_NOMINATION_DIAGNOSIS",profile=copy.deepcopy(profile),pending=copy.deepcopy(pending)))
    def nominate(self,parent,pending,legacy_order,generation):
        from .scalable import digest
        with self._timed():
            active={v["gene"]:v["active"] for v in pending}
            order=[g for g in legacy_order if g in active]
            if self.nomination=="active_first":order=[g for g in order if active[g]]+[g for g in order if not active[g]]
            status=[dict(gene=g,applicability="MAY_CHANGE_AFTER_REFIT" if active[g] else "PROVED_INACTIVE",
                direction=None,expected_gain=None,uncertainty="UNTRAINED_RESPONSE_NOT_IDENTIFIED" if active[g] else "SEMANTIC_PROOF",
                cost=dict(additional_FULL_TRAIN_components=len(parent.models),additional_scalar_trees=sum(len(m.trees) for m in parent.models),additional_OOF_components=0),
                reason="No unjustified benefit rank; preserve exploration among active rules" if active[g] else "Do not spend the only nomination on a proved NO_OP while an active operator remains") for g in order]
            self.records.append(dict(stage="NOMINATION",generation=generation,parent=digest(parent.packet()),policy=self.nomination,
                legacy=list(legacy_order),order=order,evidence=status,
                hypothesis="Semantic applicability can avoid a known wasted attempt. Predictive gain requires independent validation; no guarantee from residual concentration."))
            return tuple(order)
    def candidate(self,parent,child):
        from .scalable import digest
        with self._timed():
            a,b=digest(parent.packet()),digest(child.packet())
            # Save the genuine full packet before SEARCH or any potential
            # rejection. No reconstructed weights or untrained counterfactual.
            if self.observer is not None:self.ids[(a,b)]=self.observer.observe(child.packet(),a,
                dict(phase="DESCENDANT",TRAIN_sha256=self.train_identity["source_sha256"],seed=self.seed))
            self.records.append(dict(stage="CANDIDATE_TRAINED_BEFORE_SEARCH",parent=a,child=b,packet_saved=self.observer is not None,
                scope="Already-trained candidate, never a pre-fit forecast"))
    def decision(self,parent,child,decision,reason,parent_loss,child_loss):
        from .scalable import digest
        with self._timed():
            a,b=digest(parent.packet()),digest(child.packet())
            if self.observer is not None:self.observer.decision(self.ids[(a,b)],dict(decision=decision,parent_sha256=a,reason=reason,SEARCH_parent=parent_loss,SEARCH_child=child_loss))
            self.records.append(dict(stage="SEARCH_DECISION",parent=a,child=b,decision=decision,reason=reason,
                scope="Outcome recorded after nomination; never used to fit this experimental nomination policy"))
    def freeze(self,parent,reason):
        from .scalable import digest
        self.records.append(dict(stage="FREEZE",parent=digest(parent.packet()),reason=reason))
        self.release_training_state()
    def release_training_state(self):
        self.__dict__.pop('y',None);self.__dict__.pop('resources',None)
    def adopt_selected_branch(self,selected,*,family,parent_sha256):
        """Keep the caller's adapter reference, with the selected branch state.

        Only diagnostics are adopted. This never nominates, trains or selects
        a program. Every branch's original receipt remains in the fit log.
        """
        if type(selected) is not type(self) or selected is self or not selected._begun:
            raise ValueError("A completed independent adapter of the same type is required")
        if family not in ("boost","bag") or type(parent_sha256) is not str or len(parent_sha256)!=64 or any(c not in "0123456789abcdef" for c in parent_sha256):
            raise ValueError("Selected family and exact retained parent identity required")
        frozen=next((r for r in reversed(selected.records) if r.get("stage")=="FREEZE"),None)
        if frozen is None or frozen["parent"]!=parent_sha256:
            raise ValueError("Selected diagnostic branch must end at the retained program")
        state=dict(selected.__dict__)
        self.__dict__.clear();self.__dict__.update(state)
        self._selected_temporary_branch=dict(family=family,parent_sha256=parent_sha256)
        self.records.append(dict(stage="SELECTED_TEMPORARY_BRANCH",**self._selected_temporary_branch))
    def report(self):
        result=dict(schema=SCHEMA,policy=self.nomination,records=copy.deepcopy(self.records),wall_CPU_s=list(self.wall_CPU),
            conditional_OOF_only=True,selection_uses_SEARCH_labels=False,utility_forecast_qualified=False)
        if hasattr(self,"_selected_temporary_branch"):result["selected_temporary_branch"]=copy.deepcopy(self._selected_temporary_branch)
        return result
    def receipt(self):
        """Bounded persistence metadata; raw snapshots stay in explicit custody."""
        result=dict(schema=SCHEMA,policy=self.nomination,status="EXPERIMENTAL_NOT_PREDICTIVELY_QUALIFIED",
            fixture_only=bool(self.observer is not None and self.observer.fixture),
            parent_diagnostics=[dict(parent=k,profile=copy.deepcopy(v["profile"])) for k,v in self.parents.items()],
            nominations=[copy.deepcopy(r) for r in self.records if r["stage"]=="NOMINATION"],
            snapshot_directory=str(self.observer.root) if self.observer is not None else None,
            wall_CPU_s=list(self.wall_CPU),conditional_OOF_only=True,repeat_discovery_on_load=False,
            export_scope="Frozen selected training program only. Experimental search/diagnostics are not the autonomous trainer.")
        if hasattr(self,"_selected_temporary_branch"):result["selected_temporary_branch"]=copy.deepcopy(self._selected_temporary_branch)
        return result


def _paired_row_mean_interval(contrasts,groups,z):
    """Working CR1 cluster sandwich for the row-mean contrast.

    Center each cluster total by its own row count times the common mean.
    Centering scaled totals by one common cluster mean instead confounds
    variable cluster size with loss variation. Independence/normal coverage
    remain assumptions;this is neither a future-risk nor finite-sample bound.
    """
    unique=tuple(dict.fromkeys(groups));G=len(unique);N=len(contrasts)
    totals={g:0. for g in unique};sizes={g:0 for g in unique}
    for group,value in zip(groups,contrasts):totals[group]+=value;sizes[group]+=1
    # Preserve the existing row-weighted point estimate and its operation order.
    try:
        mean=math.fsum(total*G/N for total in totals.values())/G
        se=None if G<2 else math.hypot(*((totals[g]-sizes[g]*mean)/N for g in unique))*math.sqrt(G/(G-1))
        lower=None if se is None else mean-z*se;upper=None if se is None else mean+z*se
        if math.isfinite(mean)and all(v is None or math.isfinite(v)for v in(se,lower,upper)):
            return dict(gain=mean,se=se,lower=lower,upper=upper,groups=G)
    except OverflowError:
        pass # Retry arithmetic only;no repeated prediction,training or selection.
    except ValueError:
        # fsum rejects +inf together with -inf. Only recover when this exact
        # intermediate overflow is present;unrelated ValueErrors still escape.
        if all(math.isfinite(total*G/N)for total in totals.values()):raise
    # The old normal-range path is retained bit for bit. Its cluster totals or
    # total*G can still overflow before the previous norm scaling. Average the
    # finite rows first and form normalized cluster scores in the fallback.
    from statistics import mean as precise_mean
    mean=precise_mean(contrasts)
    if all(v==contrasts[0]for v in contrasts):
        se=None if G<2 else 0.
    else:
        normalized={g:[]for g in unique}
        for group,value in zip(groups,contrasts):normalized[group].append(value/N)
        scores=[math.fsum(normalized[g])-mean*(sizes[g]/N)for g in unique]
        se=None if G<2 else math.hypot(*scores)*math.sqrt(G/(G-1))
    if se is not None and not math.isfinite(se):se=None
    radius=None if se is None else z*se
    lower=None if radius is None else mean-radius;upper=None if radius is None else mean+radius
    if any(v is not None and not math.isfinite(v)for v in(lower,upper)):lower=upper=None
    return dict(gain=mean,se=se,lower=lower,upper=upper,groups=G)


def paired_prefix_decision(parent_loss,candidate_loss,groups,*,look):
    """Paired prefix-risk decision,not a bound on full-refit/future utility.

    Working normal intervals on independent original-unit contrasts. Alpha.05
    is split BEFORE outcomes over2attempts*2looks*(2parent+1pair comparisons).
    Coverage is an assumption to calibrate,not a finite-sample guarantee.
    """
    from statistics import NormalDist
    if look not in(0,1)or not parent_loss or len(groups)!=len(parent_loss)or not 1<=len(candidate_loss)<=2:raise ValueError('Bounded paired decision input')
    if any(len(v)!=len(groups)for v in candidate_loss.values()):raise ValueError('Aligned diagnostic losses')
    if any(not math.isfinite(v)for row in[parent_loss,*candidate_loss.values()]for v in row):raise ValueError('Finite paired losses')
    z=NormalDist().inv_cdf(1-.05/12)
    def interval(a,b):
        return _paired_row_mean_interval([x-y for x,y in zip(a,b)],groups,z)
    evidence={name:interval(parent_loss,loss)for name,loss in candidate_loss.items()}
    eligible=[name for name,v in evidence.items()if v['lower']is not None and v['lower']>0]
    pair=None
    if len(candidate_loss)==2:
        names=sorted(candidate_loss);pair=dict(first=names[0],second=names[1],**interval(candidate_loss[names[0]],candidate_loss[names[1]]))
    ambiguous=any(v['lower']is None or v['lower']<=0<v['upper']for v in evidence.values())
    if pair and len(eligible)==2:ambiguous|=pair['lower']is None or pair['lower']<=0<=pair['upper']
    more=look==0 and ambiguous
    order=[]
    if eligible and not more:
        if len(eligible)==2 and pair['lower']<=0<=pair['upper']:
            order=sorted(eligible) # frontier2 is the fixed cheaper-plan tie break.
        else:order=sorted(eligible,key=lambda name:(-evidence[name]['gain'],name))
    return dict(order=order[:1],need_more=more,evidence=evidence,pair=pair,alpha_family=.05,comparisons_reserved=12,
        reason='ADDITIONAL_DISJOINT_DIAG_UNITS'if more else'PAIRED_PREFIX_GAIN_SUPPORTED'if order else'KEEP_PARENT_NO_SUPPORTED_PREFIX_GAIN',
        uncertainty_estimator='CLUSTER_ROW_MEAN_CR1_V2',uncertainty_scope='Working normal row-mean cluster sandwich;not distribution-free,not a full-child risk bound or SEARCH replacement')


def progressive_full_decision(contrasts,groups,*,look):
    """Allocate a SEARCH trial, not certify a future improvement.

    Exactly equal predictions imply a zero contrast without reading y. Such
    rows and units remain in the denominator and variance. The old working
    radius is retained; inconclusive evidence is no longer an automatic veto.
    """
    from statistics import NormalDist
    if look not in(0,1)or not contrasts or len(contrasts)!=len(groups)or any(not math.isfinite(x)for x in contrasts):raise ValueError('Aligned finite full-child contrasts required')
    summary=_paired_row_mean_interval(contrasts,groups,NormalDist().inv_cdf(1-.05/12))
    mean,se,lower,upper,G=(summary[k]for k in('gain','se','lower','upper','groups'))
    futile=upper is not None and upper<0;supported=lower is not None and lower>0
    more=look==0 and not(futile or supported)
    return dict(gain=mean,se=se,lower=lower,upper=upper,groups=G,rows=len(contrasts),diagnostic_futility=futile,need_more=more,try_SEARCH=not futile and not more,
        reason='DIAG_NEGATIVE_EVIDENCE_SKIP_SEARCH'if futile else'ADDITIONAL_DISJOINT_DIAG_UNITS'if more else'DIAG_SUPPORTED_TRY_SEARCH'if supported else'DIAG_INCONCLUSIVE_TRY_SEARCH',
        alpha_family=.05,comparisons_reserved=12,uncertainty_estimator='CLUSTER_ROW_MEAN_CR1_V2',uncertainty_scope='Same historical working normal quantile with row-mean cluster sandwich;not a finite-sample or future-risk guarantee. Inconclusive is not proof of futility. SEARCH admission unchanged.')


class NativeFrontierIntrospection(MutationIntrospection):
    """Native fit opt-in:reuse the atomic compiler on Boost/Bag frontiers.

    Historical structural/prefix surrogates remain separate opt-in modes.
    paired_full evaluates the actual cached native descendants on disjoint
    diagnostic groups. This is not a future-risk certificate. SEARCH decides.
    """
    bank_scope='Opt-in native atomic frontier2/frontier3,unchanged tree capacity;not qualified defaults'
    def __init__(self,*,strategy='guided',ablate_P1=False,candidate_observer=None,selection='structural_proxy',source_units=None,independent_units=False,allocation='progressive',root_selection='gain32'):
        if strategy not in('guided','blind','eligible_order')or type(ablate_P1)is not bool:raise ValueError('Explicit frontier control')
        if selection not in('structural_proxy','paired_prefix','paired_full')or type(independent_units)is not bool:raise ValueError('Explicit experimental selection rule')
        if allocation not in('progressive','exhaustive'):raise ValueError('Explicit full-candidate allocation required')
        if root_selection not in('gain32','partitions32'):raise ValueError('Explicit frontier root allocation required')
        if strategy=='eligible_order'and(selection!='structural_proxy'or ablate_P1):
            raise ValueError('Eligibility order is only the fixed native frontier bank;no paired/proxy-utility or ablation policy')
        if root_selection!='gain32'and selection!='structural_proxy':raise ValueError('Partition allocation requires its separate structural-proxy development scope')
        super().__init__(nomination='active_first',candidate_observer=candidate_observer)
        self.strategy=strategy;self.ablate_P1=ablate_P1;self._scope_stop=None
        self.selection=selection;self.source_units=None if source_units is None else tuple(source_units);self.independent_units=independent_units
        self.allocation=allocation;self._full_try_limit=2;self._full_diag_slots=0;self._full_native_ordinals={};self._reviewed_full_pairs=set();self._diag_prediction_rows=0
        self.root_selection=root_selection
        self._initial_prefix_parent=None;self._fully_tried=set();self._prefix_probes={};self._roles=None;self._diag_labels_used=set()
    def fresh_session(self):
        return type(self)(strategy=self.strategy,ablate_P1=self.ablate_P1,candidate_observer=self.observer,selection=self.selection,source_units=self.source_units,independent_units=self.independent_units,allocation=self.allocation,root_selection=self.root_selection)
    def requires_OOF(self):return self.selection=='structural_proxy'and self.strategy=='guided'
    @property
    def paired_selection(self):return self.selection in('paired_prefix','paired_full')
    @property
    def selection_rule(self):return('PAIRED_NATIVE_FULL_PROGRESSIVE_2'if self.allocation=='progressive'else'PAIRED_NATIVE_FULL_2')if self.selection=='paired_full'else'PAIRED_NATIVE_PREFIX_2'
    @property
    def diagnostic_training_phase(self):return 'DIAG_CANDIDATE'if self.selection=='paired_full'else'DIAG_PROBE'
    @property
    def no_OOF_reason(self):return 'TRAIN_TYPED_PROPOSAL_NO_OOF'if self.paired_selection or self.strategy=='eligible_order'else'FROZEN_BLIND_POLICY'
    def attempt_limit(self,original,requested):
        self._full_try_limit=min(requested,2)
        return self._full_try_limit
    @staticmethod
    def role_roster(units,seed):
        from .scalable import digest
        if not units or any(type(g)is not str or not g for g in units):raise ValueError('Typed original units required')
        ordered=sorted(set(units),key=lambda g:(digest(dict(seed=seed,unit=g)),g))
        if len(ordered)<16:raise ValueError('Insufficient units for eight nonempty role buckets')
        bucket={g:i%8 for i,g in enumerate(ordered)};roles=dict(FIT=[],DIAG1=[],DIAG2=[],SEARCH=[])
        for i,g in enumerate(units):roles['FIT'if bucket[g]<4 else'DIAG1'if bucket[g]==4 else'DIAG2'if bucket[g]==5 else'SEARCH'].append(i)
        return roles
    def partition_training(self,raw,targets,seed,res,*,use_optuna,refit_full,parent_policy,parameters):
        """New explicit research protocol only;historical partition unchanged."""
        if not self.paired_selection:return None
        from .scalable import digest
        from .growth_program import validate_frontier
        from .config import AlgorithmGenome
        if use_optuna or refit_full or parent_policy is not None:raise ValueError('Paired-prefix scope requires explicit noOptuna/noFullRefit/single parent')
        if parameters.n_estimators!=2:raise ValueError('Two-round/member prefix scope must be fixed before training')
        validate_frontier(AlgorithmGenome(),parameters,raw.width)
        if not self.independent_units or self.source_units is None or len(self.source_units)!=len(raw):raise ValueError('Declared independent original-unit roster required before training')
        if any(type(v)is not str or not v for v in self.source_units)or len(raw)>4096 or raw.width>64:raise ValueError('Bounded typed source-unit contract')
        roles=self.role_roster(self.source_units,seed)
        if targets.typecode!='d'and set(targets[i]for i in roles['FIT'])!=set(targets):raise ValueError('FIT must contain every declared class')
        self._roles=roles;self._raw=raw;self._targets=targets;self._session_consumed=True
        self._diag_groups={name:tuple(sorted({self.source_units[i]for i in roles[name]},key=lambda g:(digest(dict(seed=seed,look=g)),g)))for name in('DIAG1','DIAG2')}
        self.records.append(dict(stage='PAIRED_PREFIX_ROLE_FREEZE',rosters={k:dict(rows=len(v),units=len({self.source_units[i]for i in v}),indices_sha256=digest(v))for k,v in roles.items()},
            predictive_qualification=False,independent_units_declared_not_proved=True,target_access='All SOURCE labels encoded for class metadata;numeric fitting FIT only;diagnostic losses consulted only after probe predictions freeze'))
        res.reserve(len(raw)*96,'Disjoint diagnostic indices and retained permitted SOURCE labels')
        return roles['FIT'],roles['SEARCH']
    def anchor(self,parent):
        super().anchor(parent)
        if self.paired_selection:self._initial_prefix_parent=parent
    @staticmethod
    def prefix_view(parent):
        """Read-only exact first-round/member view;never edit accepted weights."""
        from dataclasses import replace
        from .scalable import Family
        if parent.params.n_estimators!=2 or parent.genome.update_policy!='constant':raise ValueError('Qualified paired-prefix scope is two constant-step rounds/members')
        if parent.family=='bag':models=parent.models[:1]
        elif parent.family=='boost':
            model=copy.copy(parent.models[0]);K=model.n_classes if parent.task=='multiclass'else 1
            model.trees=model.trees[:K];model.steps=model.steps[:K];model.params=replace(model.params,n_estimators=1);models=[model]
        else:raise ValueError('Native paired-prefix family required')
        return Family(parent.task,parent.genome,replace(parent.params,n_estimators=1),parent.encoder,models,parent.family)
    @staticmethod
    def replacement_view(parent,probe):
        """Inference-only counterfactual:replace first round/member,keep rest.

        This is NOT a trained child or an exportable program. It evaluates an
        executable native probe conditional on ALL of the accepted parent's
        remaining knowledge. The full child must still be refit and SEARCHed.
        """
        from .scalable import Family
        from dataclasses import replace
        NativeFrontierIntrospection.prefix_view(parent) # enforce supported scope
        if(parent.family!=probe.family or parent.task!=probe.task or parent.encoder.state()!=probe.encoder.state()
                or probe.params!=replace(parent.params,n_estimators=1)or len(probe.models)!=1):raise ValueError('Paired native probe context required')
        if parent.family=='bag':models=[probe.models[0],*parent.models[1:]]
        else:
            model=copy.copy(parent.models[0]);first=probe.models[0];K=model.n_classes if parent.task=='multiclass'else 1
            if model.base_score!=first.base_score:raise ValueError('Probe and parent initial responses differ')
            model.trees=first.trees[:K]+model.trees[K:];model.steps=first.steps[:K]+model.steps[K:];models=[model]
        return Family(parent.task,parent.genome,parent.params,parent.encoder,models,parent.family)
    def observe_screening(self,models,losses,classes,*,selected):
        """Retain genuine losing-family programs;never change the argmin.

        Only an explicitly attached observer writes packets. Ordinary fitting
        does not retain another ensemble or allocate a model copy.
        """
        if self.observer is None:return
        from .scalable import digest
        with self._timed():
            for family,model in sorted(models.items()):
                self.observer._publish(self.observer.root/('SCREEN-'+family+'-MODEL.json'),
                    dict(schema='NATIVE_SCREEN_PROGRAM_1',model=model.packet(),classes=copy.deepcopy(classes),
                        TRAIN=copy.deepcopy(model._comparison_context),stage='AFTER_SCREEN_BEFORE_NOMINATION',
                        SEARCH_loss=losses[family],selected=family==selected,fixture=self.observer.fixture))
            self.records.append(dict(stage='SCREENING_PROGRAMS_PRESERVED',selected=selected,
                programs={family:digest(model.packet())for family,model in models.items()},
                selection_changed=False,not_extra_parents=True))
    @staticmethod
    def _diagnostic_support(parent,rows,outputs):
        # These are the existing routing/projection workspace limits, not
        # learner limits. Check metadata before spending OOF training or
        # entering the superclass's more expensive routing diagnosis.
        trees=sum(len(member.trees)for member in parent.models)
        reason='BOUNDED_FRONTIER_DIAGNOSTIC_WORKSPACE'if(rows is not None and rows>4096)or trees>512 else'BOUNDED_CLASS_WORKSPACE'if outputs>16 else None
        return dict(available=reason is None,reason=reason,TRAIN_rows=rows,scalar_trees=trees,outputs=outputs,
            maximum_TRAIN_rows=4096,maximum_scalar_trees=512,maximum_outputs=16,
            scope='Existing native-frontier diagnosis workspace only;not a learner capacity or future-utility filter')
    def _unsupported_diagnosis(self,parent,support):
        if support['available']:return False
        self._scope_stop=support['reason'];self.unavailable(parent,support)
        return True
    def pending(self,parent,genes,parent_identity,seen,original):
        from dataclasses import asdict
        from .growth_program import GrowthProgram,validate_frontier
        from .scalable import digest
        try:validate_frontier(parent.genome,parent.params,parent.encoder.n_features if hasattr(parent.encoder,'n_features')else len(parent.encoder.columns))
        except ValueError as exc:
            self._scope_stop=str(exc);self.records.append(dict(stage='UNAVAILABLE',parent=parent_identity,reason=self._scope_stop,decision='KEEP_PARENT_STRUCTURAL_STAGE'));return []
        if parent.family not in('boost','bag')or len(parent.models)>16:
            self._scope_stop='UNSUPPORTED_NATIVE_FAMILY_OR_MEMBER_WORKSPACE';return []
        if self.requires_OOF():
            rows=self.train_identity.get('rows')if self._begun else None
            outputs=len(self.classes)if self._begun and parent.task=='multiclass'else 1
            if self._unsupported_diagnosis(parent,self._diagnostic_support(parent,rows,outputs)):return []
        if self.paired_selection and self._roles is not None:
            # No labels:constant FIT inputs admit no partition,even under a
            # bootstrap. This is deliberately not a zero greedy-gain filter;
            # nonconstant XOR/interactions must remain eligible.
            if not hasattr(self,'_constant_fit_inputs'):
                table=self._raw.take(self._roles['FIT']);constant=True
                for j in range(table.width):
                    values=iter(table.column(j));first=next(values)
                    if any(not(v==first or math.isnan(v)and math.isnan(first))for v in values):constant=False;break
                self._constant_fit_inputs=constant
            if self._constant_fit_inputs:
                self._scope_stop='PROVED_GROWTH_EQUIVALENCE_ON_CONSTANT_FIT_INPUTS'
                self.records.append(dict(stage='PRE_DIAGNOSIS_FUNCTIONAL_EXCLUSION',parent=parent_identity,choice='growth_program:frontier2/frontier3',equivalent_to='current_native_parent',
                    certificate=dict(status=self._scope_stop,labels_used=False,SEARCH_used=False,scope='Growth-only native Boost/Bag,same FIT/seed/params/leaf equations;no FIT feature distinction even under resampling. Not proof about other transformations or their future utility.')))
                return []
        for member in parent.models:
            bins=sum(member.backend.nominal_sizes.get(j,len(cuts)+2)+3 if j in getattr(member.backend,'nominal_sizes',{})else len(cuts)+2 for j,cuts in enumerate(member.binner.thresholds))
            if bins>8192:
                self._scope_stop='ROOT_BIN_INVENTORY_EXCEEDS_NATIVE_PLANNER_SCOPE';return []
        program=GrowthProgram.parse(parent.genome.growth_program)if parent.genome.growth_program else None
        if program is not None and program.kind.startswith('frontier')and program.root_selection!=self.root_selection:
            self._scope_stop='EXPLICIT_FRONTIER_ROOT_ALLOCATION_DIFFERS_FROM_PARENT';return []
        current=program.kind if program is not None else None
        kinds=('frontier3',)if current=='frontier2'else()if current=='frontier3'else('frontier2','frontier3')
        if self.paired_selection:kinds=tuple(k for k in('frontier2','frontier3')if k!=current)
        n=self.train_identity.get('rows')if self._begun else None
        sampled=parent.params.row_sample_count(n)if n is not None else None
        attainable=min(parent.params.max_leaves,sampled//parent.params.min_samples_leaf)if sampled is not None else parent.params.max_leaves
        if 'frontier3'in kinds and attainable<=3:
            kinds=tuple(kind for kind in kinds if kind!='frontier3')
            proof=dict(status='PROVED_FRONTIER2_FRONTIER3_REFIT_EQUIVALENCE',
                reason='Every legal tree has at most3leaves,so no3splitplan can ever be committed;both compilers choose the same plans with identical RNG consumption',
                max_leaves=parent.params.max_leaves,sampled_rows=sampled,min_samples_leaf=parent.params.min_samples_leaf,
                labels_used=False,SEARCH_used=False,scope='Same native inputs,seed,parameters and supported frontier profiles;not equivalence to the current greedy parent')
            self.records.append(dict(stage='PRE_DIAGNOSIS_FUNCTIONAL_EXCLUSION',parent=parent_identity,
                choice='growth_program:frontier3',equivalent_to='growth_program:frontier2',certificate=proof))
            if current=='frontier2':self._scope_stop='PROVED_NO_DISTINCT_FRONTIER3_WITH_CURRENT_SUPPORT_AND_CAPACITY'
        out=[]
        for kind in kinds:
            updates=dict(growth_policy='composed',growth_program=GrowthProgram(kind,root_selection=self.root_selection).instructions())
            child=parent.genome.mutate(**updates);identity=digest(child.to_dict())
            if self.paired_selection and identity in self._fully_tried:
                self.records.append(dict(stage='KNOWN_NATIVE_PROGRAM_EXCLUDED',program=identity,reason='Already trained with identical FIT,seed,parameters;accepted SEARCH risk only decreases'));continue
            if(parent_identity,identity)in seen:continue
            out.append(dict(gene='growth_policy',value='composed',choice='growth_program:'+kind,updates=updates,
                program=identity,active=True,inactive={},capacity_change=False,primitive='Existing atomic choose/install extended to current leaf frontier'))
        return out
    def validate_proposal(self,parent,candidate,selected):
        from .growth_program import GrowthProgram
        from .scalable import digest
        kind=GrowthProgram.parse(candidate.growth_program).kind
        return(kind in('frontier2','frontier3')and candidate==parent.genome.mutate(growth_policy='composed',growth_program=GrowthProgram(kind,root_selection=self.root_selection).instructions())
            and selected.get('choice')=='growth_program:'+kind and selected.get('program')==digest(candidate.to_dict()))
    def _measure_progressive_full(self,parent,baseline,child,item,role,res):
        from .scalable import digest,point_loss
        ids=self._roles[role];groups=[self.source_units[i]for i in ids];units=self._diag_groups[role]
        # These frozen programs are unchanged throughout this one measurement.
        # No persistent identity cache crosses a parent,role or fit boundary.
        parent_id=digest(parent.packet());baseline_id=parent_id if baseline is parent else digest(baseline.packet());child_id=digest(child.packet())
        predictions={};differences={};final=None
        for look in(0,1):
            take=set(units[:max(1,len(units)//2)]if look==0 else units)
            positions=[j for j,g in enumerate(groups)if g in take];fresh=[j for j in positions if j not in predictions]
            if fresh:
                table=self._raw.take([ids[j]for j in fresh]);a=baseline.probabilities(table,res);b=child.probabilities(table,res)
                self._diag_prediction_rows+=2*len(fresh)
                for j,x,y in zip(fresh,a,b):predictions[j]=(x,y)
                frozen=dict(stage='PROGRESSIVE_FULL_PREDICTIONS_FROZEN_BEFORE_LABELS',selection_rule=self.selection_rule,
                    parent=parent_id,profile_parent_used=baseline_id,child=child_id,role=role,look=look,
                    positions=fresh,predictions_sha256=digest([predictions[j]for j in fresh]),already_trained_full_program=True)
                self.records.append(frozen)
                if self.observer is not None:self.observer._publish(self.observer.root/(digest(frozen)+'-FULL-DIAG-PREDICTIONS.json'),dict(**frozen,predictions=[predictions[j]for j in fresh],fixture=self.observer.fixture))
                divergent=[j for j in fresh if predictions[j][0]!=predictions[j][1]]
                # Zero paired contribution follows algebraically from exact
                # prediction equality;no target or individual loss is invented.
                divergent_set=set(divergent)
                for j in fresh:
                    if j not in divergent_set:differences[j]=0.
                if divergent:
                    truth=[self._targets[ids[j]]for j in divergent];self._diag_labels_used.update(ids[j]for j in divergent)
                    pa=[predictions[j][0]for j in divergent];pb=[predictions[j][1]for j in divergent]
                    for j,x,y in zip(divergent,point_loss(parent.task,truth,pa),point_loss(parent.task,truth,pb)):differences[j]=x-y
            final=progressive_full_decision([differences[j]for j in positions],[groups[j]for j in positions],look=look)
            self.records.append(dict(stage='PAIRED_PREFIX_DECISION',selection_rule=self.selection_rule,
                parent=parent_id,profile_parent_used=baseline_id,child=child_id,role=role,look=look,
                rows=len(positions),units=len(take),labels_used_distinct=len(self._diag_labels_used),new_prediction_rows=2*len(fresh),
                decision=dict(final,order=[item['choice']]if final['try_SEARCH']else[]),
                exact_zero_contrasts=sum(differences[j]==0 for j in positions),denominator_includes_all_consulted_units=True))
            if not final['need_more']:break
        return final
    def _nominate_progressive_full(self,parent,pending,generation,probe,res):
        from .scalable import digest
        from .growth_program import execution_evidence,GrowthProgram
        baseline=self._initial_prefix_parent if self.ablate_P1 else parent;before=digest(baseline.packet());parent_id=digest(parent.packet())
        # No calibrated pre-fit full-refit predictor exists for this bank.
        # Exact eligibility proofs come first;the cheaper native plan breaks
        # an otherwise unidentified order. A noisy proxy cannot veto a child.
        ordered=sorted(pending,key=lambda x:(GrowthProgram.parse(x['updates']['growth_program']).splits,x['choice']))
        self.records.append(dict(stage='PROGRESSIVE_CHEAP_SCHEDULE',parent=parent_id,profile_parent_used=before,
            order=[x['choice']for x in ordered],new_probe_fits=0,criterion='Exact eligibility/equivalence,then native split count;unknown full benefit is not futility',predictive_ranking_qualified=False))
        with self._timed():
            for item in ordered:
                key=item['program'];pair=(parent_id,key)
                if pair in self._reviewed_full_pairs:continue
                if self._full_diag_slots>=self._full_try_limit:
                    self.nomination_stop_reason='FULL_DIAGNOSTIC_BUDGET_EXHAUSTED_NOT_CONVERGENCE';break
                if key not in self._prefix_probes:
                    if len(self._prefix_probes)>=self._full_try_limit:
                        self.nomination_stop_reason='FULL_TRAINING_BUDGET_EXHAUSTED_NOT_CONVERGENCE';break
                    child=probe(parent.genome.mutate(**item['updates']),parent.params)
                    self._prefix_probes[key]=child;self._full_native_ordinals[key]=len(self._prefix_probes)
                    actual=execution_evidence(child.models)
                    self.records.append(dict(stage='NATIVE_FULL_DIAGNOSTIC_CANDIDATE',program=key,model=digest(child.packet()),trees=actual,native_ordinal=self._full_native_ordinals[key],not_zero_fit=True,not_a_full_child=False))
                    if self.observer is not None:self.observer._publish(self.observer.root/('FULL-'+key+'-MODEL.json'),dict(stage='FIT_ONLY_FULL_CHILD_BEFORE_DIAG',model=child.packet(),trees=actual,parent=parent_id,fixture=self.observer.fixture))
                child=self._prefix_probes[key];role='DIAG'+str(self._full_diag_slots+1);self._full_diag_slots+=1
                decision=self._measure_progressive_full(parent,baseline,child,item,role,res);self._reviewed_full_pairs.add(pair)
                if digest(baseline.packet())!=before:raise ValueError('Diagnostic evaluation mutated accepted parent')
                if decision['diagnostic_futility']:
                    self.records.append(dict(stage='FULL_TRIAL_DIAGNOSTIC_FUTILITY',parent=parent_id,retained=parent_id,child=digest(child.packet()),native_ordinal=self._full_native_ordinals[key],role=role,reason=decision['reason'],SEARCH_evaluated=False,future_harm_not_proved=True))
                    self.nomination_stop_reason='NO_DIAGNOSTICALLY_PLAUSIBLE_FULL_CANDIDATE';continue
                self.nomination_stop_reason=decision['reason']
                self.records.append(dict(stage='NOMINATION',generation=generation,parent=parent_id,profile_parent_used=before,order=[item['choice']],strategy=self.strategy,selection_rule=self.selection_rule,reason=decision['reason'],expected_gain=decision['gain'],capacity_change=False,full_refit_utility_unqualified=False,future_utility_unqualified=True,native_ordinal=self._full_native_ordinals[key]))
                return(item['choice'],)
        self.records.append(dict(stage='NOMINATION',generation=generation,parent=parent_id,profile_parent_used=before,order=[],strategy=self.strategy,selection_rule=self.selection_rule,reason=getattr(self,'nomination_stop_reason','NO_UNTRIED_FULL_CANDIDATE'),expected_gain=None,capacity_change=False,full_refit_utility_unqualified=False,future_utility_unqualified=True))
        return()
    def nominate_native(self,parent,pending,legacy_order,generation,probe,res):
        if not self.paired_selection:return self.nominate(parent,pending,legacy_order,generation)
        from dataclasses import replace
        from .scalable import digest,point_loss
        if self.strategy=='blind':return self.nominate(parent,pending,legacy_order,generation)
        if self.selection=='paired_full'and self.allocation=='progressive':
            if self._roles is None:raise ValueError('Disjoint diagnostic roles required before full training')
            return self._nominate_progressive_full(parent,pending,generation,probe,res)
        if self._roles is None or generation not in(0,1):raise ValueError('Frozen diagnostic role for each attempt required')
        with self._timed():
            baseline=self._initial_prefix_parent if self.ablate_P1 else parent;before=digest(baseline.packet())
            full=self.selection=='paired_full'
            # Both modes charge genuine FIT-only native training. In full mode
            # acquire() retains the complete model; later DESCENDANT acquisition
            # must reuse that exact cache entry, not train it a second time.
            for item in pending:
                key=item['program']
                if key not in self._prefix_probes:
                    fitted=probe(parent.genome.mutate(**item['updates']),parent.params if full else replace(parent.params,n_estimators=1))
                    self._prefix_probes[key]=fitted
                    from .growth_program import execution_evidence
                    actual=execution_evidence(fitted.models)
                    self.records.append(dict(stage='NATIVE_FULL_DIAGNOSTIC_CANDIDATE'if full else'NATIVE_PREFIX_PROBE',program=key,model=digest(fitted.packet()),trees=actual,not_zero_fit=True,not_a_full_child=not full))
                    if self.observer is not None:self.observer._publish(self.observer.root/(('FULL-'if full else'PROBE-')+key+'-MODEL.json'),dict(stage='FIT_ONLY_FULL_CHILD_BEFORE_DIAG'if full else'FIT_ONLY_NATIVE_PREFIX_BEFORE_DIAG',model=fitted.packet(),trees=actual,parent=digest(parent.packet()),fixture=self.observer.fixture))
            role='DIAG'+str(generation+1);ids=self._roles[role];table=self._raw.take(ids);groups=[self.source_units[i]for i in ids]
            parent_pred=baseline.probabilities(table,res)
            child_pred={v['choice']:(self._prefix_probes[v['program']]if full else self.replacement_view(baseline,self._prefix_probes[v['program']])).probabilities(table,res)for v in pending}
            frozen=dict(stage='PREFIX_PREDICTIONS_FROZEN_BEFORE_DIAG_LOSS',parent=digest(parent.packet()),profile_parent_used=before,role=role,
                prediction_sha256=digest(dict(parent=parent_pred,children=child_pred)),candidate_programs=[v['program']for v in pending],same_final_proxy_capacity=True,
                affected_part='ActualcompleteFITtrainednativeprogram'if full else'FirstBoostround(allclasscolumns)orfirstBagmember;otheracceptedcomponentskept',untrained_replacement_proxy=not full,full_child_improvement_bound=False)
            if full:frozen.update(actual_full_child_predictions=True,selection_rule=self.selection_rule)
            self.records.append(frozen)
            if self.observer is not None:self.observer._publish(self.observer.root/(digest(frozen)+'-DIAG-PREDICTIONS.json'),dict(**frozen,parent_prediction=parent_pred,candidate_predictions=child_pred,fixture=self.observer.fixture))
            decision=None
            for look in(0,1):
                units=self._diag_groups[role];take=set(units[:max(1,len(units)//2)]if look==0 else units);positions=[j for j,g in enumerate(groups)if g in take]
                truth=[self._targets[ids[j]]for j in positions];self._diag_labels_used.update(ids[j]for j in positions)
                a=list(point_loss(parent.task,truth,[parent_pred[j]for j in positions]));b={name:list(point_loss(parent.task,truth,[v[j]for j in positions]))for name,v in child_pred.items()}
                decision=paired_prefix_decision(a,b,[groups[j]for j in positions],look=look)
                if full:decision['reason']=decision['reason'].replace('PREFIX','FULL')
                if look==0 and not decision['order']and any(
                        all(values[j]==parent_pred[j]for j in positions)and any(values[j]!=parent_pred[j]for j,g in enumerate(groups)if g not in take)
                        for values in child_pred.values()):
                    decision['need_more']=True;decision['reason']='UNSEEN_DIVERGENT_PREDICTIONS_REQUIRE_RESERVED_UNITS'
                self.records.append(dict(stage='PAIRED_PREFIX_DECISION',role=role,look=look,parent=digest(parent.packet()),profile_parent_used=before,
                    rows=len(positions),units=len(take),decision=copy.deepcopy(decision),labels_used_distinct=len(self._diag_labels_used)))
                if not decision['need_more']:break
            if digest(baseline.packet())!=before:raise ValueError('Diagnostic prefix mutated accepted parent')
            self.nomination_stop_reason=decision['reason']
            self.records.append(dict(stage='NOMINATION',generation=generation,parent=digest(parent.packet()),profile_parent_used=before,
                order=decision['order'],strategy=self.strategy,reason=decision['reason'],expected_gain=None,capacity_change=False,
                selection_rule=self.selection_rule,full_refit_utility_unqualified=not full,future_utility_unqualified=True))
            return tuple(decision['order'])
    def decision(self,parent,child,decision,reason,parent_risk,child_risk):
        super().decision(parent,child,decision,reason,parent_risk,child_risk)
        if self.paired_selection:
            from .scalable import digest
            self._fully_tried.add(digest(child.genome.to_dict()))
        if self.selection=='paired_full'and self.allocation=='progressive'and self.strategy!='blind':
            self.records.append(dict(stage='FULL_TRIAL_SEARCH_RESULT',parent=digest(parent.packet()),child=digest(child.packet()),retained=digest(child.packet())if decision=='ACCEPT'else digest(parent.packet()),decision=decision,reason=reason,native_ordinal=self._full_native_ordinals[digest(child.genome.to_dict())]))
    def release_training_state(self):
        super().release_training_state()
        if self.paired_selection:
            # The public fit's finally also runs after stops before freeze.
            # Keep counts/receipts,but release unused full children and P0.
            self._prefix_count_completed=max(getattr(self,'_prefix_count_completed',0),len(self._prefix_probes))
            self._prefix_probes.clear();self._initial_prefix_parent=None
        self.__dict__.pop('_raw',None);self.__dict__.pop('_targets',None)
    def diagnose(self,parent,oof,folds,pending,table,y,res):
        outputs=len(oof[0])if parent.task=='multiclass'and oof and isinstance(oof[0],(tuple,list))else 1
        if self._unsupported_diagnosis(parent,self._diagnostic_support(parent,len(table),outputs)):return
        from array import array
        from .config import AlgorithmGenome
        from .tree import HistogramTree
        from .growth_program import GrowthProgram,choose
        from .scalable import digest
        super().diagnose(parent,oof,folds,pending,table,y,res)
        with self._timed():
            identity=digest(parent.packet());entry=self.parents[identity];details=[];reason=None
            if table.width>64:reason='BOUNDED_FRONTIER_DIAGNOSTIC_WORKSPACE'
            if reason is None:
                res.reserve(len(table)*(table.width*40+outputs*96)+8192*256,'Native frontier residual and bounded histogram projection')
                encoded=parent.encoder.transform(table);rows=list(range(len(y)))
                for j,member in enumerate(parent.models):
                    bins=member.backend.bin(member.binner,encoded);sizes=[max(col,default=0)+1 for col in bins]
                    for c in range(outputs):
                        probability=[row[c]for row in oof]if outputs>1 else list(oof)
                        truth=[float(v==c)for v in y]if outputs>1 else list(y)
                        g=array('d',(p-t for p,t in zip(probability,truth)))
                        h=array('d',(1. if parent.task=='regression'else max(1e-6,p*(1-p))for p in probability))
                        r=array('d',(t-p for p,t in zip(probability,truth)));u=array('d',[0.]*len(y))
                        probe=HistogramTree(AlgorithmGenome(),parent.params,member.backend)
                        plans={};max_slots=max((GrowthProgram(choice['choice'].split(':',1)[1]).splits for choice in pending),default=1)
                        _,work=choose(probe,bins,rows,g,h,r,u,range(table.width),sizes,depth=0,split_slots=max_slots,
                            allow_nominal=True,check=res.check,plans_by_slots=plans,root_selection=self.root_selection,reserve=res.reserve)
                        greedy=plans[1]
                        for choice in pending:
                            kind=choice['choice'].split(':',1)[1];slots=GrowthProgram(kind).splits
                            plan=plans[slots]
                            gap=None if plan is None else plan.gain-(greedy.gain if greedy else 0.)
                            details.append(dict(choice=choice['choice'],member=j,output=c,greedy_gain=None if greedy is None else greedy.gain,
                                plan_gain=None if plan is None else plan.gain,gap=gap,splits=None if plan is None else plan.splits,
                                supported=plan is not None and plan.splits>1 and gap>parent.params.min_gain,work=work,
                                histogram_evaluation_shared_per_member_output=True,
                                binner_sha256=digest(member.binner.to_dict())))
            entry['profile']['native_frontier']=dict(reason=reason,projections=details,parent=identity,
                scope='Current parent bins plus genuine conditional OOF residual proxy;not actual child TRAIN gradients,whole-prefix OOF or future benefit',
                Bag_scope='Per-member binning;aggregate residual surrogate is not bootstrap-refit utility',expected_gain=None,predictive_qualification=False)
            self.records.append(dict(stage='PRE_NOMINATION_NATIVE_FRONTIER',parent=identity,evidence=copy.deepcopy(entry['profile']['native_frontier'])))
    def nominate(self,parent,pending,legacy_order,generation):
        import random
        from .scalable import digest
        identity=digest(parent.packet());used=next(iter(self.parents))if self.ablate_P1 and self.parents else identity
        profile=self.parents.get(used,{}).get('profile',{}).get('native_frontier',{});scores={}
        for row in profile.get('projections',[]):
            if row['supported']:scores[row['choice']]=max(scores.get(row['choice'],0.),row['gap'])
        if self.strategy=='eligible_order':
            # Used only after the separate exact capability certificate. No
            # residual proxy,full-child probe or claimed benefit ranking.
            order=[row['choice']for row in pending if row['active']]
        elif self.strategy=='blind':
            order=[row['choice']for row in pending if row['active']];random.Random(self.seed+104729*(generation+1)).shuffle(order)
        else:
            # Prefer the cheaper two-split grammar while it is supported. P1's
            # NEW residual projection determines whether frontier3 merits P2.
            order=[row['choice']for row in pending if row['active']and row['choice']in scores]
        self.records.append(dict(stage='NOMINATION',generation=generation,parent=identity,profile_parent_used=used,
            order=order,strategy=self.strategy,reason=('FIXED_EXISTING_PROGRAM_ORDER_NO_UTILITY_RANK'if self.strategy=='eligible_order'else'NATIVE_MULTI_STEP_RESIDUAL_PROJECTION')if order else'ABSTAIN_NO_MULTI_STEP_PROJECTION',
            expected_gain=None,capacity_change=False))
        return tuple(order)
    def exhaustion_reason(self,original):return self._scope_stop or'NO_UNTRIED_SUPPORTED_NATIVE_FRONTIER_RULE'
    def report(self):
        value=super().report()
        if self.paired_selection:value.update(conditional_OOF_only=False,OOF_requested=False,diagnostic_scope='Disjoint SOURCE diagnostic units,not OOF or future verification',
            selection_rule=self.selection_rule,prefix_gain_is_not_full_refit_gain=self.selection!='paired_full',
            actual_full_child_predictions=self.selection=='paired_full',future_utility_qualified=False)
        return value
    def receipt(self):
        result=super().receipt()
        if self.root_selection!='gain32':
            result['frontier_root_selection']=dict(id='FRONTIER_PARTITIONS_V1',root_selection=self.root_selection,
                maximum_unique_expansions=32,maximum_root_probes=64,qualified=False,
                scope='Exact call-local child-work reuse;distinct root programs retained;not future utility or standalone parity')
        result['native_frontier_execution']=[copy.deepcopy(row)for row in self.records
            if row['stage']in('NATIVE_FRONTIER_EXECUTED_BEFORE_SEARCH','PRE_DIAGNOSIS_FUNCTIONAL_EXCLUSION')]
        if self.paired_selection:
            result['conditional_OOF_only']=False
            result['paired_prefix_policy']=dict(id=self.selection_rule,qualified=False,
            role_freeze=[copy.deepcopy(r)for r in self.records if r['stage']=='PAIRED_PREFIX_ROLE_FREEZE'],
            decisions=[copy.deepcopy(r)for r in self.records if r['stage']=='PAIRED_PREFIX_DECISION'],diagnostic_labels_used_distinct=len(self._diag_labels_used),
            prefix_probes=0 if self.selection=='paired_full'else getattr(self,'_prefix_count_completed',len(self._prefix_probes)),OOF_requested=False,alpha_family=.05,working_interval_not_distribution_free=True,
            uncertainty_estimator='CLUSTER_ROW_MEAN_CR1_V2')
            if self.selection=='paired_full':
                result['paired_prefix_policy'].update(full_candidates=getattr(self,'_prefix_count_completed',len(self._prefix_probes)),actual_full_child_predictions=True,diagnostic_training_phase='DIAG_CANDIDATE')
                if self.allocation=='progressive':result['paired_prefix_policy'].update(allocation='progressive',full_candidate_limit=self._full_try_limit,
                    used_diagnostic_slots=self._full_diag_slots,prediction_rows=self._diag_prediction_rows,
                    uncertainty_is_not_a_veto=True,partial_probe_fits=0,source_download_savings_claimed=False)
        return result
    def candidate(self,parent,child):
        result=super().candidate(parent,child)
        from .growth_program import execution_evidence
        from .scalable import digest
        with self._timed():
            if self.paired_selection and self.strategy!='blind':
                fitted=self._prefix_probes.get(digest(child.genome.to_dict()))
                expected=child if self.selection=='paired_full'else self.prefix_view(child)
                if fitted is None or digest(expected.packet())!=digest(fitted.packet()):raise ValueError('Native diagnostic program differs from actual child')
            actual=execution_evidence(child.models);identity=digest(child.packet());snapshot=None
            if self.observer is not None:
                snapshot=self.observer._publish(self.observer.root/(identity+'-ATOMIC-EXECUTION.json'),
                    dict(stage='BEFORE_SEARCH',parent=digest(parent.packet()),child=identity,trees=actual,fixture=self.observer.fixture))
            self.records.append(dict(stage='NATIVE_FRONTIER_EXECUTED_BEFORE_SEARCH',parent=digest(parent.packet()),child=identity,
                trees=copy.deepcopy(actual),snapshot_sha256=snapshot,not_a_predictive_benefit_claim=True))
        return result


class CompleteProcedureIntrospection(MutationIntrospection):
    """Bounded opt-in review of complete procedures, not a learned forecaster.

    Local candidate programmes are frozen before their own numerical trials.
    Nomination happens after these previews, so this is a distinct experimental
    protocol, not the qualified single-freeze procedure. Historical SEARCH
    still decides whether a nominated TRAIN child is accepted.
    """
    bank_scope='Experimental complete-procedure nomination over the existing ordinary structural grammar'
    no_OOF_reason='TRAIN_TYPED_PROPOSAL_NO_OOF'

    def __init__(self,*,source_units,independent_units=False,strategy='guided',
                 max_preview_components=22,candidate_observer=None):
        if strategy not in ('guided','blind') or type(independent_units)is not bool:
            raise ValueError('Explicit complete-procedure strategy and unit assumption required')
        if type(max_preview_components)is not int or not 0<=max_preview_components<=22:
            raise ValueError('Finite physical preview-component budget in [0,22] required')
        if not source_units or any(type(x)is not str or not x for x in source_units):
            raise ValueError('Original SOURCE group identifiers required')
        super().__init__(nomination='active_first',candidate_observer=candidate_observer)
        self.source_units=tuple(source_units);self.independent_units=independent_units;self.strategy=strategy
        self.max_preview_components=max_preview_components;self._spent_components=0;self._slots=0
        self._completed={};self._expected_final={};self._children={};self._roles=None

    def fresh_session(self):
        return type(self)(source_units=self.source_units,independent_units=self.independent_units,
            strategy=self.strategy,max_preview_components=self.max_preview_components,candidate_observer=self.observer)

    def requires_OOF(self):return False

    def attempt_limit(self,original,requested):return min(original,requested,2)

    def validate_completion_settings(self,*,use_optuna,refit_full,trials,capacity,guard,plan):
        if (not use_optuna or not refit_full or trials!=2 or not guard
                or not capacity or capacity.get('n_estimators')!=2
                or plan['numeric_capacity']['maximum_estimators']!=2):
            raise ValueError('Terminal review requires explicit two-tree,two-trial,SOURCE-guarded completion')

    def partition_training(self,raw,targets,seed,res,*,use_optuna,refit_full,parent_policy,parameters):
        from .scalable import digest
        if (parent_policy is not None or not self.independent_units or len(self.source_units)!=len(raw)
                or parameters.n_estimators!=2 or not use_optuna or not refit_full
                or len(raw)>4096 or raw.width>64):
            raise ValueError('Bounded independent-unit single-parent complete-procedure scope required')
        roles=NativeFrontierIntrospection.role_roster(self.source_units,seed)
        if targets.typecode!='d' and set(targets[i]for i in roles['FIT'])!=set(targets):
            raise ValueError('FIT must contain all declared classes before any learning')
        self._roles=roles;self._raw=raw;self._targets=targets;self._session_consumed=True
        self.records.append(dict(stage='COMPLETE_PROCEDURE_ROLE_FREEZE',
            roles={k:dict(rows=len(v),units=len({self.source_units[i]for i in v}),indices_sha256=digest(v))for k,v in roles.items()},
            fitting='FIT;numeric selection uses SEARCH;both full refits use FIT+SEARCH only',
            diagnostics='DIAG1/DIAG2 excluded from learned preprocessing,training,SEARCH and refit',
            class_schema='All classes must already occur in FIT;no new class learned from diagnostic labels',
            independent_units_declared_not_proved=True,qualified=False))
        res.reserve(len(raw)*112,'Terminal-review source roles and bounded diagnostic labels')
        return roles['FIT'],roles['SEARCH']

    def terminal_source(self,raw,targets,res):
        from array import array
        if self._roles is None or raw is not self._raw or targets is not self._targets:
            raise ValueError('Terminal source must be the current sealed SOURCE partition')
        ids=sorted(self._roles['FIT']+self._roles['SEARCH'])
        return raw.take(ids),array(targets.typecode,(targets[i]for i in ids))

    def _complete(self,baseline,callback):
        from .scalable import digest
        identity=digest(baseline.packet())
        if identity in self._completed:
            self.records.append(dict(stage='COMPLETE_PROCEDURE_EXACT_REUSE',baseline=identity,
                terminal=self._expected_final[identity],new_training=0,avoided_duration=None))
            return self._completed[identity]
        if len(self._completed)>=3:raise ValueError('Terminal completion count exceeds the frozen three-program bound')
        result=callback(baseline);terminal=result['model']
        if (terminal.task,terminal.family,terminal.genome)!=(baseline.task,baseline.family,baseline.genome):
            raise ValueError('A completion cannot replace its frozen structural programme')
        self._spent_components+=result['new_components']
        if self._spent_components>self.max_preview_components:raise ValueError('Preview physical budget exceeded')
        self._completed[identity]=result;self._expected_final[identity]=digest(terminal.packet())
        row=dict(stage='COMPLETE_PROCEDURE_TRAINED',baseline=identity,terminal=self._expected_final[identity],
            programme=digest(baseline.genome.to_dict()),parameters=copy.deepcopy(terminal.packet()['params']),
            new_components=result['new_components'],new_trees=result['new_trees'],trial_proposals=result['trial_proposals'],
            not_a_predictive_qualification=True)
        self.records.append(row)
        if self.observer is not None:self.observer._publish(self.observer.root/('TERMINAL-'+identity+'.json'),
            dict(**row,model=terminal.packet(),fixture=self.observer.fixture))
        return result

    def _measure(self,parent,child,role,res):
        from .scalable import digest,point_loss
        ids=self._roles[role];groups=[self.source_units[i]for i in ids]
        units=tuple(dict.fromkeys(groups));predictions={};differences={};final=None
        for look in (0,1):
            take=set(units[:max(1,len(units)//2)]if look==0 else units)
            positions=[j for j,g in enumerate(groups)if g in take]
            fresh=[j for j in positions if j not in predictions]
            if fresh:
                table=self._raw.take([ids[j]for j in fresh])
                a=parent.probabilities(table,res);b=child.probabilities(table,res)
                if len(a)!=len(fresh)or len(b)!=len(fresh):raise ValueError('Aligned complete-procedure predictions required')
                for j,x,y in zip(fresh,a,b):predictions[j]=(x,y)
                row=dict(stage='COMPLETE_PROCEDURE_PREDICTIONS_FROZEN',role=role,look=look,
                    parent=digest(parent.packet()),child=digest(child.packet()),positions=fresh,
                    predictions_sha256=digest([predictions[j]for j in fresh]),before_diagnostic_losses=True)
                self.records.append(row)
                if self.observer is not None:self.observer._publish(self.observer.root/(digest(row)+'-TERMINAL-PREDICTIONS.json'),
                    dict(**row,predictions=[predictions[j]for j in fresh],fixture=self.observer.fixture))
                different=[j for j in fresh if predictions[j][0]!=predictions[j][1]]
                for j in fresh:
                    if j not in different:differences[j]=0.
                if different:
                    labels=[self._targets[ids[j]]for j in different]
                    a=point_loss(parent.task,labels,[predictions[j][0]for j in different])
                    b=point_loss(child.task,labels,[predictions[j][1]for j in different])
                    for j,x,y in zip(different,a,b):differences[j]=x-y
            final=progressive_full_decision([differences[j]for j in positions],[groups[j]for j in positions],look=look)
            self.records.append(dict(stage='COMPLETE_PROCEDURE_DECISION',role=role,look=look,
                decision=copy.deepcopy(final),target='Parent complete pipeline loss minus child complete pipeline loss',
                uncertainty='Working SOURCE group interval;not final confirmation or calibrated future-risk probability'))
            if not final['need_more']:break
        return final

    def nominate_complete_procedure(self,parent,pending,legacy_order,generation,probe,complete,res):
        from .scalable import digest, _paired_training_context
        if self.strategy=='blind':return tuple(legacy_order)
        active={v['gene']:v for v in pending if v['active']}
        before=digest(parent.packet());order=[];estimate=None
        reviewed_child=terminal_parent=terminal_child=None
        reason='NO_ACTIVE_ORDINARY_TRANSFORMATION'
        with self._timed():
            for gene in legacy_order:
                if gene not in active:continue
                if self._slots>=2:
                    reason='UNKNOWN_TERMINAL_BENEFIT_DIAGNOSTIC_BUDGET_EXHAUSTED';break
                item=active[gene];updates={gene:('OBJECTIVE_GAIN','BALANCE','MUL')if gene=='split_program'else'depthwise'}
                if gene=='growth_policy'and parent.genome.growth_program:updates['growth_program']=()
                genome=parent.genome.mutate(**updates)
                if digest(genome.to_dict())!=item['program']:raise ValueError('Pending executable programme changed')
                members=1 if parent.family=='boost'else parent.params.n_estimators
                needed=members+3*members*(1+(before not in self._completed))
                if self._spent_components+needed>self.max_preview_components:
                    reason='UNKNOWN_TERMINAL_BENEFIT_INSUFFICIENT_COMPLETION_BUDGET';break
                acquired=probe(genome,parent.params);child=acquired['model']
                if type(acquired['new_components'])is not int or not 0<=acquired['new_components']<=members:
                    raise ValueError('Measured child acquisition components required;cache hits are not new fits')
                self._spent_components+=acquired['new_components']
                if child.genome!=genome or child.params!=parent.params or not _paired_training_context(parent,child):
                    raise ValueError('Current-parent TRAIN child must use the exact paired training context')
                reviewed_child=digest(child.packet());self._children[(before,item['program'])]=reviewed_child
                a=self._complete(parent,complete)['model'];b=self._complete(child,complete)['model']
                terminal_parent=digest(a.packet());terminal_child=digest(b.packet())
                role='DIAG'+str(self._slots+1);self._slots+=1
                estimate=self._measure(a,b,role,res)
                reason='COMPLETE_PROCEDURE_'+estimate['reason']
                self.records.append(dict(stage='COMPLETE_PROCEDURE_REVIEW',parent=before,reviewed_child=reviewed_child,
                    terminal_parent=terminal_parent,terminal_child=terminal_child,role=role,gene=gene,
                    estimate=copy.deepcopy(estimate),action='TRY_HISTORICAL_SEARCH'if estimate['try_SEARCH']else'CONTINUE_WITHIN_REMAINING_BUDGET'))
                if estimate['try_SEARCH']:
                    order=[gene];break
                # Futility of this child is not futility of the other operator.
                # Reuse the current parent's completion and inspect another
                # genuine candidate only if its predeclared quota remains.
        self.nomination_stop_reason=reason+'_NOT_CONVERGENCE'
        self.records.append(dict(stage='NOMINATION',generation=generation,parent=before,profile_parent_used=before,
            policy='COMPLETE_PROCEDURE_REVIEW_1',order=order,reason=reason,
            estimate=copy.deepcopy(estimate),historical_SEARCH_unchanged=True,
            reviewed_child=reviewed_child,terminal_parent=terminal_parent,terminal_child=terminal_child,
            target='Own numerical selection and SOURCE refit/guard on both programmes',
            action='TRY_HISTORICAL_SEARCH'if order else'KEEP_PARENT_THIS_BUDGET',ranking_claim=False,predictively_qualified=False))
        return tuple(order)

    def candidate(self,parent,child):
        from .scalable import digest
        if self.strategy=='guided'and self._children.get((digest(parent.packet()),digest(child.genome.to_dict())))!=digest(child.packet()):
            raise ValueError('SEARCH child differs from the reviewed TRAIN child')
        return super().candidate(parent,child)

    def validate_final_completion(self,baseline,final):
        from .scalable import digest
        expected=self._expected_final.get(digest(baseline.packet()))
        if expected is not None and digest(final.packet())!=expected:
            raise ValueError('Actual final pipeline differs from its exact predecision completion')

    def requires_terminal_reuse(self,baseline):
        from .scalable import digest
        return digest(baseline.packet())in self._expected_final

    def release_training_state(self):
        super().release_training_state()
        for key in ('_raw','_targets'):self.__dict__.pop(key,None)
        self._completed.clear()

    def report(self):
        result=super().report()
        result.update(conditional_OOF_only=False,selection_uses_SEARCH_labels=True,
            target='Complete pipelines on disjoint SOURCE diagnostic groups',
            numerical_selection_uses_internal_SEARCH=True,whole_procedure_external_confirmation=False)
        return result

    def receipt(self):
        result=super().receipt();result['conditional_OOF_only']=False
        result['numerical_selection_uses_internal_SEARCH']=True
        result['complete_procedure_policy']=dict(id='COMPLETE_PROCEDURE_REVIEW_1',qualified=False,
            strategy=self.strategy,OOF_requested=False,max_preview_components=self.max_preview_components,
            reserved_child_components_included=True,spent_preview_components=self._spent_components,
            used_diagnostic_slots=self._slots,completion_limit=3,attempt_limit=2,
            role_freeze=[copy.deepcopy(r)for r in self.records if r['stage']=='COMPLETE_PROCEDURE_ROLE_FREEZE'],
            decisions=[copy.deepcopy(r)for r in self.records if r['stage']=='COMPLETE_PROCEDURE_DECISION'],
            completed=[copy.deepcopy(r)for r in self.records if r['stage']=='COMPLETE_PROCEDURE_TRAINED'],
            global_freeze_after_local_preview_tuning=True,whole_policy_export_qualified=False,
            uncertainty_estimator='CLUSTER_ROW_MEAN_CR1_V2',future_utility_qualified=False)
        return result


def configure_complete_procedure_review(model,*,source_units,independent_units=False,strategy='guided',max_preview_components=22,candidate_observer=None):
    """Explicit current-source opt-in,also for a future fit of a loaded model.

    Existing fitted weights/decisions are unchanged until the next fit. This
    never restores raw SOURCE buffers or resumes an old scientific grant.
    """
    from .scalable import _Scalable
    if not isinstance(model,_Scalable):raise TypeError('Native facade required')
    model._research_introspection=CompleteProcedureIntrospection(source_units=source_units,
        independent_units=independent_units,strategy=strategy,max_preview_components=max_preview_components,
        candidate_observer=candidate_observer)
    return model


def enable_experimental_introspection(model,adapter):
    if not isinstance(adapter,MutationIntrospection):raise TypeError("Explicit private research adapter required")
    if hasattr(model,"model_"):raise PermissionError("Attach before fit; do not rewrite a fitted historical decision")
    model._research_introspection=adapter
    return model


def validate_receipt(value):
    if type(value) is not dict or value.get("schema")!=SCHEMA:raise ValueError("Versioned experimental introspection receipt required")
    if value.get("policy") not in ("shadow","active_first") or value.get("status")!="EXPERIMENTAL_NOT_PREDICTIVELY_QUALIFIED":raise ValueError("Unqualified policy cannot be relabelled as promoted")
    root_policy=value.get('frontier_root_selection')
    if root_policy is not None:
        if(type(root_policy)is not dict or set(root_policy)!={'id','root_selection','maximum_unique_expansions','maximum_root_probes','qualified','scope'}
                or root_policy['id']!='FRONTIER_PARTITIONS_V1'or root_policy['root_selection']!='partitions32'
                or type(root_policy['maximum_unique_expansions'])is not int or root_policy['maximum_unique_expansions']!=32
                or type(root_policy['maximum_root_probes'])is not int or root_policy['maximum_root_probes']!=64
                or root_policy['qualified']is not False or type(root_policy['scope'])is not str or not root_policy['scope']):
            raise ValueError('Explicit unqualified partition-frontier contract required')
    paired=value.get('paired_prefix_policy')
    terminal=value.get('complete_procedure_policy')
    if terminal is not None:
        if (paired is not None or type(terminal)is not dict or terminal.get('id')!='COMPLETE_PROCEDURE_REVIEW_1'
                or terminal.get('qualified')is not False or terminal.get('OOF_requested')is not False
                or terminal.get('strategy')not in ('guided','blind')
                or type(terminal.get('max_preview_components'))is not int or not 0<=terminal['max_preview_components']<=22
                or type(terminal.get('spent_preview_components'))is not int or not 0<=terminal['spent_preview_components']<=terminal['max_preview_components']
                or terminal.get('completion_limit')!=3 or terminal.get('attempt_limit')!=2
                or terminal.get('global_freeze_after_local_preview_tuning')is not True
                or terminal.get('whole_policy_export_qualified')is not False or terminal.get('future_utility_qualified')is not False
                or terminal.get('uncertainty_estimator')!='CLUSTER_ROW_MEAN_CR1_V2'
                or value.get('conditional_OOF_only')is not False
                or type(terminal.get('role_freeze'))is not list or len(terminal['role_freeze'])!=1
                or type(terminal.get('completed'))is not list or len(terminal['completed'])>3
                or type(terminal.get('decisions'))is not list or len(terminal['decisions'])>4
                or type(terminal.get('used_diagnostic_slots'))is not int or not 0<=terminal['used_diagnostic_slots']<=2):
            raise ValueError('Bounded unqualified complete-procedure review contract required')
    if paired is None:
        if terminal is None and value.get('conditional_OOF_only')is not True:raise ValueError('Preserve conditional OOF scope')
    elif(type(paired)is not dict or paired.get('id')not in('PAIRED_NATIVE_PREFIX_1','PAIRED_NATIVE_FULL_1','PAIRED_NATIVE_FULL_PROGRESSIVE_1','PAIRED_NATIVE_PREFIX_2','PAIRED_NATIVE_FULL_2','PAIRED_NATIVE_FULL_PROGRESSIVE_2')or paired.get('qualified')is not False
            or paired.get('OOF_requested')is not False or paired.get('alpha_family')!=.05 or paired.get('working_interval_not_distribution_free')is not True
            or value.get('conditional_OOF_only')is not False or type(paired.get('decisions'))is not list or len(paired['decisions'])>4
            or type(paired.get('role_freeze'))is not list or len(paired['role_freeze'])!=1
            or type(paired.get('prefix_probes'))is not int or not 0<=paired['prefix_probes']<=2
            or type(paired.get('diagnostic_labels_used_distinct'))is not int or not 0<=paired['diagnostic_labels_used_distinct']<=4096):raise ValueError('Scoped unqualified paired-prefix evidence required')
    if paired is not None and paired['id'].endswith('_2')and paired.get('uncertainty_estimator')!='CLUSTER_ROW_MEAN_CR1_V2':raise ValueError('Versioned row-mean cluster uncertainty required')
    if paired is not None and paired['id']in('PAIRED_NATIVE_FULL_1','PAIRED_NATIVE_FULL_PROGRESSIVE_1','PAIRED_NATIVE_FULL_2','PAIRED_NATIVE_FULL_PROGRESSIVE_2')and(paired['prefix_probes']!=0
            or type(paired.get('full_candidates'))is not int or not 0<=paired['full_candidates']<=2
            or paired.get('actual_full_child_predictions')is not True or paired.get('diagnostic_training_phase')!='DIAG_CANDIDATE'):
        raise ValueError('Actual full diagnostic candidates must be explicitly charged and bounded')
    if paired is not None and paired['id']in('PAIRED_NATIVE_FULL_PROGRESSIVE_1','PAIRED_NATIVE_FULL_PROGRESSIVE_2')and(paired.get('allocation')!='progressive'
            or type(paired.get('full_candidate_limit'))is not int or not 0<=paired['full_candidate_limit']<=2
            or not 0<=paired['full_candidates']<=paired['full_candidate_limit']
            or type(paired.get('used_diagnostic_slots'))is not int or not 0<=paired['used_diagnostic_slots']<=paired['full_candidate_limit']
            or type(paired.get('prediction_rows'))is not int or not 0<=paired['prediction_rows']<=8192
            or paired.get('uncertainty_is_not_a_veto')is not True or paired.get('partial_probe_fits')!=0
            or paired.get('source_download_savings_claimed')is not False):
        raise ValueError('Bounded progressive full-candidate allocation evidence required')
    if value.get('repeat_discovery_on_load')is not False:raise ValueError('Frozen search must not resume on load')
    if type(value.get("parent_diagnostics")) is not list or type(value.get("nominations")) is not list:raise ValueError("Typed diagnostic metadata")
    if type(value.get("fixture_only")) is not bool:raise ValueError("Explicit software-fixture status")
    selected=value.get("selected_temporary_branch")
    if selected is not None:
        if (type(selected) is not dict or set(selected)!={"family","parent_sha256"} or selected["family"] not in ("boost","bag")
                or type(selected["parent_sha256"]) is not str or len(selected["parent_sha256"])!=64
                or any(c not in "0123456789abcdef" for c in selected["parent_sha256"])):
            raise ValueError("Exact selected temporary diagnostic branch required")
    mechanism=value.get('mechanism_policy')
    if mechanism is not None:
        if (type(mechanism) is not dict or mechanism.get('bank')!='PRIVATE_EXISTING_LOOKAHEAD_BANK_1'
                or mechanism.get('strategy') not in ('guided','blind','static_expanded','fixed_order')
                or type(mechanism.get('ablate_P1')) is not bool
                or type(mechanism.get('accepted_depth')) is not int or not 0<=mechanism['accepted_depth']<=2
                or mechanism.get('utility_forecast_qualified') is not False):raise ValueError('Preserve experimental mechanism scope')
        if mechanism.get('strategy')=='fixed_order':
            if mechanism.get('fixed_order')!=['growth_policy:lookahead','split_program:objective_balance','growth_policy:depthwise']or mechanism.get('OOF_requested')is not False:
                raise ValueError('Exact diagnosis-free fixed order required')
        block=mechanism.get('block_policy')
        if block is not None:
            if (type(block)is not dict or set(block)!={'id','fold_policy','target_policy','dependence','interpretation','predictive_qualification'}
                    or block.get('id')!='PRIVATE_BLOCK_CONDITIONAL_FRONTIER_1'
                    or block.get('fold_policy')!='X_ONLY_COLLECTION_CODE_TWO_FOLDS_1'
                    or block.get('target_policy')!='PRIVATE_WITHIN_BLOCK_TARGET_CONTRAST_1'
                    or block.get('predictive_qualification')is not False
                    or any(type(block.get(k))is not str or not block[k]for k in ('dependence','interpretation'))):
                raise ValueError('Explicit unqualified collection-block hypothesis required')
        target=mechanism.get('target_policy')
        if target is not None:
            if (type(target)is not dict or set(target)!={'id','alpha','permutations','seed','certificates','utility_forecast_qualified','witnesses'}
                    or target.get('id') not in ('PRIVATE_X_ONLY_TARGET_CONTRAST_1','PRIVATE_WITHIN_BLOCK_TARGET_CONTRAST_1')
                    or target.get('alpha')!=.05 or target.get('permutations')!=199 or target.get('seed')!=2026112008
                    or type(target.get('certificates'))is not int or not 0<=target['certificates']<=8
                    or target.get('utility_forecast_qualified')is not False
                    or type(target.get('witnesses'))is not list or len(target['witnesses'])>8):
                raise ValueError('Frozen conditional target policy;not predictive qualification')
            if target.get('id')=='PRIVATE_WITHIN_BLOCK_TARGET_CONTRAST_1':
                block=mechanism.get('block_policy',{})
                if (block.get('id')!='PRIVATE_BLOCK_CONDITIONAL_FRONTIER_1'
                        or block.get('fold_policy')!='X_ONLY_COLLECTION_CODE_TWO_FOLDS_1'
                        or block.get('target_policy')!=target['id'] or block.get('predictive_qualification')is not False):
                    raise ValueError('Explicit unqualified within-block target/OOF policy required')
        frontier=mechanism.get('frontier_policy')
        if frontier is not None:
            if (type(frontier)is not dict or set(frontier)!={'id','predictive_qualification','no_new_labels','proof_exclusions','witnesses'}
                    or frontier.get('id')!='PRIVATE_CURRENT_PARENT_LOCAL_FRONTIER_1'or frontier.get('predictive_qualification')is not False
                    or frontier.get('no_new_labels')is not True or type(frontier.get('proof_exclusions'))is not list or type(frontier.get('witnesses'))is not list):
                raise ValueError('Unqualified local-frontier nomination metadata required')
        bag=mechanism.get('bag_policy')
        if bag is not None:
            if (type(bag)is not dict or set(bag)!={'id','alpha','independent_groups_assumed','fixed_program_bank_before_labels','preregistered_parameters_sha256','max_programs','predictive_qualification','default','member_prediction_capture','witnesses'}
                    or bag.get('id')!='PRIVATE_BAG_MEMBER_FRONTIER_1'or bag.get('alpha')!=.05
                    or type(bag.get('independent_groups_assumed'))is not bool
                    or type(bag.get('fixed_program_bank_before_labels'))is not bool or bag.get('max_programs')!=6
                    or bag.get('predictive_qualification')is not False or bag.get('default')is not False
                    or type(bag.get('member_prediction_capture'))is not dict
                    or type(bag.get('witnesses'))is not list or len(bag['witnesses'])>3):
                raise ValueError('Scoped opt-in Bag hypothesis;not a qualified utility policy')
    return True
