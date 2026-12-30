"""Explicit native-family contracts;capability is separate from qualification."""
from dataclasses import asdict


AUTO_ASSEMBLY='NATIVE_APPLICABILITY_ASSEMBLY_1'


def numeric_receipt_capacity(*,sequence,trials,refit,guard,baseline_estimators,minimum_estimators,resource_maximum,automatic_time=False,allow_fewer_trials=False):
    """Bound automatic Bag proposals by their actual remaining metadata quota.

    Every proposed Bag member owns START and COMPLETE receipts. Reserve all
    admitted trials, the largest possible selected refit and the completion
    events. Automatic counts can shrink before proposing a trial. No target,
    SEARCH value or parameter dictionary is consulted here.
    """
    from time import perf_counter,process_time
    from .scalable_receipts import MAX_OPERATION_EVENTS,RECOVERY_EVENT_HEADROOM
    start=perf_counter(),process_time()
    values=(sequence,trials,baseline_estimators,minimum_estimators,resource_maximum)
    if (any(type(value)is not int for value in values)or sequence<0 or trials<1
            or min(baseline_estimators,minimum_estimators,resource_maximum)<1
            or any(type(flag)is not bool for flag in (refit,guard,automatic_time,allow_fewer_trials))):
        raise ValueError('Typed receipt sequence,positive numerical domain and explicit refit/guard required')
    requested_trials = trials
    r = int(refit)
    final_events=dict(NUMERIC_BASELINE=1,NUMERIC_SELECTION=1,BIN_PREPARATION_CACHE=1,FINAL_MODEL=1,
        REFIT_COMPARISON=int(refit and guard))
    if automatic_time:
        # Forecasts can extend the deadline before the first proposal and
        # after each proposal with remaining trial or refit work.
        final_events['AUTOMATIC_FINALIZATION_TIME'] = r
    usable = MAX_OPERATION_EVENTS - RECOVERY_EVENT_HEADROOM - sequence
    available_before_trials = usable - sum(final_events.values())
    finalization_fits = available_before_trials >= 2*r*baseline_estimators
    if allow_fewer_trials:
        available_at_minimum = available_before_trials - 2*r*max(baseline_estimators, minimum_estimators)
        per_trial = 2*minimum_estimators + 2 + int(automatic_time)
        trials = max(0, min(trials, available_at_minimum // per_trial)) if resource_maximum >= minimum_estimators else 0
    final_events.update(OPTUNA_ASK=trials, OPTUNA_COMPLETE=trials)
    if automatic_time:
        final_events['AUTOMATIC_FINALIZATION_TIME'] += trials
    fixed = sum(final_events.values())
    available = usable - fixed
    # Solve 2*T*M + 2*R*max(N0,M) <= available exactly, including N0>M.
    receipt_maximum = min(available//(2*(trials+r)), (available-2*r*baseline_estimators)//(2*trials)) if trials else 0
    maximum=min(resource_maximum,receipt_maximum)
    feasible=maximum>=minimum_estimators
    if feasible:
        reason = 'AUTOMATIC_DOMAIN_INTERSECTION' if trials == requested_trials else 'REDUCED_AUTOMATIC_TRIALS_FOR_COMPLETION_HEADROOM'
    elif not trials and finalization_fits:
        reason = 'NO_AUTOMATIC_TRIAL_FITS_WITH_COMPLETION_HEADROOM'
    else:
        reason = 'NO_AUTOMATIC_NUMERIC_DOMAIN_WITH_COMPLETION_HEADROOM'
    meta=dict(schema='AUTOMATIC_BAG_NUMERIC_RECEIPT_CAPACITY_1',
        origin='POST_FREEZE_ACTUAL_LEDGER;UNQUALIFIED_AUTOMATIC_CANDIDATE',
        sequence_at_planning=sequence,event_limit=MAX_OPERATION_EVENTS,
        recovery_event_headroom=RECOVERY_EVENT_HEADROOM,trials=trials,requested_trials=requested_trials,
        finalization_fits=finalization_fits,refit=refit,
        refit_guard=guard,baseline_estimators=baseline_estimators,
        minimum_estimators=minimum_estimators,fixed_completion_events=final_events,
        fixed_event_count=fixed,available_member_events=available,
        M_resource=resource_maximum,M_receipts=receipt_maximum,M_effective=maximum,
        domain_nonempty=feasible,score_or_target_values_used=False,
        explicit_parameters_clamped=False,resource_plan_mutated=False,
        physical_cost_assumption='All proposed members and possible selected refit;cache reuse can only reduce cost',
        reason=reason,
        wall_CPU_s=[perf_counter()-start[0],process_time()-start[1]])
    return maximum,meta


def _automatic_probe(task, genome, params, backend, columns, rows, features, sizes, resources):
    """Use ordered binned accumulation only inside one bounded binary diagnosis."""
    import os
    import sys
    from .scalable_backend import Column, Hist, ScalableBackend
    from .scalable_data import Resources
    from .tree import HistogramTree

    def scalar():
        return HistogramTree(genome, params, backend), resources.reserve

    windows = False
    if sys.platform == 'win32' and sys.version_info[:3] == (3, 12, 10):
        from sysconfig import get_platform
        windows = get_platform() == 'win-amd64' and sys.maxsize == (1 << 63) - 1
    if (task != 'binary' or sys.implementation.name != 'cpython'
            or (not windows and (sys.platform != 'linux' or sys.version_info[:3] != (3, 13, 18)
                                 or os.uname().machine != 'x86_64'))
            or type(backend) is not ScalableBackend or type(resources) is not Resources
            or resources.external is not None or type(rows) is not list
            or not 512 <= len(rows) <= 4096
            or len(rows) * len(features) < 4096
            or any(type(columns[f]) is not Column or columns[f].typecode not in 'BHI' for f in features)
            or (windows and any(columns[f].nominal for f in features))):
        return scalar()

    from importlib.metadata import PackageNotFoundError, version

    try:
        if version('numpy') != '2.5.4':
            return scalar()
        import numpy as np
    except (ImportError, PackageNotFoundError):
        return scalar()
    if np.__version__ != '2.5.4':
        return scalar()

    from array import array

    # One child is processed at a time. Include the index and statistic
    # gathers, transient bin/count arrays, all output histograms and objects.
    scratch_bytes = (112 * len(rows) + 128 * sum(sizes[f] for f in features)
                     + 4096 * len(features) + 256 * 1024)

    class DiagnosticTree(HistogramTree):
        ordered_children = False

        def reserve_histograms(self, estimate, description):
            augmented = estimate + scratch_bytes
            use_ordered = augmented <= resources.bytes_limit
            resources.reserve(augmented if use_ordered else estimate, description)
            self.ordered_children = use_ordered

        def _histograms(self, bins, ids, gradient, hessian, residual, uncertainty, selected, sizes):
            # The stock planner builds the root before it reserves its child
            # workspace. Root statistics and candidate ordering stay scalar.
            if self.ordered_children and len(ids) * len(selected) >= 4096:
                stats = gradient, hessian, residual, uncertainty
                columns = self._ordered_histograms(bins, ids, stats, selected, sizes)
                if columns is not None:
                    self.histogram_builds += len(selected)
                    return columns
            return super()._histograms(bins, ids, gradient, hessian, residual, uncertainty, selected, sizes)

        @staticmethod
        def _ordered_histograms(bins, ids, stats, selected, sizes):
            if any(type(stat) is not array or stat.typecode != 'd' for stat in stats):
                return None
            indexes = np.asarray(ids, dtype=np.intp)
            if indexes.min() < 0 or indexes.max() >= min(map(len, (*stats, *(bins[f] for f in selected)))):
                return None
            values = tuple(np.asarray(memoryview(stat))[indexes] for stat in stats)
            if any(not np.isfinite(value).all() for value in values):
                return None
            gradient, _, residual, uncertainty = values
            coupled = (not uncertainty.any() and (np.abs(gradient) <= 1.).all()
                       and (residual == -gradient).all())
            histograms = {}
            for f in selected:
                size = sizes[f]
                codes = np.asarray(memoryview(bins[f]))[indexes].astype(np.intp)
                if codes.max() >= size:
                    return None
                counts = np.bincount(codes, minlength=size).astype(np.float64)
                lanes = [array('d', counts)]
                # add.at applies repeated bin updates in input order. The
                # rounded binary64 sums match the reference row-by-row additions.
                for value in (values[:2] if coupled else values):
                    sums = np.zeros(size, dtype=np.float64)
                    np.add.at(sums, codes, value)
                    lanes.append(array('d', sums))
                if coupled:
                    opposite = -np.asarray(memoryview(lanes[1]))
                    opposite[opposite == 0.] = 0.
                    lanes.extend((array('d', opposite), array('d', [0.]) * size))
                histograms[f] = Hist(lanes, bins[f].nominal)
            return histograms

    probe = DiagnosticTree(genome, params, backend)
    return probe, probe.reserve_histograms


def automatic_assembly(parent,table,labels,seed,resources):
    """Choose an existing executable grammar,not a future-utility forecast.

    The frontier certificate compares an existing joint plan with the whole
    actual first tree on the same initial derivatives. No learner is fitted,
    no SEARCH label is consulted and no capacity/parameter is changed here.
    This assembled routing policy still requires prospective qualification.
    """
    from time import perf_counter,process_time
    import math
    from array import array
    start=perf_counter(),process_time()
    meta=dict(schema=AUTO_ASSEMBLY,selection='ordinary',predictive_qualification=False,
        automatic_integration_qualified=False,SEARCH_changed=False,parameters_changed=False,
        new_training=0,OOF_fits=0,diagnostic_role='CURRENT_TRAIN',
        uncertainty='Representable TRAIN quadratic plan only;full child,SEARCH and future utility remain unknown',
        computational_scope=dict(rows=4096,features=64,members=16,scalar_trees=512,outputs=16,
            origin='Reused NativeFrontierIntrospection._diagnostic_support/pending and validate_frontier limits;automatic composition is newly unqualified,not a universal learner bound'))
    meta['capability_certificate']=dict(schema='FIRST_MEMBER_TOTAL_QUADRATURE_1',
        comparator='Whole actual first-member first-round scalar tree;same bootstrap,binner,seed,initial derivatives and Python backend',
        arithmetic='.5*(fsum(leaf Newton scores)-root score);plan replay agrees at round12;strict round12 gain over whole tree plus existing min_gain',
        cost='Additional O(N*depth) index routing and node statistics per first-round output;disjoint stack O(N),no learner fits',
        predicts_full_child_or_SEARCH=False)
    def finish(reason,adapter=None,selection='ordinary'):
        meta.update(reason=reason,selection=selection,wall_CPU_s=[perf_counter()-start[0],process_time()-start[1]])
        return adapter,meta
    resources.check()
    hp=parent.params;gene=parent.genome
    if parent.family not in('boost','bag')or parent.task not in('regression','binary','multiclass'):
        return finish('NO_REGISTERED_NATIVE_FAMILY_OR_TASK')
    if not len(labels)or len(table)!=len(labels):return finish('NO_ALIGNED_TRAIN_CONTEXT')
    if all(value==labels[0]for value in labels):return finish('CONSTANT_TRAIN_TARGET_NO_STRUCTURAL_WITNESS')
    if hp.feature_fraction!=1. or hp.row_fraction!=1.:return finish('PRESERVE_EXPLICIT_FEATURE_OR_ROW_SAMPLING')
    if len(table)>4096 or not 1<=table.width<=64:return finish('OUTSIDE_EXISTING_BOUNDED_DIAGNOSTIC_WORKSPACE')
    if not parent.models or len(parent.models)>16:return finish('OUTSIDE_EXISTING_MEMBER_WORKSPACE')
    from .backend import PythonBackend
    from .scalable_backend import ScalableBackend
    from .native_lab_backend import NativeBackend,NativeHistogramBackend
    allowed=(PythonBackend,ScalableBackend,NativeBackend,NativeHistogramBackend)
    if any(type(member.backend)not in allowed for member in parent.models):
        return finish('ATOMIC_PLANNER_BACKEND_NOT_QUALIFIED_NO_SILENT_FALLBACK')
    meta['backend_routing']=dict(parent_backends=sorted({type(m.backend).__module__+'.'+type(m.backend).__name__ for m in parent.models}),
        proposed_growth_program_training='morphtree.scalable_backend.ScalableBackend',
        native_path_qualified=False,scope='Explicit Python program training,not native planner qualification or C/Python equivalence')
    from .config import AlgorithmGenome
    if gene.growth_program or gene.growth_policy not in('leafwise','depthwise')or gene!=AlgorithmGenome(growth_policy=gene.growth_policy):
        return finish('PRESERVE_OTHER_EXECUTABLE_GENES_OR_EXISTING_EXPLICIT_PROGRAM')
    if hp.min_gain<0 or len(table)<3*hp.min_samples_leaf:return finish('INSUFFICIENT_SUPPORT_FOR_TWO_SPLITS')
    # Composed recipes retain their exact existing typed geometry. In
    # particular we never force Boost,n_estimators=1 or a new depth/leaf budget.
    typed=(parent.task=='regression'and parent.family=='boost'and table.width==3
        and all(kind=='numeric'for kind in table.kinds)and hp.n_estimators==1
        and hp.max_depth==2 and hp.max_leaves in(3,4)and hp.max_bins<=255)
    if typed:
        complete=True
        for j in range(table.width):
            for i,value in enumerate(table.column(j)):
                if i%256==0:resources.check()
                if not math.isfinite(value):complete=False;break
            if not complete:break
        if complete:
            from .composed_research import ComposedSynthesis
            adapter=ComposedSynthesis();adapter._automatic_assembly_binding=True
            meta['nomination']='Existing TRAIN-gain typed proposal,not qualified future ranking'
            return finish('EXACT_EXISTING_P3_P5_EXECUTABLE_PROFILE',adapter,'typed_composed')
    from .growth_program import validate_frontier,choose
    try:validate_frontier(gene,hp,table.width)
    except ValueError:return finish('OUTSIDE_EXISTING_FRONTIER_PROGRAM_SCOPE')
    trees=[tree for member in parent.models for tree in member.trees]
    if not trees or len(trees)>512:return finish('OUTSIDE_EXISTING_SCALAR_TREE_WORKSPACE')
    all_root_parent=all(len(tree.nodes)==1 and tree.nodes[0].is_leaf for tree in trees)
    outputs=parent.models[0].n_classes if parent.task=='multiclass'else 1
    if outputs>16:return finish('OUTSIDE_EXISTING_OUTPUT_WORKSPACE')
    inventory=max(sum(member.backend.nominal_sizes.get(j,len(cuts)+2)+3 if j in getattr(member.backend,'nominal_sizes',{})else len(cuts)+2
        for j,cuts in enumerate(member.binner.thresholds))for member in parent.models)
    if inventory>8192:return finish('OUTSIDE_CONSERVATIVE_ROOT_BIN_WORKSPACE')
    from .scalable_receipts import data_identity
    context=getattr(parent,'_comparison_context',{})
    if context.get('seed')!=seed or context.get('TRAIN')!=data_identity(table,labels,'TRAIN'):
        return finish('CURRENT_PARENT_TRAIN_OR_SEED_IDENTITY_UNCONFIRMED')
    from .family_training import member_inputs
    resources.reserve(len(table)*(table.width*40+256)+8192*256,'Exact first-member frontier capability certificate')
    encoded=parent.encoder.transform(table)
    inputs=member_inputs(parent.family,parent.task,hp,seed,table,labels,parent.encoder,encoded,resources.check)
    member_index,actual,xx,yy=next(inputs);member=parent.models[0]
    if member_index!=0 or member.params!=actual or member.seed!=seed:
        return finish('FIRST_MEMBER_REPLAY_IDENTITY_UNCONFIRMED')
    # The certificate must describe the backend actually proposed for the
    # structured child. Keep the genuine P0/binner;never execute a C probe or
    # reinterpret a C error as permission to fall back.
    learner_backend=ScalableBackend(getattr(member.backend,'nominal_sizes',{}))
    bins=learner_backend.bin(member.binner,xx);sizes=[len(cuts)+2 for cuts in member.binner.thresholds]
    if parent.task=='multiclass':
        # Every row starts from the same first-round prior. The Python
        # gradient kernel reads these probabilities without modifying them.
        initial,=learner_backend.multiclass_probabilities([member.base_score],member.objective)
        probabilities=(tuple(initial),)*len(yy)
    else:raw=[member.base_score]*len(yy)
    rows=list(range(len(yy)));features=range(table.width);zeros=array('d',[0.])*len(yy)
    witness=None;work=[]
    for column in range(outputs):
        measured_at=perf_counter(),process_time()
        resources.check()
        if parent.task=='multiclass':
            gradient,hessian=learner_backend.multiclass_gradient_column(probabilities,yy,column,member.objective)
            residual=array('d',(-value for value in gradient))
        else:
            prediction,gradient,hessian=(learner_backend.regression_gradients(raw,yy)if parent.task=='regression'else learner_backend.gradients(raw,yy))
            residual=array('d',(target-probability for target,probability in zip(yy,prediction)))
        if not all(math.isfinite(value)for values in(gradient,hessian)for value in values):
            return finish('INCONCLUSIVE_NONFINITE_INITIAL_QUADRATURE')
        if all(value==gradient[0]for value in gradient):continue
        probe,hist_reserve=_automatic_probe(parent.task,gene,actual,learner_backend,bins,rows,features,sizes,resources)
        projections={}
        _,measured=choose(probe,bins,rows,gradient,hessian,residual,zeros,
            features,sizes,depth=0,split_slots=min(3,hp.max_leaves-1),max_roots=32,
            allow_nominal=True,check=resources.check,reserve=hist_reserve,
            plans_by_slots=projections,root_selection='partitions32')
        recorded=member.trees[column];nodes=recorded.nodes;root=nodes[0];greedy=projections[1]
        if ((root.is_leaf and greedy is not None)or(not root.is_leaf and(greedy is None
                or (root.feature,root.threshold_bin,bool(root.missing_left))!=(greedy.root.feature,greedy.root.threshold,greedy.root.missing_left)))):
            return finish('INCONCLUSIVE_GREEDY_PLANNER_DISAGREES_WITH_RECORDED_ROOT')
        # Score both actual partitions with the same Python statistics and
        # Newton score. Split gains contain .5;score itself does not.
        resources.reserve(len(rows)*128+len(nodes)*64,'Whole first-tree quadratic certificate disjoint index stack')
        def score(ids,depth):
            resources.check();G,H,_,_=learner_backend.node_statistics(bins,ids,gradient,hessian,zeros,features,False,False)
            return probe.score(G,H,depth)
        root_score=score(rows,0);stack=[(0,rows,0)];leaf_scores=[];visited=set();greedy_splits=0
        while stack:
            node_id,ids,depth=stack.pop();resources.check()
            if node_id in visited or not 0<=node_id<len(nodes)or not ids:return finish('INCONCLUSIVE_RECORDED_TREE_ROUTING')
            visited.add(node_id);node=nodes[node_id]
            if node.depth!=depth:return finish('INCONCLUSIVE_RECORDED_TREE_DEPTH')
            if node.is_leaf:leaf_scores.append(score(ids,depth));continue
            if not 0<=node.feature<table.width:return finish('INCONCLUSIVE_RECORDED_TREE_FEATURE')
            left,right=learner_backend.partition(bins[node.feature],ids,node.threshold_bin,node.missing_left)
            if not left or not right or len(left)+len(right)!=len(ids):return finish('INCONCLUSIVE_RECORDED_TREE_PARTITION')
            greedy_splits+=1;stack.extend(((node.right,right,depth+1),(node.left,left,depth+1)))
        if len(visited)!=len(nodes):return finish('INCONCLUSIVE_UNREACHED_RECORDED_NODES')
        greedy_gain=.5*(math.fsum(leaf_scores)-root_score)
        if not math.isfinite(greedy_gain)or round(greedy_gain,12)<0:return finish('INCONCLUSIVE_RECORDED_QUADRATIC_GAIN')
        row=dict(output=column,work=measured,histograms=probe.histogram_builds,
            actual_greedy_splits=greedy_splits,actual_greedy_quadratic_gain=greedy_gain,
            scale='.5*(sum_leaf_Newton_scores-root_score)',candidate_quadrature=[])
        work.append(row)
        for slots in(2,3):
            plan=projections.get(slots)
            if plan is None or plan.splits<=1:continue
            partitions=plan.partition(learner_backend,bins,rows,split_slots=slots)
            depths=tuple(depth for cut in(plan.left,plan.right)for depth in((2,2)if cut else(1,)))
            joint_gain=.5*(math.fsum(score(ids,depth)for ids,depth in zip(partitions,depths))-root_score)
            if not math.isfinite(joint_gain)or not math.isfinite(plan.gain)or round(joint_gain,12)!=round(plan.gain,12):
                return finish('INCONCLUSIVE_PLAN_QUADRATURE_REPLAY')
            row['candidate_quadrature'].append(dict(slots=slots,planner_gain=plan.gain,recomputed_gain=joint_gain))
            if round(joint_gain,12)>round(greedy_gain+hp.min_gain,12):
                witness=dict(member=0,output=column,splits=plan.splits,quadratic_gain=joint_gain,
                    greedy_tree_quadratic_gain=greedy_gain,greedy_tree_splits=greedy_splits,
                    min_gain=hp.min_gain,scope='Same first-member initial TRAIN quadratic;whole actual greedy tree comparator,not full child or future loss')
                witness.update(feature_order=list(range(table.width)),root_selection='partitions32',maximum_roots=32,maximum_root_probes=64,
                    feature_order_identity='feature_fraction=1:sorted RNG sample of all features equals range(width)',
                    root_ties='Unchanged existing choose root/Plan.key ordering')
                break
        row['wall_CPU_s']=[perf_counter()-measured_at[0],process_time()-measured_at[1]]
        if witness is not None:break
    meta['planner_work']=work
    if witness is None:return finish('NO_POSITIVE_EXISTING_MULTI_SPLIT_QUADRATIC_WITNESS')
    meta['capability_witness']=witness
    meta['ordinary_exclusion']=dict(proved=all_root_parent,program=['OBJECTIVE_GAIN','BALANCE','MUL'],
        proof='BALANCE=2*min(nL,nR)/(nL+nR) in[0,1];with min_gain>=0 no rejected Objective root can become accepted. Depth order also cannot change a root-only tree.',
        scope='Proof only for a root-only parent. With a nonconstant greedy tree,ordinary alternatives are not proved inactive;their ranking/future utility remain unknown')
    from .experimental_introspection import NativeFrontierIntrospection
    adapter=NativeFrontierIntrospection(strategy='eligible_order',root_selection='partitions32');adapter._automatic_assembly_binding=True
    return finish('CERTIFIED_FIRST_TREE_QUADRATIC_DOMINANCE_WITH_REPRESENTABLE_ATOMIC_PLAN',adapter,'native_frontier')

def family_contract(family,task,genome=None,parameters=None):
    if family not in('boost','bag')or task not in('regression','binary','multiclass'):
        raise ValueError('Selectable native family and resolved task required')
    from .config import AlgorithmGenome,validate_task_genome
    gene=genome or AlgorithmGenome();validate_task_genome(task,gene)
    return dict(schema='NATIVE_FAMILY_CONTRACT_1',family=family,task=task,
        ordinary_diagnosis='TRAIN-only,conditional two-fold OOF loss regions;no future-utility guarantee',
        opt_in_structural_diagnosis='Member-resampling/OOF structural hypotheses or explicit abstention'if family=='bag'else'Full-row current-parent local frontier or explicit abstention',
        training='Native one-round bootstrap learners,arithmetic mean of responses/probabilities'if family=='bag'else'Native sequential scalar/class-vector boosting',
        ordinary_mutations=['growth_policy:depthwise','split_program:objective_balance'],
        research_only=['growth_policy:lookahead','typed atomic/composed growth in exact supported profiles','native frontier2/frontier3:explicit operator or new auto-candidate applicability route;exact scoped parity preserved,automatic composition/predictive superiority pending'],
        admission='Unchanged paired SEARCH metric and structural_decision;no diagnostic override',
        rollback='Retain the exact accepted parent object/packet',genealogy='Accepted parents only;new diagnosis after actual ACCEPT',
        function_space='Same native tree representation and explicit capacity;global refit is not a promise to preserve the current responses. Rollback retains the true parent.',
        persistence='Typed native Family packet,encoder,classes,genome,numerical parameters and member weights',
        training_export='Frozen native program and preprocessing learning;does not repeat introspective discovery',
        qualification='36preserved P12 profiles across ordinary,atomic/composed,gain32 and partitions32,plus4authenticated pre-existing C40/Titanic ordinary programs;no new refits or universal coverage',
        new_Bag_policy_default=False,new_Bag_predictive_qualification=False,genome=gene.to_dict(),
        structural_capacity=None if parameters is None else{key:getattr(parameters,key)for key in('n_estimators','max_leaves','max_depth')},
        remaining=['Independent predictive benefit of the diagnostic policy','Any newly reached export program needs its own parity evidence','Native C requires separate approved-environment qualification'])

def estimator_contract(estimator):
    if hasattr(estimator,'model_'):
        model=estimator.model_;value=family_contract(model.family,model.task,model.genome,model.params)
        value['automatic_candidate']=getattr(estimator,'operators',None)=='auto'
        value['automatic_integration_qualified']=False
        value['automatic_assembly']=dict(schema=AUTO_ASSEMBLY,enabled=value['automatic_candidate'],
            status='LIVE_QUALIFICATION_PENDING'if value['automatic_candidate']else'LEGACY_OR_EXPLICIT_OPERATOR_CONTRACT')
        return value
    controls=estimator._resolved_controls();task='regression'if estimator._estimator_type=='regressor'else None
    tasks=[task]if task else['binary','multiclass']
    return dict(schema='NATIVE_FAMILY_CONTRACTS_BEFORE_FIT_1',task_resolved=False,
        families=[family_contract(f,t)for f in controls['families']for t in tasks],
        new_fit_or_diagnosis_performed=False,default_changed=getattr(estimator,'operators',None)=='auto',
        automatic_integration_qualified=False,automatic_assembly=dict(schema=AUTO_ASSEMBLY,
            enabled=getattr(estimator,'operators',None)=='auto',status='LIVE_QUALIFICATION_PENDING'if getattr(estimator,'operators',None)=='auto'else'LEGACY_OR_EXPLICIT_OPERATOR_CONTRACT'))
