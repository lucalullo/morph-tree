"""Opt-in Bag introspection with genuine member OOF,not imagined child utility.

No learner,aggregation,sampling,export primitive or SEARCH rule is changed.
The three proposed transformations already have native executable rules.
"""
from array import array
from collections import Counter,defaultdict
from contextlib import contextmanager
from dataclasses import asdict,replace
from types import SimpleNamespace
from unittest.mock import patch
import copy,hashlib,math
from .experimental_introspection import MutationIntrospection
from .experimental_block_frontier import BlockFrontierIntrospection,BlockFixedOrderIntrospection,blocked_diagnostic_scope
from .experimental_frontier import probe_cut

POLICY='PRIVATE_BAG_MEMBER_FRONTIER_1'
ALPHA=.05
PROGRAMS=6
MAX_ROWS=4096;MAX_MEMBERS=16;MAX_OUTPUTS=16;MAX_FEATURES=64;MAX_PLANS=512
ORDER=('growth_policy:lookahead','growth_policy:depthwise','split_program:objective_balance')

def program_key(family):
    from .scalable import digest
    return digest(dict(task=family.task,family=family.family,genome=family.genome.to_dict(),params=asdict(family.params)))

def vector(value):return list(value)if isinstance(value,(list,tuple))else[value]

def targets(y,task,k):return [[float(v)]for v in y]if task!='multiclass'else[[float(v==c)for c in range(k)]for v in y]

def aggregation_evidence(y,parts,task):
    """O(n*m*k) exact squared-score identity;not a refit-gain forecast."""
    m=len(parts);n=len(y)
    if m<1 or any(len(p)!=n for p in parts):raise ValueError('Aligned actual member predictions')
    k=len(vector(parts[0][0]));truth=targets(y,task,k)
    if any(len(vector(v))!=k or any(not math.isfinite(x)for x in vector(v))for p in parts for v in p):raise ValueError('Finite aligned member vectors')
    means=[[math.fsum(vector(p[i])[c]for p in parts)/m for c in range(k)]for i in range(n)]
    family=math.fsum(math.fsum((truth[i][c]-means[i][c])**2 for c in range(k))for i in range(n))/n
    member=[math.fsum(math.fsum((truth[i][c]-vector(p[i])[c])**2 for c in range(k))for i in range(n))/n for p in parts]
    diversity=math.fsum(math.fsum(math.fsum((vector(p[i])[c]-means[i][c])**2 for c in range(k))for i in range(n))/n for p in parts)/m
    mean_member=math.fsum(member)/m
    return dict(family_squared_score=family,member_squared_scores=member,mean_member_squared_score=mean_member,
        useful_dispersion_energy=diversity,identity_error=family-(mean_member-diversity),
        mean_cross_member_error_inner_product=None if m==1 else(m*m*family-math.fsum(member))/(m*(m-1)),
        member_error_alignment_with_family=[math.fsum(math.fsum((truth[i][c]-means[i][c])*(truth[i][c]-vector(p[i])[c])for c in range(k))for i in range(n))/n for p in parts],
        score='MSE'if task=='regression'else'Brier diagnostic only;SEARCH remains log-loss',
        interpretation='Member error is not automatically ensemble error:dispersion can cancel. This is not evidence that reweighting or pruning improves future loss.')

def correction_identity(y,parts,member,delta):
    """Exact fixed-prediction MSE contrast for one member correction delta/m."""
    m=len(parts);n=len(y)
    if not 0<=member<m or len(delta)!=n:raise ValueError('Fixed member correction shape')
    p=[math.fsum(v[i]for v in parts)/m for i in range(n)]
    linear=2*math.fsum((y[i]-p[i])*delta[i]for i in range(n))/(n*m)
    energy=math.fsum(v*v for v in delta)/(n*m*m)
    dense=math.fsum((y[i]-p[i])**2-(y[i]-p[i]-delta[i]/m)**2 for i in range(n))/n
    return dict(exact_gain=linear-energy,linear_alignment=linear,correction_energy=energy,dense_gain=dense,
        scope='Supplied frozen prediction correction only;native refit responses are not known before training')

def bag_scope(family):
    from .config import AlgorithmGenome
    from .backend import PythonBackend
    from .scalable_backend import ScalableBackend
    g=family.genome;p=family.params
    if not family.models:return dict(applicable=False,reason='MEMBER_WORKSPACE_OR_COUNT',outputs=0)
    k=family.models[0].n_classes if family.task=='multiclass'else 1
    reason=None
    if family.family!='bag':reason='NOT_BAG'
    elif not 1<=len(family.models)<=MAX_MEMBERS or len(family.models)!=p.n_estimators:reason='MEMBER_WORKSPACE_OR_COUNT'
    elif not 1<=k<=MAX_OUTPUTS:reason='CLASS_WORKSPACE'
    elif g.growth_program or g.growth_policy not in('leafwise','depthwise','lookahead'):reason='UNQUALIFIED_ATOMIC_DIAGNOSTIC'
    elif g.split_program not in(('OBJECTIVE_GAIN',),('OBJECTIVE_GAIN','BALANCE','MUL'))or g!=AlgorithmGenome(growth_policy=g.growth_policy,split_program=g.split_program):reason='OUTSIDE_PREREGISTERED_SIX_PROGRAM_BANK'
    elif p.row_fraction!=1. or p.feature_fraction!=1. or g.sample_policy!='uniform'or g.error_policy!='none':reason='INTERNAL_RESAMPLING_RULE_NOT_COVERED'
    elif any(type(m.backend)not in(PythonBackend,ScalableBackend)or m.params!=replace(p,n_estimators=1,learning_rate=1.)or m.genome!=g for m in family.models):reason='MEMBER_RULE_MISMATCH'
    return dict(applicable=reason is None,reason=reason,outputs=k)

def resampling(family,table,y,seed):
    """Replay indices only,against the genuine acquire() component context."""
    from .scalable import digest
    from .scalable_receipts import data_identity,encoder_digest
    from ._experimental.sampling import bootstrap
    scope=bag_scope(family)
    if not scope['applicable']:return dict(status='UNKNOWN',reason=scope['reason'])
    context=getattr(family,'_comparison_context',None)
    if context is None:return dict(status='UNKNOWN',reason='AUTHENTIC_SAMPLING_CONTEXT_MISSING')
    if context['TRAIN']!=data_identity(table,y,'TRAIN')or context['seed']!=seed or context['preprocessing_sha256']!=encoder_digest(family.encoder):
        raise ValueError('Family sampling context does not match actual TRAIN')
    components=[];samples=[]
    for j,model in enumerate(family.models):
        if model.seed!=seed+j:raise ValueError('Actual member seed differs')
        ids=bootstrap(y,family.task,seed+j+1);sample=table.take(ids);labels=array(y.typecode,(y[i]for i in ids))
        components.append((hashlib.sha256(memoryview(sample.indices)).hexdigest(),hashlib.sha256(memoryview(labels)).hexdigest(),seed+j,digest(asdict(model.params))))
        samples.append(ids)
    if digest(components)!=context['component_scope_sha256']:raise ValueError('Reconstructed bootstrap differs from actual trained components')
    return dict(status='VERIFIED_RUNTIME_SAMPLING_CONTEXT',samples=samples,
        component_scope_sha256=context['component_scope_sha256'],unique_rows=[len(set(v))for v in samples],
        bootstrap_draws=[len(v)for v in samples],encoder_scope='Encoder fitted on full complementaryTRAIN,not separately out-of-bag preprocessing',
        out_of_bag_is_not_whole_program_OOF=True)

def regions(tree,bins,n):
    result=[[]for _ in tree.nodes]
    for i in range(n):
        node_id=0
        for _ in range(len(tree.nodes)+1):
            result[node_id].append(i);node=tree.nodes[node_id]
            if node.is_leaf:break
            col=bins[node.feature];v=col[i]
            left=v==node.threshold_bin if getattr(col,'nominal',False)else node.missing_left if v==0 else v<=node.threshold_bin
            node_id=node.left if left else node.right
        else:raise ValueError('Cyclic member topology')
    return result

def plans(family,fit,held,yfit,seed,check=lambda:None):
    """Plans use fit labels/model and held X only,never held target values."""
    sampling=resampling(family,fit,yfit,seed)
    if sampling['status']=='UNKNOWN':return dict(status='UNKNOWN',reason=sampling['reason'],plans=[])
    if fit.width>MAX_FEATURES or len(fit)+len(held)>MAX_ROWS:return dict(status='UNKNOWN',reason='BOUNDED_BAG_WORKSPACE',plans=[])
    g=family.genome;p=family.params;encoded=family.encoder.transform(fit);held_encoded=family.encoder.transform(held);out=[];seen=set()
    counts=Counter();pairs=[(a,b)for a in range(min(4,fit.width))for b in range(fit.width)if a!=b]
    for j,model in enumerate(family.models):
        check();xb=model.backend.bin(model.binner,encoded);hb=model.backend.bin(model.binner,held_encoded);sample=Counter(sampling['samples'][j])
        for c,tree in enumerate(model.trees):
            leaves=sum(n.is_leaf for n in tree.nodes);spare=p.max_leaves-leaves;depths={n.depth for n in tree.nodes if n.is_leaf}
            train_regions=regions(tree,xb,len(fit));held_regions=regions(tree,hb,len(held))
            for leaf,node in enumerate(tree.nodes):
                check();ids=train_regions[leaf];hi=held_regions[leaf];boot=[i for i in ids if sample[i]]
                if not boot:continue
                hypotheses=[]
                if node.is_leaf and spare>=2 and node.depth+2<=p.max_depth and g.growth_policy!='lookahead':hypotheses.append(('growth_policy:lookahead',pairs))
                if node.is_leaf and spare==0 and len(depths)>1 and node.depth<p.max_depth and g.growth_policy!='depthwise':
                    hypotheses.append(('growth_policy:depthwise',[(a,None)for a in range(fit.width)]))
                if not node.is_leaf and g.split_program==('OBJECTIVE_GAIN',):hypotheses.append(('split_program:objective_balance',[(a,None)for a in range(fit.width)]))
                for operator,features in hypotheses:
                    for a,b in features:
                        categorical=[getattr(xb[f],'nominal',False)for f in(a,)if f is not None]
                        cuts=[];directions=[];valid=True
                        for feature in(a,)if b is None else(a,b):
                            nominal=getattr(xb[feature],'nominal',False)
                            values=[int(xb[feature][i])for i in boot if xb[feature][i]>0]
                            cut=probe_cut(values,categorical=nominal,root=operator=='growth_policy:lookahead'and feature==a)
                            if cut is None and not nominal and len(set(values))==1 and any(xb[feature][i]==0 for i in boot):cut=values[0]
                            if cut is None:valid=False;break
                            cuts.append(cut);directions.append((True,False)if not nominal and g.missing_policy=='learned'and any(xb[feature][i]==0 for i in boot)else(g.missing_policy!='right',))
                        if not valid:continue
                        import itertools
                        for route in itertools.product(*directions):
                            def cell(columns,i):
                                value=0
                                for feature,cut,missing_left in zip((a,)if b is None else(a,b),cuts,route):
                                    col=columns[feature];v=col[i]
                                    left=v==cut if getattr(col,'nominal',False)else missing_left if v==0 else v<=cut
                                    value=2*value+int(not left)
                                return value
                            size=2 if b is None else 4;support=[0]*size
                            for i in boot:support[cell(xb,i)]+=sample[i]
                            if min(support)<p.min_samples_leaf:counts['INSUFFICIENT_NATIVE_BOOTSTRAP_SUPPORT']+=1;continue
                            if operator=='split_program:objective_balance':
                                old_left=set(train_regions[node.left]);old_min=min(sum(sample[i]for i in boot if i in old_left),sum(sample[i]for i in boot if i not in old_left))
                                if min(support)<=old_min:counts['NO_MORE_BALANCED_REPRESENTABLE_CUT']+=1;continue
                            hc=[None]*len(held)
                            for i in hi:hc[i]=cell(hb,i)
                            # The finite hypothesis roster is determined on
                            # complementary TRAIN only. Held covariates route
                            # these hypotheses,but cannot select or deduplicate
                            # them. Equal TRAIN masks are not global equivalence.
                            key=(operator,j,c,tuple(cell(xb,i)for i in boot))
                            if key in seen:counts['OBSERVED_PROBE_DUPLICATE']+=1;continue
                            seen.add(key)
                            out.append(dict(operator=operator,member=j,output=c,features=[a]if b is None else[a,b],cuts=cuts,
                                missing_left=list(route),node=leaf,depth=node.depth,spare_leaves=spare,
                                bootstrap_cell_counts=support,held_cells=hc,cell_count=size,
                                support_scope='Native row-count necessary support;min_hessian,gain and actual selection remain authentic-training gates',
                                member_binner_sha256=__import__('morphtree.scalable',fromlist=['digest']).digest(model.binner.to_dict())))
                            if len(out)>MAX_PLANS:return dict(status='UNKNOWN',reason='PLAN_WORKSPACE_EXCEEDED_NO_PARTIAL_MAXIMUM',plans=[],excluded=dict(counts))
    return dict(status='OBSERVED_NATIVE_BAG_PLANS',plans=out,excluded=dict(counts),sampling={k:v for k,v in sampling.items()if k!='samples'})

def bounded_contrast(plan,blocks,score):
    """Complementary-TRAIN weights fixed before held X/y;one mean per group.

    Conditional on complementary TRAIN and the role/class roster,the held
    group contributions remain separate bounded variables under the declared
    conditional group-independence assumption. In particular,do not estimate
    balancing masses from all held X:that couples the held group variables.
    """
    groups=defaultdict(list)
    for i,b in enumerate(blocks):groups[b].append(i)
    mass=plan['bootstrap_cell_counts']
    if min(mass)<=0:return None
    signs=[1.,-1.]if len(mass)==2 else[1.,-1.,-1.,1.];floor=min(mass)
    values=[]
    for ids in groups.values():
        values.append(math.fsum(score[i]*signs[plan['held_cells'][i]]*floor/mass[plan['held_cells'][i]]for i in ids if plan['held_cells'][i]is not None)/len(ids))
    return math.fsum(values)/len(values)

def summarize_bounds(fold_results,available):
    """Bonferroni over all pre-target plans;no independent-fold assumption."""
    scores={};witnesses=[]
    for operator in ORDER:
        keys=set.intersection(*[set(r.get(operator,{}))for r in fold_results])if fold_results else set()
        best=None
        for key in keys:
            values=[r[operator][key]for r in fold_results]
            for orientation in(1.,-1.):
                lower=min(orientation*v[channel]-v['epsilon']for v in values for channel in('family','member'))
                candidate=dict(operator=operator,key=list(key),orientation=orientation,replicated_lower_bound=lower,folds=values)
                if best is None or lower>best['replicated_lower_bound']:best=candidate
        if best is not None:witnesses.append(best)
        if available and best is not None and best['replicated_lower_bound']>0:scores[operator]=best['replicated_lower_bound']
    return scores,witnesses

class BagMemberIntrospection(BlockFrontierIntrospection):
    """Family-dispatched research adapter;Boost keeps its existing local path."""
    def __init__(self,*,source_units,source_blocks,basis,independent_groups_assumed=False,fixed_program_bank_before_labels=False,preregistered_parameters_sha256=None,strategy='guided',ablate_P1=False,candidate_observer=None):
        if type(independent_groups_assumed)is not bool:raise ValueError('Explicit group assumption')
        if type(fixed_program_bank_before_labels)is not bool:raise ValueError('Explicit finite-bank preregistration')
        if preregistered_parameters_sha256 is not None and(type(preregistered_parameters_sha256)is not str or len(preregistered_parameters_sha256)!=64):raise ValueError('Frozen parameter digest')
        super().__init__(source_units=source_units,source_blocks=source_blocks,basis=basis,strategy=strategy,ablate_P1=ablate_P1,candidate_observer=candidate_observer)
        self.independent_groups_assumed=independent_groups_assumed;self.member_traces={};self.train_members={};self.capture_counts=Counter()
        self.fixed_program_bank_before_labels=fixed_program_bank_before_labels;self.parameter_pin=preregistered_parameters_sha256
    def begin(self,task,classes,table,y,seed):
        super().begin(task,classes,table,y,seed);self.label_typecode=y.typecode
    def capture(self,family,table,result,parts,res):
        if not self.requires_OOF()or family.family!='bag'or not self._begun:return
        if len(self._bound_table)>MAX_ROWS or table.width>MAX_FEATURES:return
        if not bag_scope(family)['applicable']:return
        if len(parts)!=len(family.models)or any(len(v)!=len(result)for v in parts):raise ValueError('Incomplete member output capture')
        for i,value in enumerate(result):
            expected=[math.fsum(vector(v[i])[c]for v in parts)/len(parts)for c in range(len(vector(value)))]
            if expected!=vector(value):raise ValueError('Captured member mean differs from actual family output')
        from .scalable import digest
        from .scalable_receipts import data_identity
        n=len(self._bound_table);bound=list(range(n))if self._bound_table.indices is None else list(self._bound_table.indices)
        actual=list(range(len(table)))if table.indices is None else list(table.indices)
        if actual==bound:
            self.train_members[digest(family.packet())]=copy.deepcopy(parts);self.capture_counts['TRAIN_family_predictions_reused']+=1;return
        for f,held in enumerate(self._block_folds or[]):
            if actual!=[bound[i]for i in held]:continue
            held_set=set(held);fit=[i for i in range(n)if i not in held_set]
            owner,fit_table,declared=getattr(table,'_oof_origin',(None,None,None))
            if owner is not self._bound_table or fit_table is None or list(fit_table.indices)!=[bound[i] for i in fit]:
                raise ValueError('OOF member capture lacks the original complementary TRAIN rows')
            yfit=array(self.label_typecode,(self.y[i]for i in fit))
            context=getattr(family,'_comparison_context',{})
            if context.get('TRAIN')!=data_identity(fit_table,yfit,'TRAIN')or context.get('seed')!=self.seed:raise ValueError('OOF member capture lacks matching complementary TRAIN context')
            key=program_key(family);cache=self.member_traces.setdefault(key,{})
            if f in cache:raise ValueError('Duplicate OOF fold for the same executable program')
            trace=dict(family=family,fit=fit,held=list(held),declared_kinds=declared,parts=copy.deepcopy(parts),aggregate=copy.deepcopy(result))
            cache[f]=trace;self.capture_counts['OOF_family_predictions_reused']+=1;return
    def diagnose(self,parent,oof,folds,pending,table,y,res):
        if parent.family!='bag':return super().diagnose(parent,oof,folds,pending,table,y,res)
        from .scalable import _oof_tables,digest,point_loss
        # No first-member-bin proxy or invalid Boost-prefix argument for Bag.
        MutationIntrospection.diagnose(self,parent,oof,folds,pending,table,y,res)
        with self._timed():
            identity=digest(parent.packet());entry=self.parents[identity];traces=self.member_traces.get(program_key(parent),{})
            reason=None;fold_results=[];fold_meta=[];scope=bag_scope(parent)
            if not scope['applicable']:reason=scope['reason']
            elif len(traces)!=len(folds):reason='GENUINE_MEMBER_OOF_TRACE_MISSING_ATTACH_RESEARCH_SCOPE'
            elif not self.independent_groups_assumed:reason='INDEPENDENT_ORIGINAL_GROUP_ASSUMPTION_UNRESOLVED'
            if not self.fixed_program_bank_before_labels or self.parameter_pin!=digest(asdict(parent.params)):reason=reason or'PROGRAM_OR_PARAMETER_PREREGISTRATION_UNRESOLVED'
            full=self.train_members.get(identity)
            if full is None:reason=reason or'TRAIN_MEMBER_PREDICTIONS_NOT_CAPTURED'
            if res is not None:res.reserve(len(y)*len(parent.models)*max(1,scope['outputs'])*160+MAX_PLANS*len(y)*32+1048576,'Bounded Bag member/routing/plan diagnostics')
            aggregate_stats=None;member_oof=None
            if len(traces)==len(folds):
                member_oof=[[None]*len(y)for _ in parent.models]
                for f,trace in traces.items():
                    for j,part in enumerate(trace['parts']):
                        for i,v in zip(trace['held'],part):member_oof[j][i]=v
                    if [oof[i]for i in trace['held']]!=trace['aggregate']:raise ValueError('Captured members differ from supplied genuine OOF')
                aggregate_stats=aggregation_evidence(list(y),member_oof,parent.task)
            # Candidate plans for a fold never receive that fold's labels.
            for f,trace in sorted(traces.items()):
                fit_table,held_table=_oof_tables(table,trace['fit'],trace['held'],trace['declared_kinds'],
                                                 res if res is not None else self.resources)
                yfit=array(y.typecode,(y[i]for i in trace['fit']))
                inventory=plans(trace['family'],fit_table,held_table,yfit,self.seed,check=res.check if res is not None else lambda:None)
                plan_sha=digest(inventory);r={};group_ids=[self._bound_blocks[i]for i in trace['held']];G=len(set(group_ids));H=max(1,2*len(inventory['plans']))
                # Uniform over every one of the six predeclared Bag programs,
                # even if adaptiveP1selection used allTRAINlabels. No claim that
                # the adaptive prefix itself was trained out of fold.
                epsilon=math.sqrt(2*math.log(2*PROGRAMS*len(folds)*H/ALPHA)/G)
                mean=math.fsum(yfit)/len(yfit)if parent.task=='regression'else None
                scale=math.sqrt(math.fsum((v-mean)**2 for v in yfit)/len(yfit))if mean is not None else 1.
                if scale==0:reason=reason or'COMPLEMENTARY_TRAIN_HAS_ZERO_RESPONSE_SCALE'
                truth=targets([y[i]for i in trace['held']],parent.task,scope['outputs'])
                for plan in inventory['plans']:
                    j=plan['member'];c=plan['output'];family_values=[];member_values=[]
                    for t in range(len(trace['held'])):
                        residual=truth[t][c]-vector(trace['aggregate'][t])[c];own=truth[t][c]-vector(trace['parts'][j][t])[c]
                        family_values.append(max(-1.,min(1.,residual/scale))if scale else 0.)
                        member_values.append(max(-1.,min(1.,own/scale))if scale else 0.)
                    family_mean=bounded_contrast(plan,group_ids,family_values);member_mean=bounded_contrast(plan,group_ids,member_values)
                    if family_mean is None or member_mean is None:continue
                    key=(j,c,*plan['features']);value=dict(family=family_mean,member=member_mean,epsilon=epsilon,groups=G,plan_sha256=digest(plan),
                        scope='Bounded held-group score alignment,not predicted refit loss reduction')
                    # Keep both signs and every candidate in the uniform bound.
                    # Choose the strongest same-direction lower bound afterwards.
                    old=r.setdefault(plan['operator'],{}).get(key)
                    strength=min(abs(family_mean),abs(member_mean))if family_mean*member_mean>0 else-1.
                    if old is None or strength>old['_strength']:value['_strength']=strength;r[plan['operator']][key]=value
                if inventory['status']=='UNKNOWN':reason=reason or inventory['reason']
                fold_results.append(r);fold_meta.append(dict(fold=f,plan_sha256=plan_sha,plans=len(inventory['plans']),groups=G,epsilon=epsilon,
                    fixed_before_held_target=True,bootstrap=inventory.get('sampling'),excluded=inventory.get('excluded',{}),response_scale_from_complement=scale))
                if self.observer is not None:self.observer._publish(self.observer.root/(identity+'-BAG-FOLD-'+str(f)+'.json'),
                    dict(parent=identity,model=trace['family'].packet(),fit_local_indices=trace['fit'],held_local_indices=trace['held'],
                        member_predictions=trace['parts'],plans=inventory,fixture=self.observer.fixture,no_held_targets_in_plan=True))
            scores,witnesses=summarize_bounds(fold_results,reason is None)
            # Full current parent supplies capacity/applicability,not a second
            # source of held-target evidence or a change in the uniform bounds.
            full_plan=plans(parent,table,table,y,self.seed,check=res.check if res is not None else lambda:None)
            actual={v['operator']for v in full_plan['plans']};scores={k:v for k,v in scores.items()if k in actual}
            if full_plan['status']=='UNKNOWN':reason=reason or full_plan['reason'];scores={}
            stats=dict(policy=POLICY,status='OBSERVED_NATIVE_BAG_DIAGNOSIS'if reason is None else'UNKNOWN',reason=reason,
                aggregation=aggregate_stats,member_OOF_proper_losses=None if member_oof is None else[math.fsum(point_loss(parent.task,y,part))/len(y)for part in member_oof],
                current_parent=identity,current_capacity_operators=sorted(actual),full_parent_plan_sha256=digest(full_plan),
                full_parent_exclusions=full_plan.get('excluded',{}),folds=fold_meta,witnesses=witnesses,scores=scores,
                mechanism_supported=bool(scores),new_independent_labels_after_P1=0,
                parent_information=copy.deepcopy(entry['profile'].get('generation_information')),
                uncertainty='Hoeffding+Bonferroni over6fixedprograms and allfoldplans,conditional on complementaryTRAIN and role/class roster with independent held groups under that conditioning. Weights are fixed on complementaryTRAIN. Native stratified role selection is not automatically IID from raw-row independence. Fold independence not required;not whole-prefixOOF or a future-risk bound.',
                score='Regression clipped residual/complementaryTRAINSD;classification bounded probability residual. This does not change SEARCH loss.',
                certificate=dict(status='SUPPORTED_BOUNDED_ALIGNMENT'if scores else'NO_SUPPORTED_STRUCTURAL_ALIGNMENT',supported=bool(scores),p_value=None),
                expected_gain=None,future_risk=None,predictive_qualification=False)
            entry['profile']['bag_evidence']=stats;entry['profile']['frontier_evidence']=stats
            self.records.append(dict(stage='PRE_NOMINATION_BAG_DIAGNOSIS',parent=identity,evidence=copy.deepcopy(stats)))
    def nominate(self,parent,pending,legacy_order,generation):
        order=super().nominate(parent,pending,legacy_order,generation)
        if parent.family!='bag'or self.strategy!='guided':return order
        row=self.records[-1];profile=self.parents.get(row['profile_parent_used'],{}).get('profile',{});evidence=profile.get('bag_evidence',{});scores=evidence.get('scores',{})
        allowed={v['choice']for v in pending if v['active']}
        order=tuple(sorted((k for k in scores if k in allowed),key=lambda k:(-scores[k],ORDER.index(k))))
        row.update(policy=POLICY,order=list(order),reason='REPLICATED_HELD_GROUP_ALIGNMENT_NATIVE_CAPACITY'if order else'ABSTAIN_NO_SUPPORTED_BAG_TRANSFORMATION')
        row['decision_trace'].update(proposed_programs=list(order),selection_quantity='Minimum simultaneous lower bound across folds and ensemble/member residual channels;not expected predictive gain',
            parent_information_used=row['profile_parent_used'],sampling_and_aggregation_preserved=True)
        return order
    def receipt(self):
        value=super().receipt();value['mechanism_policy']['bag_policy']=dict(id=POLICY,alpha=ALPHA,independent_groups_assumed=self.independent_groups_assumed,
            fixed_program_bank_before_labels=self.fixed_program_bank_before_labels,preregistered_parameters_sha256=self.parameter_pin,max_programs=PROGRAMS,
            predictive_qualification=False,default=False,member_prediction_capture=dict(self.capture_counts),
            witnesses=[copy.deepcopy(r)for r in self.records if r['stage']=='PRE_NOMINATION_BAG_DIAGNOSIS'])
        return value

@contextmanager
def member_diagnostic_scope(adapter_provider):
    """Observe real existing inference;no additional member prediction calls."""
    from . import scalable
    from .booster import BinaryHistogramBooster
    original_family=scalable.Family.probabilities;raw=BinaryHistogramBooster.predict_raw;prob=BinaryHistogramBooster.predict_proba;sink=[None]
    def captured(original,model,*args,**kwargs):
        value=original(model,*args,**kwargs);state=sink[0]
        if state is not None and id(model)in state.index:state.parts[state.index[id(model)]].extend(copy.deepcopy(value))
        return value
    def family_predict(family,table,resources=None):
        adapter=adapter_provider()
        if (adapter is None or not getattr(adapter,'_begun',False)or not adapter.requires_OOF()or family.family!='bag'
                or len(adapter._bound_table)>MAX_ROWS or table.width>MAX_FEATURES or not bag_scope(family)['applicable']):return original_family(family,table,resources)
        previous=sink[0];state=SimpleNamespace(index={id(m):j for j,m in enumerate(family.models)},parts=[[]for _ in family.models]);sink[0]=state
        try:result=original_family(family,table,resources)
        finally:sink[0]=previous
        # Binary predict_proba calls predict_raw internally;record only the
        # task-specific output actually aggregated by Family.probabilities.
        adapter.capture(family,table,result,state.parts,resources);return result
    def raw_predict(model,*a,**kw):
        state=sink[0]
        if model.objective!='squared_error':return raw(model,*a,**kw)
        return captured(raw,model,*a,**kw)
    def proba_predict(model,*a,**kw):return captured(prob,model,*a,**kw)
    with blocked_diagnostic_scope(adapter_provider),patch.object(scalable.Family,'probabilities',family_predict),patch.object(BinaryHistogramBooster,'predict_raw',raw_predict),patch.object(BinaryHistogramBooster,'predict_proba',proba_predict):
        yield
