"""Conditional target evidence for experimental nomination, never SEARCH.

No learner is fitted here. This is a global exchangeability-null test of a
fixed statistic, not an interaction/utility test conditional on arbitrary main
effects, a guarantee under drift, or proof that a proposed refit will improve.
An inconclusive/unavailable certificate leaves ordinary finite exploration.
"""
from collections import Counter
import copy,hashlib,json,math
import numpy as np
from .experimental_opportunities import OpportunityIntrospection

POLICY='PRIVATE_X_ONLY_TARGET_CONTRAST_1'
ALPHA=.05
PERMUTATIONS=199
SEED=2026112008
WORKSPACE_BATCH=16

def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def freeze_geometry(rows,kinds,*,minimum=8):
    """Only covariates; at most six pairs, never a label-dependent choice."""
    rows=[list(r)for r in rows];kinds=list(kinds)
    if not rows or type(minimum)is not int or minimum<1:raise ValueError('Positive fixed support')
    width=len(kinds)
    if not 1<=width<=16 or len(rows)>2048 or any(len(r)!=width for r in rows):raise ValueError('Bounded rectangular X:<=2048rows,<=16features')
    if any(k not in('numeric','categorical')for k in kinds):raise ValueError('Known X schema')
    bits=[];cuts=[]
    for j in range(min(4,width)):
        values=[r[j]for r in rows]
        def missing(v):return v is None or isinstance(v,float)and math.isnan(v)
        present=[v for v in values if not missing(v)]
        if kinds[j]=='numeric':
            if any(isinstance(v,bool)or not isinstance(v,(int,float))or not math.isfinite(v)for v in present):raise ValueError('Finite numeric X')
            ordered=sorted(present);cut=ordered[(len(ordered)-1)//2]if ordered else None
            bit=[None if missing(v)else int(v>cut)for v in values]if cut is not None else[None]*len(rows)
        else:
            if any(not isinstance(v,(str,int,float,bool))or isinstance(v,float)and not math.isfinite(v)for v in present):raise ValueError('Typed categorical X')
            keys=[_digest(v)for v in present];freq=Counter(keys)
            cut=min(freq,key=lambda k:(-freq[k],k))if freq else None
            bit=[None if missing(v)else int(_digest(v)==cut)for v in values]if cut is not None else[None]*len(rows)
        bits.append(bit);cuts.append(cut)
    probes=[];excluded=[]
    for a in range(len(bits)):
        for b in range(a+1,len(bits)):
            cells=[[i for i in range(len(rows))if bits[a][i]is not None and bits[b][i]is not None and 2*bits[a][i]+bits[b][i]==c]for c in range(4)]
            support=list(map(len,cells))
            if min(support)<minimum:
                excluded.append(dict(features=[a,b],support=support,reason='INSUFFICIENT_FIXED_CELL_SUPPORT'));continue
            weights=[0.]*len(rows)
            for sign,ids in zip((1.,-1.,-1.,1.),cells):
                for i in ids:weights[i]=sign/(4*len(ids))
            probes.append(dict(features=[a,b],support=support,weights=weights,
                weight_norm=math.sqrt(math.fsum(v*v for v in weights))))
    # JSON representation of NaN is prohibited; missing values have a unique token.
    canonical=[[None if isinstance(v,float)and math.isnan(v)else v for v in r]for r in rows]
    return dict(schema=POLICY,rows=len(rows),width=width,kinds=kinds,cuts=cuts,minimum=minimum,
        X_sha256=_digest(canonical),geometry_X_only=True,probes=probes,excluded=excluded)

def train_geometry(table):
    """Decode compact category codes using X-only source vocabulary,not codes.

    Code0 is missing,not a legitimate category. Geometry and a caller's unit
    contract bind the decoded TRAIN subset;no SEARCH rows or targets are read.
    """
    if len(table)>2048 or not 1<=table.width<=16:raise ValueError('Bounded TRAIN geometry')
    columns=[]
    for j,kind in enumerate(table.kinds):
        values=list(table.column(j))
        if kind=='categorical':values=[None if v==0 else json.loads(table.vocab[j][v-1])[1]for v in values]
        columns.append(values)
    rows=[[column[i]for column in columns]for i in range(len(columns[0]))]
    return freeze_geometry(rows,list(table.kinds),minimum=8)

def _targets(y,task):
    if task not in('regression','binary','multiclass'):raise ValueError('Known task')
    if task=='regression':
        out=np.asarray(y,dtype=float).reshape(-1,1)
    else:
        if any(type(v)is not int or v<0 for v in y):raise ValueError('Encoded integer classes')
        classes=sorted(set(y))
        if classes!=list(range(len(classes)))or not 2<=len(classes)<=32 or task=='binary'and len(classes)!=2:raise ValueError('Complete encoded class roster,<=32classes')
        out=np.eye(len(classes),dtype=float)[np.asarray(y,dtype=int)]
    if not np.isfinite(out).all():raise ValueError('Finite target vectors')
    return out

def _predictions(p,task,classes):
    p=np.asarray(p,dtype=float)
    if task=='binary':p=np.column_stack((1-p,p))if p.ndim==1 else p
    if task=='regression':p=p.reshape(-1,1)
    if p.ndim!=2 or p.shape[1]!=classes or not np.isfinite(p).all():raise ValueError('Prediction shape')
    if task!='regression'and(np.any(p<0)or np.any(p>1)or not np.allclose(p.sum(axis=1),1.,atol=1e-12,rtol=0)):raise ValueError('Probability simplex')
    return p

def _weights(geometry):
    return np.asarray([p['weights']for p in geometry['probes']],float)

def max_statistic(geometry,target_vectors,*,orders=None):
    """Same ordered contractions in bounded batches;no statistic or tie change."""
    z=np.asarray(target_vectors,float);w=_weights(geometry)
    if orders is None:orders=np.arange(len(z))[None,:]
    if not geometry['probes']:return np.zeros(len(orders))
    centered=z-z.mean(axis=0)
    scale=math.sqrt(float(np.mean(np.sum(centered*centered,axis=1))))
    if scale==0:return np.zeros(len(orders))
    w=w/np.asarray([p['weight_norm']for p in geometry['probes']])[:,None]
    orders=np.asarray(orders,dtype=int)
    result=np.empty(len(orders),dtype=float)
    for start in range(0,len(orders),WORKSPACE_BATCH):
        stop=min(start+WORKSPACE_BATCH,len(orders))
        contrasts=np.einsum('qn,bnk->bqk',w,centered[orders[start:stop]],optimize=False)
        result[start:stop]=np.max(np.sqrt(np.sum(contrasts*contrasts,axis=2))/scale,axis=1)
    return result

def _assumptions(contract,geometry):
    if not isinstance(contract,dict):return 'NO_UNIT_ASSUMPTION_CONTRACT'
    if contract.get('role')!='TRAIN':return 'DIAGNOSTIC_ROLE_NOT_TRAIN'
    if contract.get('independent_exchangeable_original_units')is not True:return 'DEPENDENCE_OR_EXCHANGEABILITY_UNRESOLVED'
    ids=contract.get('unit_ids',[])
    if len(ids)!=geometry['rows']or any(not isinstance(v,str)or not v for v in ids)or len(set(ids))!=len(ids):return 'REPEATED_OR_UNKNOWN_ORIGINAL_UNITS'
    if contract.get('X_sha256')!=geometry['X_sha256']or contract.get('roster_sha256')!=_digest(ids):return 'UNIT_OR_X_BINDING_MISMATCH'
    evidence=contract.get('basis',[])
    if not evidence or any(not isinstance(v,dict)or not isinstance(v.get('sha256'),str)or len(v['sha256'])!=64 for v in evidence):return 'MISSING_ASSUMPTION_PROVENANCE'
    return None

def target_certificate(geometry,y,task,contract):
    """Monte Carlo global-null p-value, conditional on stated unit assumptions."""
    reason=_assumptions(contract,geometry)
    base=dict(schema=POLICY,geometry_sha256=_digest(geometry),target_sha256=_digest(list(y)),task=task,
        alpha=ALPHA,permutations=PERMUTATIONS,seed=SEED,expected_gain=None,future_risk=None,
        assumptions='User-supplied independent/exchangeable original units under global target null;not established by identifiers',
        scope='Global-null conditional association of fixed contrasts only;not partial-null interaction,transfer,or refit-benefit evidence')
    if reason or not geometry['probes']:
        return dict(base,status='UNKNOWN',reason=reason or'NO_SUPPORTED_FIXED_PROBES',p_value=None,supported=False)
    z=_targets(list(y),task)
    if len(z)!=geometry['rows']:raise ValueError('Target roster mismatch')
    rng=np.random.default_rng(SEED)
    orders=np.vstack([np.arange(len(z))]+[rng.permutation(len(z))for _ in range(PERMUTATIONS)])
    statistics=max_statistic(geometry,z,orders=orders)
    p=float(np.count_nonzero(statistics>=statistics[0])/len(statistics))
    return dict(base,status='CONDITIONAL_ASSOCIATION'if p<=ALPHA else'INSUFFICIENT_TARGET_EVIDENCE',
        p_value=p,observed_statistic=float(statistics[0]),supported=p<=ALPHA,
        reason='Fixed max statistic;all ties counted against rejection;unchanged finite exploration when unsupported')

def decompose(geometry,y,parent_prediction,oof_prediction,task):
    z=_targets(list(y),task);p=_predictions(parent_prediction,task,z.shape[1]);o=_predictions(oof_prediction,task,z.shape[1])
    if p.shape!=z.shape or o.shape!=z.shape:raise ValueError('Aligned prediction rows')
    w=_weights(geometry)
    if not geometry['probes']:return []
    target=w@z;parent=w@p;oof=w@o;residual=w@(z-o)
    actual_residual=w@(z-p);OOF_parent_difference=w@(o-p)
    return [dict(features=pr['features'],target_contrast=target[j].tolist(),parent_contrast=parent[j].tolist(),
        OOF_contrast=oof[j].tolist(),residual_contrast=residual[j].tolist(),
        actual_parent_residual_contrast=actual_residual[j].tolist(),
        OOF_minus_actual_parent_contrast=OOF_parent_difference[j].tolist(),
        linear_identity_error=float(np.max(np.abs(residual[j]-(target[j]-oof[j])))),
        interpretation='Residual structure can arise from target association or parent prediction error;neither establishes future refit utility')for j,pr in enumerate(geometry['probes'])]

class TargetEvidenceIntrospection(OpportunityIntrospection):
    """Opt-in adapter;reuses original learner,bank,capacity,SEARCH and rollback."""
    def __init__(self,*,unit_contract,strategy='guided',ablate_P1=False,candidate_observer=None,exact_refit_equivalence=False):
        super().__init__(strategy=strategy,ablate_P1=ablate_P1,candidate_observer=candidate_observer,exact_refit_equivalence=exact_refit_equivalence)
        self.unit_contract=copy.deepcopy(unit_contract);self.target_geometry=None;self.target_cache={}
    def diagnose(self,parent,oof,folds,pending,table,y,res):
        super().diagnose(parent,oof,folds,pending,table,y,res)
        from .scalable import digest
        with self._timed():
            outputs=len(oof[0])if parent.task=='multiclass'else 2 if parent.task=='binary'else 1
            if res is not None:
                res.reserve(len(y)*(table.width*64+(PERMUTATIONS+1)*8+WORKSPACE_BATCH*outputs*8+128)+524288,
                            'Bounded conditional target-evidence permutation workspace')
                res.check()
            geo=train_geometry(table)
            if self.target_geometry is None:self.target_geometry=geo
            elif geo!=self.target_geometry:raise ValueError('TRAIN geometry changed across accepted generations')
            key=_digest(dict(geometry=geo,y=list(y),task=parent.task,contract=self.unit_contract))
            reuse=key in self.target_cache
            if not reuse:self.target_cache[key]=target_certificate(geo,list(y),parent.task,self.unit_contract)
            certificate=copy.deepcopy(self.target_cache[key]);identity=digest(parent.packet())
            profile=self.parents[identity]['profile'];old=profile['operator_interaction_witness']
            decomposition=decompose(geo,list(y),self.parents[identity]['prediction'],oof,parent.task)
            residual_direction=any(v!=0. for probe in decomposition for v in probe['residual_contrast'])
            record=dict(certificate=certificate,reused_target_information=reuse,
                new_independent_labels_after_P1=0,decomposition=decomposition,
                tested_residual_direction_nonzero=residual_direction,
                stalled_scalar_tree_roots=old['stalled_scalar_tree_roots'],two_step_capacity=old['two_step_capacity'],
                mechanism_supported=certificate['supported']and residual_direction and old['two_step_capacity']and old['stalled_scalar_tree_roots']>0,
                expected_gain=None,scope='Operator applicability plus conditional target evidence;not learned utility')
            root=next(iter(self.parents));root_prediction=self.parents[root]['prediction']
            current=_predictions(self.parents[identity]['prediction'],parent.task,outputs)
            initial=_predictions(root_prediction,parent.task,outputs)
            record['parent_information']=dict(actual_parent_sha256=identity,initial_parent_sha256=root,
                same_target_certificate_reused=reuse,new_independent_target_labels=0,
                prediction_delta_energy_from_initial=float(np.mean(np.sum((current-initial)**2,axis=1))),
                delta_definition='Mean squared change of prediction vectors on the same TRAIN rows;descriptive,not a benefit estimate',
                structural_information=copy.deepcopy(profile.get('generation_information')),
                future_utility=None)
            profile['target_association_evidence']=record
            self.records.append(dict(stage='PRE_NOMINATION_TARGET_EVIDENCE',parent=identity,evidence=record))
            if res is not None:res.check()
    def nomination_witness(self,profile):
        return profile.get('target_association_evidence',{})
    def nominate(self,parent,pending,legacy_order,generation):
        result=super().nominate(parent,pending,legacy_order,generation)
        row=self.records[-1];profile=self.parents.get(row['profile_parent_used'],{}).get('profile',{})
        witness=self.nomination_witness(profile)
        row['policy']=POLICY
        row['reason']='X-only conditional target association and actual greedy stall'if self.strategy=='guided'and witness.get('mechanism_supported')else'No supported target certificate;preserve finite baseline exploration'
        row['uncertainty']='Global exchangeability-null certificate only;future utility not identified'
        row['decision_trace']=dict(actual_parent_sha256=row['parent'],diagnostic_parent_sha256=row['profile_parent_used'],
            actual_parent_diagnosis_available=bool(witness),
            uses_actual_parent_diagnosis=bool(witness)and row['parent']==row['profile_parent_used'],P1_ablation=self.ablate_P1,
            diagnosis_role='TRAIN_PLUS_CONDITIONAL_OOF',labels_new_since_initial_diagnosis=0,
            target_certificate_status=witness.get('certificate',{}).get('status','UNKNOWN'),
            information=copy.deepcopy(witness.get('parent_information')),
            proposed_programs=list(row['order']),predicted_work=copy.deepcopy(row['predicted_work']),
            expected_future_benefit=None,probability_of_future_regression=None,
            decision_authority='Nomination only;unchanged actual fitted SEARCH accepts or rolls back',
            abstention='Unsupported diagnostic evidence preserves finite baseline exploration;it does not force keeping the parent',
            adaptive_direct='Same accepted program,diagnosis and budget can reproduce this exact process')
        for candidate in row['evidence']:
            candidate['direction']='CONDITIONAL_TARGET_ASSOCIATION'if candidate['choice']=='growth_policy:lookahead'and witness.get('mechanism_supported')else'NOT_IDENTIFIED'
        return result
    def receipt(self):
        result=super().receipt();result['mechanism_policy']['target_policy']=dict(id=POLICY,alpha=ALPHA,
            permutations=PERMUTATIONS,seed=SEED,certificates=len(self.target_cache),utility_forecast_qualified=False,
            witnesses=[copy.deepcopy(r)for r in self.records if r['stage']=='PRE_NOMINATION_TARGET_EVIDENCE'])
        return result
