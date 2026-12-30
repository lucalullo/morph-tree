"""Versioned admission candidates in shadow mode;never replace historical SEARCH.

Bounded confidence requires independent units, a precommitted finite program
catalog and a valid population contrast envelope. A normal CR1 interval is only
a working approximation. Neither reconstructs information absent from the data.
"""
from dataclasses import dataclass,asdict
from statistics import NormalDist,mean
from time import perf_counter,process_time
import hashlib,json,math

SCHEMA='MORPHTREE_ADMISSION_POLICY_1'
SHADOW='MORPHTREE_ADMISSION_SHADOW_1'
KINDS=('historical','support_delete_one','paired_cr1','bounded_catalog','asymmetric_working')

def _working_risk(mu,se,margin,harm_ratio):
    """The existing working-normal costs;not a calibrated posterior."""
    shift=mu-margin
    if se==0:positive=max(shift,0.);negative=max(-shift,0.)
    else:
        t=shift/se;density=math.exp(-.5*t*t)/math.sqrt(2*math.pi)
        positive=max(0.,se*density+shift*NormalDist().cdf(t));negative=max(0.,se*density-shift*NormalDist().cdf(-t))
    return positive,negative,harm_ratio*negative

def experimental_evidence_roles(generation,strategy='reused_search'):
    """Explicit offline evidence schedules,never change ordinary SEARCH.

    The two fresh-P2 schedules consult the same additional128 W2labels.
    Their P1decision is identical. No alternate parent or missing-role fallback
    is permitted. Current fit() does not automatically acquire such a block.
    """
    if type(generation)is not int or generation not in(1,2):raise ValueError('This experimental schedule covers exactly P1/P2')
    if strategy not in('reused_search','combined_fresh_P2','fresh_only_P2'):raise ValueError('Known explicit evidence schedule required')
    if generation==1 or strategy=='reused_search':return('SEARCH',)
    return('SEARCH','W2')if strategy=='combined_fresh_P2'else('W2',)

def _sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

@dataclass(frozen=True)
class AdmissionPolicy:
    kind:str='paired_cr1'
    alpha:float=.05
    maximum_comparisons:int=12
    harm_ratio:float=1.
    def __post_init__(self):
        if self.kind not in KINDS or type(self.maximum_comparisons)is not int or not 1<=self.maximum_comparisons<=1000000:raise ValueError('Known bounded admission policy required')
        if not 0<self.alpha<.5 or not math.isfinite(self.alpha)or not math.isfinite(self.harm_ratio)or self.harm_ratio<=0:raise ValueError('Finite explicit risk/alpha required')
    def packet(self):return dict(schema=SCHEMA,**asdict(self))

def evaluate(parent_losses,child_losses,groups,policy,*,changed=None,weights=None,independent_units=False,
             population_bounds=None,bounds_basis=None,frozen_catalog=False):
    """Return ACCEPT/REJECT/INCONCLUSIVE;inconclusive retains the parent.

    Bounds cover population row contrasts,not just observed labels or contexts.
    Arbitrarily estimated bounds cannot certify this candidate. Reusing adaptive
    evaluations is covered only for a catalog frozen before their labels.
    """
    if type(policy)is not AdmissionPolicy:raise ValueError('Exact versioned policy required')
    n=len(parent_losses)
    if not n or len(child_losses)!=n or len(groups)!=n:raise ValueError('Aligned nonempty paired observations required')
    if any(not math.isfinite(v)or v<0 for values in(parent_losses,child_losses)for v in values):raise ValueError('Finite nonnegative paired losses required')
    if any(type(g)is not str or not g for g in groups):raise ValueError('Explicit original-unit identifiers required')
    if changed is not None and(len(changed)!=n or any(type(v)is not bool for v in changed)):raise ValueError('Aligned label-free prediction difference mask required')
    ds=[a-b for a,b in zip(parent_losses,child_losses)]
    if any(not math.isfinite(v)for v in ds):raise ValueError('Representable paired contrasts required')
    if weights is None:
        ws=[1./n]*n;mu=mean(ds);parent=mean(parent_losses)
    else:
        if len(weights)!=n or any(not math.isfinite(w)or w<=0 for w in weights):raise ValueError('Aligned finite positive weights required')
        scale=max(weights);scaled=[w/scale for w in weights]
        if any(w==0 for w in scaled):raise ValueError('Relative weights not representable;do not silently drop observations')
        total=math.fsum(scaled);ws=[w/total for w in scaled]
        if any(w==0 for w in ws):raise ValueError('Normalized weights not representable;do not silently drop observations')
        mu=math.fsum(w*x for w,x in zip(ws,ds));parent=math.fsum(w*x for w,x in zip(ws,parent_losses))
    mass={};totals={};active=set()
    for i,(g,w,d)in enumerate(zip(groups,ws,ds)):
        mass[g]=mass.get(g,0.)+w;totals[g]=totals.get(g,0.)+w*d
        if changed is not None and changed[i]:active.add(g)
    G=len(mass);effective=1./math.fsum(w*w for w in mass.values())
    margin=1e-4*max(1.,abs(parent));point=mu>margin
    se=None if G<2 else math.hypot(*(totals[g]-mass[g]*mu for g in mass))*math.sqrt(G/(G-1))
    if se is not None and not math.isfinite(se):se=None
    deleted=[]
    if G>1:
        for g,weight in mass.items():
            if weight<=.5:
                deleted.append((mu-totals[g])/(1-weight))
            else:
                # The dominant share can round to one. Re-normalize its
                # complement directly so smaller groups still have a voice.
                remaining=math.fsum(w for group,w in zip(groups,ws)if group!=g)
                deleted.append(math.fsum((w/remaining)*d for group,w,d in zip(groups,ws,ds)if group!=g))
    result=dict(schema='MORPHTREE_ADMISSION_RESULT_1',policy=policy.packet(),rows=n,groups=G,effective_groups=effective,
        affected_prediction_rows=None if changed is None else sum(changed),affected_groups=None if changed is None else len(active),
        gain=mu,parent_loss=parent,child_loss=mean(child_losses)if weights is None else math.fsum(w*x for w,x in zip(ws,child_losses)),
        margin=margin,se=se,lower=None,upper=None,state='INCONCLUSIVE',action='ROLLBACK',reason='INSUFFICIENT_INFORMATION',
        lower_delete_one_group=min(deleted)if deleted else None,finite_sample_guarantee=False,
        weighted_target=weights is not None,SEARCH_replacement=False)
    def choose(state,reason):result.update(state=state,action='ACCEPT'if state=='ACCEPT'else'ROLLBACK',reason=reason);return result
    if policy.kind=='historical':return choose('ACCEPT'if point else'INCONCLUSIVE','HISTORICAL_POINT_RULE_SHADOW')
    if not independent_units:return choose('INCONCLUSIVE','INDEPENDENT_UNIT_CONTRACT_MISSING')
    if policy.kind=='support_delete_one':
        return choose('ACCEPT'if point and G>=2 and deleted and min(deleted)>margin else'INCONCLUSIVE','POINT_AND_DELETE_ONE_UNIT_STABILITY')
    if policy.kind=='bounded_catalog':
        if not frozen_catalog:return choose('INCONCLUSIVE','CATALOG_NOT_FROZEN_BEFORE_EVALUATION_LABELS')
        if population_bounds is None or not bounds_basis:return choose('INCONCLUSIVE','POPULATION_CONTRAST_ENVELOPE_MISSING')
        if len(population_bounds)!=2:raise ValueError('Population contrast interval required')
        lo,hi=population_bounds
        if not math.isfinite(lo)or not math.isfinite(hi)or lo>hi or any(not lo<=d<=hi for d in ds):raise ValueError('Declared population bound violated;do not widen it from outcomes')
        radius=(hi-lo)*math.sqrt(.5*math.log(2*policy.maximum_comparisons/policy.alpha)*math.fsum(w*w for w in mass.values()))
        if not math.isfinite(radius):return choose('INCONCLUSIVE','CONTRAST_RADIUS_NOT_REPRESENTABLE')
        result.update(lower=max(lo,mu-radius),upper=min(hi,mu+radius),finite_sample_guarantee=True,
            population_contrast_bounds=[lo,hi],independent_original_units=True,precommitted_finite_catalog=True,
            guarantee_scope='Weighted Hoeffding and union bound for the declared independent units,valid population envelope and frozen finite comparisons;not arbitrary adaptive proposals or distribution shift.',bounds_basis=bounds_basis)
    else:
        if se is None:return choose('INCONCLUSIVE','CLUSTER_VARIANCE_NOT_IDENTIFIABLE_OR_REPRESENTABLE')
        # Invert the small tail directly;1-alpha can round to one.
        z=-NormalDist().inv_cdf(policy.alpha/(2*policy.maximum_comparisons));radius=z*se
        if not math.isfinite(radius)or not math.isfinite(mu-radius)or not math.isfinite(mu+radius):return choose('INCONCLUSIVE','WORKING_INTERVAL_NOT_REPRESENTABLE')
        result.update(lower=mu-radius,upper=mu+radius,guarantee_scope='Working CR1 normal interval;small-unit coverage is unqualified,not a finite-sample bound.')
        if policy.kind=='asymmetric_working':
            positive,negative,accept_cost=_working_risk(mu,se,margin,policy.harm_ratio);retain_cost=positive
            if not math.isfinite(accept_cost)or not math.isfinite(retain_cost):return choose('INCONCLUSIVE','WORKING_RISK_COST_NOT_REPRESENTABLE')
            result.update(working_expected_harm=negative,working_missed_gain=positive,
                accept_loss=accept_cost,retain_loss=retain_cost,risk_model='Working Normal(gain,CR1_SE^2),not a calibrated posterior;training already spent is sunk.')
            return choose('ACCEPT'if accept_cost<retain_cost else'INCONCLUSIVE','ASYMMETRIC_WORKING_RISK_CHOICE')
    if result['lower']>margin:return choose('ACCEPT','LOWER_BENEFIT_EXCEEDS_UNCHANGED_MARGIN')
    if result['upper']<0:return choose('REJECT','NEGATIVE_BENEFIT_SUPPORTED_IN_DECLARED_SCOPE')
    return choose('INCONCLUSIVE','GAIN_SIGN_OR_MARGIN_UNRESOLVED')

class AdmissionShadow:
    """One-attempt diagnostic contract;does not control model acceptance."""
    def __init__(self,policy,source_units,*,independent_units=False,basis='',population_bounds=None,bounds_basis=None,frozen_catalog=False):
        if type(policy)is not AdmissionPolicy or type(independent_units)is not bool or type(frozen_catalog)is not bool:raise ValueError('Explicit shadow policy/unit contract required')
        self.policy=policy;self.source_units=tuple(source_units)
        if not self.source_units or any(type(g)is not str or not 0<len(g)<=256 for g in self.source_units):raise ValueError('Bounded original source-unit identifiers required')
        if independent_units and not basis:raise ValueError('Independence must have a documented basis')
        self.independent_units=independent_units;self.basis=basis;self.population_bounds=population_bounds;self.bounds_basis=bounds_basis;self.frozen_catalog=frozen_catalog
        self.consumed=False;self.groups=None;self.seen=set()
    def bind(self,train_indices,search_indices,rows):
        if self.consumed:raise ValueError('Admission shadow session consumed;reattach current source units before another fit')
        if len(self.source_units)!=rows:raise ValueError('Admission shadow units do not align with this input')
        self.consumed=True
        train={self.source_units[i]for i in train_indices};search={self.source_units[i]for i in search_indices}
        self.groups=tuple(self.source_units[i]for i in search_indices)
        self.overlap=bool(train&search)
        return self
    def assess(self,parent_losses,child_losses,*,changed,context):
        start=perf_counter(),process_time()
        if self.groups is None:raise ValueError('Bind shadow to actual roles before evaluation')
        key=(context['parent_model_sha256'],context['child_model_sha256'],context['generation'])
        if key in self.seen:raise ValueError('Repeated shadow comparison is not new evidence')
        self.seen.add(key)
        result=evaluate(parent_losses,child_losses,self.groups,self.policy,changed=changed,
            independent_units=self.independent_units and not self.overlap,population_bounds=self.population_bounds,
            bounds_basis=self.bounds_basis,frozen_catalog=self.frozen_catalog)
        if len(self.seen)>self.policy.maximum_comparisons:result.update(state='INCONCLUSIVE',action='ROLLBACK',reason='DECLARED_COMPARISON_BUDGET_EXHAUSTED',finite_sample_guarantee=False)
        result['decision_cost_wall_CPU_s']=[perf_counter()-start[0],process_time()-start[1]]
        payload=dict(schema=SHADOW,context=dict(context),unit_roster_sha256=_sha(self.groups),training_unit_overlap=self.overlap,
            independence_basis=self.basis,result=result,historical_decision_unchanged=True)
        validate_shadow(payload,context);return payload

def validate_shadow(payload,context):
    fields={'schema','context','unit_roster_sha256','training_unit_overlap','independence_basis','result','historical_decision_unchanged'}
    if type(payload)is not dict or set(payload)!=fields or payload['schema']!=SHADOW or payload['context']!=context or payload['historical_decision_unchanged']is not True:raise ValueError('Exact matching shadow receipt required')
    h=payload['unit_roster_sha256']
    if type(h)is not str or len(h)!=64 or any(c not in'0123456789abcdef'for c in h):raise ValueError('Original-unit identity required')
    result=payload['result']
    if type(result)is not dict or result.get('schema')!='MORPHTREE_ADMISSION_RESULT_1' or result.get('state')not in('ACCEPT','REJECT','INCONCLUSIVE')or result.get('action')!=('ACCEPT'if result['state']=='ACCEPT'else'ROLLBACK'):raise ValueError('Known finite shadow decision required')
    config=result['policy']
    if type(config)is not dict or set(config)!={'schema','kind','alpha','maximum_comparisons','harm_ratio'}or config['schema']!=SCHEMA:raise ValueError('Known shadow policy version required')
    AdmissionPolicy(**{k:v for k,v in config.items()if k!='schema'})
    if result.get('finite_sample_guarantee')is True:
        if (config['kind']!='bounded_catalog'or payload['training_unit_overlap']is not False or not payload['independence_basis']
                or result.get('independent_original_units')is not True or result.get('precommitted_finite_catalog')is not True
                or len(result.get('population_contrast_bounds',[]))!=2):raise ValueError('Bounded guarantee requires its declared sampling/catalog/envelope contracts')
    _validate_shadow_decision(result)
    # JSON rejects NaN/Inf recursively. No executable text or fitted data enters
    # this bounded receipt. Its outer operation hash binds the exact context.
    if len(json.dumps(payload,allow_nan=False).encode())>65536:raise ValueError('Bounded shadow decision receipt required')

def _validate_shadow_decision(result):
    """Validate decision algebra from recorded summaries,not their statistics.

    The receipt chain binds these summaries;without paired rows this cannot
    independently establish the authenticity of the estimated gain or SE.
    """
    reason=result.get('reason');kind=result['policy']['kind'];mu=result.get('gain');margin=result.get('margin');parent=result.get('parent_loss')
    if any(type(v)not in(int,float)or not math.isfinite(v)for v in(mu,margin,parent))or parent<0 or margin!=1e-4*max(1.,abs(parent)):
        raise ValueError('Finite shadow gain and unchanged historical margin required')
    failure={'INDEPENDENT_UNIT_CONTRACT_MISSING','CATALOG_NOT_FROZEN_BEFORE_EVALUATION_LABELS','POPULATION_CONTRAST_ENVELOPE_MISSING',
        'CONTRAST_RADIUS_NOT_REPRESENTABLE','CLUSTER_VARIANCE_NOT_IDENTIFIABLE_OR_REPRESENTABLE','WORKING_INTERVAL_NOT_REPRESENTABLE',
        'WORKING_RISK_COST_NOT_REPRESENTABLE','DECLARED_COMPARISON_BUDGET_EXHAUSTED'}
    if reason in failure:expected='INCONCLUSIVE'
    elif kind=='historical'and reason=='HISTORICAL_POINT_RULE_SHADOW':expected='ACCEPT'if mu>margin else'INCONCLUSIVE'
    elif kind=='support_delete_one'and reason=='POINT_AND_DELETE_ONE_UNIT_STABILITY':
        lower=result.get('lower_delete_one_group')
        expected='ACCEPT'if mu>margin and result.get('groups',0)>=2 and lower is not None and lower>margin else'INCONCLUSIVE'
    elif kind=='asymmetric_working'and reason=='ASYMMETRIC_WORKING_RISK_CHOICE':
        se=result.get('se')
        if type(se)not in(int,float)or not math.isfinite(se)or se<0:raise ValueError('Representable nonnegative shadow SE required')
        positive,negative,accept=_working_risk(mu,se,margin,result['policy']['harm_ratio'])
        if(result.get('working_missed_gain'),result.get('working_expected_harm'),result.get('retain_loss'),result.get('accept_loss'))!=(positive,negative,positive,accept):
            raise ValueError('Shadow risk costs contradict the recorded gain and uncertainty')
        expected='ACCEPT'if accept<positive else'INCONCLUSIVE'
    elif kind in('paired_cr1','bounded_catalog')and reason in('LOWER_BENEFIT_EXCEEDS_UNCHANGED_MARGIN','NEGATIVE_BENEFIT_SUPPORTED_IN_DECLARED_SCOPE','GAIN_SIGN_OR_MARGIN_UNRESOLVED'):
        lo,hi=result.get('lower'),result.get('upper')
        if any(type(v)not in(int,float)or not math.isfinite(v)for v in(lo,hi))or lo>hi:raise ValueError('Ordered finite shadow interval required')
        if kind=='paired_cr1':
            se=result.get('se')
            if type(se)not in(int,float)or not math.isfinite(se)or se<0:raise ValueError('Finite working SE required')
            radius=-NormalDist().inv_cdf(result['policy']['alpha']/(2*result['policy']['maximum_comparisons']))*se
            if(lo,hi)!=(mu-radius,mu+radius):raise ValueError('Shadow interval contradicts its recorded gain and SE')
        expected='ACCEPT'if lo>margin else'REJECT'if hi<0 else'INCONCLUSIVE'
        expected_reason={'ACCEPT':'LOWER_BENEFIT_EXCEEDS_UNCHANGED_MARGIN','REJECT':'NEGATIVE_BENEFIT_SUPPORTED_IN_DECLARED_SCOPE','INCONCLUSIVE':'GAIN_SIGN_OR_MARGIN_UNRESOLVED'}[expected]
        if reason!=expected_reason:raise ValueError('Shadow interval and reason disagree')
    else:raise ValueError('Known shadow decision algebra required')
    if result['state']!=expected:raise ValueError('Shadow verdict contradicts its recorded decision evidence')
