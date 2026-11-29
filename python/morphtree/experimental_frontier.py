"""Opt-in local applicability of the existing lookahead operator.

No new learner,split rule,utility threshold or SEARCH decision. The historical
target policy is retained. This separate hypothesis inspects actual P1 leaves
where the existing native fallback can still execute;it is not a transfer test.
"""
from collections import Counter
import copy,math
from .experimental_target_evidence import TargetEvidenceIntrospection
from .experimental_opportunities import FixedOrderIntrospection

POLICY='PRIVATE_CURRENT_PARENT_LOCAL_FRONTIER_1'
MAXIMUM_SITES=128

def probe_cut(values,*,categorical,root):
    """X-only legal root inventory of the actual native fallback."""
    ordered=sorted(set(values))
    if len(ordered)<2:return None
    allowed=sorted({ordered[min(len(ordered)-1,k*len(ordered)//4)]for k in range(4)})if root else ordered
    if categorical:
        counts=Counter(values)
        return min(allowed,key=lambda value:(-counts[value],value))
    allowed=[value for value in allowed if value<ordered[-1]]
    return min(allowed,key=lambda value:(abs(2*sum(v<=value for v in values)-len(values)),value))if allowed else None

def growth_order_certificate(parent,candidate):
    """Sufficient functional refit equivalence under an unbinding leaf budget.

Every legal node can be expanded. Reordering a deterministic,node-local split
queue changes node indices,not terminal functions. This is not a proof for a
budget-truncated frontier,lookahead,atomic growth or unqualified backends.
"""
    from .backend import PythonBackend
    from .scalable_backend import ScalableBackend
    g=parent.genome;p=parent.params
    base=dict(status='UNKNOWN',functional_equivalence=False,capacity=dict(depth=p.max_depth,leaves=p.max_leaves),
        scope='Same reference full-row/all-feature Boost,seed,parameters and preprocessing;no native-C qualification')
    if parent.family!='boost'or len(parent.models)!=1 or type(parent.models[0].backend)not in(PythonBackend,ScalableBackend):return base
    before,after=g.to_dict(),candidate.to_dict()
    differences={k for k in before.keys()|after.keys()if before.get(k)!=after.get(k)}
    if differences!={'growth_policy'}or{g.growth_policy,candidate.growth_policy}!={'leafwise','depthwise'}:return base
    if p.row_fraction!=1. or p.feature_fraction!=1. or g.sample_policy!='uniform'or g.error_policy!='none':return base
    if p.max_depth>12 or p.max_leaves<(1<<p.max_depth):return base
    return dict(base,status='PROVED_FUNCTIONAL_REFIT_EQUIVALENCE',functional_equivalence=True,
        reason='At most2**depth terminal nodes;leafbudget cannot truncate either queue. Same local histograms,leaf responses and sequential boosting updates.',
        node_index_identity=False,utility=None)

def local_frontier(parent,view,y,oof,folds,*,check=lambda:None):
    """X-only local masks,then descriptive conditional-OOF residual contrasts."""
    p=parent.params;g=parent.genome
    base=dict(policy=POLICY,status='UNKNOWN',sites=[],mechanism_supported=False,expected_gain=None,
        uncertainty='Conditional OOF folds are correlated;local contrasts are selected diagnostics,not p-values or future utility',
        new_labels_after_P1=0,source_role='TRAIN_PLUS_EXISTING_CONDITIONAL_OOF')
    if (parent.family!='boost'or len(parent.models)!=1 or p.row_fraction!=1. or p.feature_fraction!=1.
            or g.growth_policy not in('leafwise','depthwise')or g.sample_policy!='uniform'or g.error_policy!='none'):
        return dict(base,reason='ACTUAL_GREEDY_FULL_ROW_PREFIX_NOT_AVAILABLE;retain finite baseline exploration')
    n=len(y);member=parent.models[0];trees=member.trees
    if len(view['route_keys'])!=n or any(len(r)!=len(trees)for r in view['route_keys']):raise ValueError('Actual full-parent routing required')
    if len(oof)!=n:raise ValueError('Aligned existing OOF required')
    if parent.task=='multiclass':
        k=len(oof[0]);residual=[[int(yy==c)-row[c]for c in range(k)]for yy,row in zip(y,oof)]
    else:residual=[[yy-row]for yy,row in zip(y,oof)];k=1
    bins=view['bins'];width=view['features'];minimum=p.min_samples_leaf;sites=[]
    if not 1<=width<=16:return dict(base,reason='Bounded local feature inventory exceeded;retain baseline exploration')
    # Native fallback roots use first4features,while child splits can use all
    # sampled features. Checking only first4xfirst4 misses real native choices.
    pairs=sorted({(min(a,b),max(a,b))for a in range(min(4,width))for b in range(width)if a!=b})
    for t,tree in enumerate(trees):
        check();leaf_count=sum(node.is_leaf for node in tree.nodes);spare=p.max_leaves-leaf_count
        if spare<2:continue
        for leaf,node in enumerate(tree.nodes):
            if not node.is_leaf or node.depth+2>p.max_depth:continue
            region=[i for i,route in enumerate(view['route_keys'])if route[t]==leaf]
            if len(region)<4*minimum:continue
            if len(sites)>=MAXIMUM_SITES:
                return dict(base,reason='BOUNDED_LOCAL_DIAGNOSTIC_WORKSPACE;no partial maximum used for nomination',
                    inspected_prefix_sites=len(sites))
            # If a greedy tree ended with spare leaves,these expandable leaves
            # were not left behind merely because another leaf won the queue.
            bits=[];cuts=[]
            for j in range(width):
                categorical=parent.encoder.columns[j]['kind']=='categorical'
                missing=member.backend.nominal_sizes.get(j,-1)+1 if categorical else 0
                values=[bins[i][j]for i in region if bins[i][j]!=missing]
                cut=probe_cut(values,categorical=categorical,root=j<4)
                cuts.append(cut)
                bits.append({i:None if bins[i][j]==missing or cut is None else int(bins[i][j]==cut)if categorical else int(bins[i][j]>cut)for i in region})
            probes=[]
            for a,b in pairs:
                vectors=[];supports=[]
                for held in folds:
                    check();cells=[[]for _ in range(4)]
                    for i in held:
                        if i in bits[a]and bits[a][i]is not None and bits[b][i]is not None:cells[2*bits[a][i]+bits[b][i]].append(i)
                    support=list(map(len,cells));supports.append(support)
                    if min(support)<minimum:continue
                    means=[[math.fsum(residual[i][c]/len(ids)for i in ids)for c in range(k)]for ids in cells]
                    vectors.append([math.fsum((means[0][c],-means[1][c],-means[2][c],means[3][c]))/4 for c in range(k)])
                products=[math.fsum(u*v for u,v in zip(vectors[i],vectors[j]))for i in range(len(vectors))for j in range(i+1,len(vectors))]
                supported=len(vectors)==len(folds)and bool(products)and min(products)>0
                probes.append(dict(features=[a,b],cuts=[cuts[a],cuts[b]],fold_cell_support=supports,
                    fold_residual_contrasts=vectors,replicated_direction=supported))
            sites.append(dict(scalar_tree=t,leaf=leaf,depth=node.depth,TRAIN_rows=len(region),remaining_leaves=spare,
                remaining_depth=p.max_depth-node.depth,greedy_stall_with_spare_budget=True,probes=probes,
                supported=any(row['replicated_direction']for row in probes)))
    return dict(base,status='OBSERVED_NATIVE_FRONTIER',sites=sites,
        eligible_inner_sites=sum(row['depth']>0 for row in sites),
        mechanism_supported=any(row['supported']for row in sites),
        reason='Actual terminal paths with two spare split slots/depth,not just constant roots;no claim of profitable refit')

class FrontierEvidenceIntrospection(TargetEvidenceIntrospection):
    """Keep the same finite bank;avoid proved duplicates and inspect P1 locally."""
    bank_scope='Separate opt-in current-parent frontier hypothesis;unchanged six-state bank and SEARCH,not predictively qualified'
    def pending(self,parent,genes,parent_identity,seen,original):
        values=super().pending(parent,genes,parent_identity,seen,original)
        return prune_equivalent(parent,values,self.records,parent_identity)
    def diagnose(self,parent,oof,folds,pending,table,y,res):
        super().diagnose(parent,oof,folds,pending,table,y,res)
        from .scalable import digest
        with self._timed():
            identity=digest(parent.packet());entry=self.parents[identity]
            outputs=len(oof[0])if parent.task=='multiclass'else 1
            pairs=6+4*max(0,table.width-4)
            if res is not None:res.reserve(len(y)*(256+outputs*48)+MAXIMUM_SITES*(8192+len(folds)*(outputs*64+96)*pairs),
                'Bounded local-frontier masks,residuals and recorded conditional contrasts')
            evidence=local_frontier(parent,entry['view'],list(y),list(oof),folds,check=res.check if res is not None else lambda:None)
            # The existing global-null certificate is not changed or promoted
            # into a conditional/local-utility significance test.
            target=entry['profile']['target_association_evidence']['certificate']
            evidence['certificate']=copy.deepcopy(target)
            evidence['parent_information']=copy.deepcopy(entry['profile']['target_association_evidence']['parent_information'])
            evidence['target_certificate_status']=target['status']
            evidence['local_direction_supported']=evidence['mechanism_supported']
            evidence['mechanism_supported']=evidence['mechanism_supported']and target['supported']
            entry['profile']['frontier_evidence']=evidence
            self.records.append(dict(stage='PRE_NOMINATION_LOCAL_FRONTIER',parent=identity,evidence=copy.deepcopy(evidence)))
    def nomination_witness(self,profile):return profile.get('frontier_evidence',{})
    def nominate(self,parent,pending,legacy_order,generation):
        result=super().nominate(parent,pending,legacy_order,generation);row=self.records[-1]
        row['policy']=POLICY
        row['reason']='Existing lookahead has a supported local greedy-frontier opportunity'if self.strategy=='guided'and self.nomination_witness(self.parents.get(row['profile_parent_used'],{}).get('profile',{})).get('mechanism_supported')else'No supported local operator witness;preserve finite exploration'
        row['decision_trace']['local_frontier_scope']='Native applicability and correlated-OOF hypothesis only;not an identified expected benefit'
        return result
    def receipt(self):return frontier_receipt(self,super().receipt())

def prune_equivalent(parent,values,records,parent_identity):
    """Shared X/label-free proof available equally to every research arm."""
    kept=[]
    for row in values:
        updates={row['gene']:row['value']}
        if row['gene']=='growth_policy'and parent.genome.growth_program:updates['growth_program']=()
        candidate=parent.genome.mutate(**updates);proof=growth_order_certificate(parent,candidate)
        if proof['functional_equivalence']:
            records.append(dict(stage='PRE_DIAGNOSIS_FUNCTIONAL_EXCLUSION',parent=parent_identity,
                choice=row['choice'],certificate=proof,SEARCH_used=False,labels_used=False))
        else:kept.append(row)
    return kept

class FrontierFixedOrderIntrospection(FixedOrderIntrospection):
    """Diagnosis-free control receives exactly the same semantic exclusions."""
    def pending(self,parent,genes,parent_identity,seen,original):
        return prune_equivalent(parent,super().pending(parent,genes,parent_identity,seen,original),self.records,parent_identity)
    def receipt(self):return frontier_receipt(self,super().receipt())

def frontier_receipt(adapter,result):
    result['mechanism_policy']['frontier_policy']=dict(id=POLICY,predictive_qualification=False,
        no_new_labels=True,proof_exclusions=[copy.deepcopy(row)for row in adapter.records if row['stage']=='PRE_DIAGNOSIS_FUNCTIONAL_EXCLUSION'],
        witnesses=[copy.deepcopy(row)for row in adapter.records if row['stage']=='PRE_NOMINATION_LOCAL_FRONTIER'])
    return result
