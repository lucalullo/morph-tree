"""Experimental reuse of the existing lookahead rule, never a new default.

The old two-bit bank has only one child from each accepted P1. This finite
six-state bank provides alternatives while retaining tree/leaf capacity.
The nomination hypothesis is mechanistic, uncalibrated and not a future-risk
guarantee: replicated conditional OOF interactions plus observed greedy stall.
"""
from collections import Counter
from dataclasses import asdict
import copy,math,random
from .experimental_introspection import MutationIntrospection
from .product_quality import executable_changes
from .config import validate_task_genome

BANK="PRIVATE_EXISTING_LOOKAHEAD_BANK_1"


def program_bank(genome,params,task,*,genes=("growth_policy","split_program")):
    from .scalable import digest
    values=[]
    if "growth_policy" in genes:
        if genome.growth_policy=="leafwise":values.extend([("growth_policy","depthwise"),("growth_policy","lookahead")])
        elif genome.growth_policy=="depthwise":values.append(("growth_policy","lookahead"))
    if "split_program" in genes and genome.split_program==("OBJECTIVE_GAIN",):values.append(("split_program",("OBJECTIVE_GAIN","BALANCE","MUL")))
    out=[]
    for gene,value in values:
        proposed=validate_task_genome(task,genome.mutate(**{gene:value}))
        change={gene:dict(before=getattr(genome,gene),after=value)}
        active,inactive=executable_changes(change,params)
        out.append(dict(gene=gene,value=value,choice=gene+":"+(value if isinstance(value,str) else "objective_balance"),
            program=digest(proposed.to_dict()),active=bool(active),inactive=inactive,
            capacity_change=False,primitive="Existing HistogramTree lookahead fallback" if value=="lookahead" else "Existing ordinary operator"))
    return out


def interaction_witness(parent,table,y,oof,folds,res,*,routing=None):
    """Signed held-fold residual contrasts; no new training or fitted weights.

    The checkerboard contrast removes constant and additive binary-cell means.
    Fold agreement is conditional evidence, not independent replication or a
    bound on future gain. There are at most six preregistered feature pairs.
    """
    if routing is None:
        encoded=parent.encoder.transform(table);member=parent.models[0];xb=member.backend.bin(member.binner,encoded)
    else:
        # The just-computed view is consumed within one diagnose() call. The
        # engine keeps this fitted parent/table immutable during that call.
        # Rehashing all weights here would exceed the saved binning cost.
        binding=routing.get("_binding")
        if not isinstance(binding,tuple) or len(binding)!=5 or binding[1:]!=(id(parent),id(table),len(table),table.width):
            raise ValueError("Routing-bin reuse requires the same actual parent and TRAIN table")
        if len(routing["bins"])!=len(table) or any(len(row)!=table.width for row in routing["bins"]):
            raise ValueError("Incomplete diagnostic bin view")
        xb=None
    width=min(4,table.width);bits=[]
    for j in range(width):
        values=list(xb[j]) if xb is not None else [row[j] for row in routing["bins"]]
        if parent.encoder.columns[j]["kind"]=="categorical":
            cut=Counter(values).most_common(1)[0][0];bits.append([v==cut for v in values])
        else:
            present=[v for v in values if v!=0];cut=math.fsum(present)/len(present) if present else 0.
            bits.append([v!=0 and v>cut for v in values])
    outputs=len(oof[0]) if parent.task=="multiclass" else 1
    residuals=[[int(yy==c)-p[c] for c in range(outputs)] for yy,p in zip(y,oof)] if outputs>1 else [[yy-p] for yy,p in zip(y,oof)]
    probes=[];minimum=parent.params.min_samples_leaf
    for a in range(width):
        for b in range(a+1,width):
            scores=[];supports=[]
            for held in folds:
                cells=[[i for i in held if int(bits[a][i])*2+int(bits[b][i])==c] for c in range(4)]
                supports.append([len(v) for v in cells])
                if min(map(len,cells))<minimum:continue
                means=[]
                for ids in cells:
                    means.append([residuals[ids[0]][c] if all(residuals[i][c]==residuals[ids[0]][c] for i in ids) else math.fsum(residuals[i][c]/len(ids) for i in ids) for c in range(outputs)])
                scores.append([math.fsum([means[0][c],-means[1][c],-means[2][c],means[3][c]])/4 for c in range(outputs)])
            products=[math.fsum(u*v for u,v in zip(scores[i],scores[j])) for i in range(len(scores)) for j in range(i+1,len(scores))]
            consistent=len(scores)==len(folds) and bool(products) and min(products)>0
            probes.append(dict(features=[a,b],fold_cell_support=supports,fold_score_vectors=scores,
                cross_fold_inner_products=products,replicated_direction=consistent))
    stalled=sum(bool(t.nodes[0].is_leaf) for m in parent.models for t in m.trees)
    possible=parent.params.max_depth>=2 and parent.params.max_leaves>=3
    return dict(stalled_scalar_tree_roots=stalled,two_step_capacity=possible,probes=probes,
        mechanism_supported=possible and stalled>0 and any(v["replicated_direction"] for v in probes),
        expected_gain=None,scope="Conditional OOF score hypothesis; correlated folds, multiple probes and global refit prevent a utility guarantee",
        missing="Missing bins remain in fixed probe cells; no applicability mask is imposed on prediction")


class OpportunityIntrospection(MutationIntrospection):
    bank_scope='Private P8 six-state research bank, at most two accepted generations; not a qualified default'
    def __init__(self,*,strategy="guided",ablate_P1=False,candidate_observer=None,exact_refit_equivalence=False):
        if strategy not in ("guided","blind","static_expanded"):raise ValueError("Frozen finite research strategy")
        if type(ablate_P1) is not bool:raise ValueError("Typed P1 ablation flag")
        if type(exact_refit_equivalence) is not bool:raise ValueError("Typed exact-equivalence flag")
        super().__init__(nomination="active_first",candidate_observer=candidate_observer)
        self.strategy=strategy;self.ablate_P1=ablate_P1;self.accepted_depth=0;self.root_legacy_order=None
        self.exact_refit_equivalence=exact_refit_equivalence;self.equivalence_cache={};self._train_table=None
    def fresh_session(self):
        return type(self)(strategy=self.strategy,ablate_P1=self.ablate_P1,candidate_observer=self.observer,exact_refit_equivalence=self.exact_refit_equivalence)
    def freeze(self,parent,reason):
        super().freeze(parent,reason)
    def release_training_state(self):
        super().release_training_state()
        self._train_table=None
    def begin(self,task,classes,table,y,seed):
        super().begin(task,classes,table,y,seed)
        if self.exact_refit_equivalence:self._train_table=table
    def attempt_limit(self,original,requested):return min(requested,5) if original else 0
    def requires_OOF(self):return self.strategy!='blind'
    def pending(self,parent,genes,parent_identity,seen,original):
        if self.accepted_depth>=2:return []
        if set(genes)!={"growth_policy","split_program"}:
            # Explicit ordinary operator restrictions are never widened.
            return [dict(p,value=("OBJECTIVE_GAIN","BALANCE","MUL") if p["gene"]=="split_program" else "depthwise",
                choice=p["gene"]+":"+("objective_balance" if p["gene"]=="split_program" else "depthwise")) for p in original]
        return [p for p in program_bank(parent.genome,asdict(parent.params),parent.task,genes=genes) if (parent_identity,p["program"]) not in seen]
    def exhaustion_reason(self,original):return "P8_PREREGISTERED_TWO_ACCEPTED_GENERATIONS_LIMIT" if self.accepted_depth>=2 else "NO_UNTRIED_PROGRAM_IN_FINITE_P8_BANK"
    def diagnose(self,parent,oof,folds,pending,table,y,res):
        from .scalable import digest
        super().diagnose(parent,oof,folds,pending,table,y,res)
        with self._timed():
            identity=digest(parent.packet());view=self.parents[identity].get("view")
            witness=interaction_witness(parent,table,list(y),list(oof),folds,res,routing=view) if view is not None else interaction_witness(parent,table,list(y),list(oof),folds,res)
            if self.observer is not None:witness['snapshot_sha256']=self.observer._publish(self.observer.root/(identity+'-OPERATOR-WITNESS.json'),
                dict(stage='BEFORE_NOMINATION',parent=identity,evidence=copy.deepcopy(witness),fixture=self.observer.fixture))
            self.parents[identity]["profile"]["operator_interaction_witness"]=witness
            self.records.append(dict(stage="PRE_NOMINATION_OPERATOR_WITNESS",parent=identity,evidence=witness))
    def nominate(self,parent,pending,legacy_order,generation):
        from .scalable import digest
        with self._timed():
            current=digest(parent.packet());profile=self.parents.get(current,{}).get("profile",{})
            used=current
            if self.accepted_depth==0 and self.root_legacy_order is None:self.root_legacy_order=tuple(legacy_order)
            if self.ablate_P1 and self.accepted_depth>=1 and self.parents:
                used=next(iter(self.parents));profile=self.parents[used]["profile"]
                if self.root_legacy_order is None:raise ValueError('P1 ablation needs the recorded P0 nomination context')
                legacy_order=self.root_legacy_order
            active=[p for p in pending if p["active"]];inactive=[p for p in pending if not p["active"]]
            order=[]
            for gene in legacy_order:
                order.extend(p for p in active if p["gene"]==gene and p["value"]!="lookahead")
            order.extend(p for p in active if p["value"]=="lookahead")
            witness=self.nomination_witness(profile)
            if self.strategy=="guided" and witness.get("mechanism_supported"):
                order=[p for p in order if p["value"]=="lookahead"]+[p for p in order if p["value"]!="lookahead"]
            elif self.strategy=="blind":
                if type(self.seed) is not int:raise ValueError("Frozen integer blind seed required")
                order=list(active)
                random.Random(self.seed+104729*(generation+1)).shuffle(order)
            order+=inactive
            excluded=[]
            if self.exact_refit_equivalence and any(p['gene']=='split_program' and p['active'] for p in order):
                certificate=self.refit_equivalence(parent,current)
                if certificate['status']=='PROVED_REFERENCE_REFIT_EQUIVALENT':
                    kept=[]
                    for p in order:
                        if p['gene']=='split_program' and p['value']==('OBJECTIVE_GAIN','BALANCE','MUL'):
                            excluded.append(dict(choice=p['choice'],reason='EXACT_REFERENCE_REFIT_EQUIVALENCE',certificate=copy.deepcopy(certificate)))
                        else:kept.append(p)
                    order=kept
            self.records.append(dict(stage="NOMINATION",bank=BANK,generation=generation,parent=current,profile_parent_used=used,
                strategy=self.strategy,ablate_P1=self.ablate_P1,order=[p["choice"] for p in order],exact_equivalence_exclusions=excluded,
                evidence=[dict(gene=p['gene'],choice=p['choice'],applicability='MAY_CHANGE_AFTER_REFIT' if p['active'] else 'PROVED_INACTIVE',
                    direction='CONDITIONAL_INTERACTION_SCORE' if p['value']=='lookahead' and witness.get('mechanism_supported') else 'NOT_IDENTIFIED',
                    expected_gain=None,uncertainty='Conditional operator hypothesis; no future-risk guarantee',
                    cost=dict(FULL_TRAIN_components=len(parent.models),scalar_trees=sum(len(m.trees) for m in parent.models))) for p in order],
                reason="Replicated conditional OOF interaction plus a genuine greedy root stall" if self.strategy=="guided" and witness.get("mechanism_supported") else "No supported operator-specific witness; preserve finite exploration order",
                utility_estimate=None,uncertainty="Unqualified hypothesis, not a future-risk bound",capacity_change=False,
                predicted_work=dict(FULL_TRAIN_components_per_child=len(parent.models),scalar_trees_per_child=sum(len(m.trees) for m in parent.models),
                    additional_OOF_components_for_nomination=0,lookahead_histogram_cost="Must be measured; same tree count is not equal CPU")))
            return tuple(p["choice"] for p in order)
    def refit_equivalence(self,parent,identity):
        """X-only sufficient proof; available equally to guided and blind arms."""
        from .experimental_refit_equivalence import balanced_refit_certificate
        table=self._train_table
        if table is None:return dict(status='UNKNOWN',reason='No bound TRAIN table;retain candidate')
        if identity in self.equivalence_cache:return self.equivalence_cache[identity]
        if len(table)>4096 or table.width>64:
            return dict(status='UNKNOWN',reason='Proof workspace limit;retain candidate')
        view=self.parents.get(identity,{}).get('view')
        if view is not None:
            if view.get('_binding')!=(identity,id(parent),id(table),len(table),table.width):raise ValueError('Stale refit proof view')
            rows=view['bins']
        else:
            resources=getattr(self,'resources',None)
            if resources is not None:resources.reserve(len(table)*table.width*80+65536,'X-only refit equivalence proof');resources.check()
            encoded=parent.encoder.transform(table);member=parent.models[0];xb=member.backend.bin(member.binner,encoded)
            rows=[tuple(col[i] for col in xb) for i in range(len(table))]
        certificate=balanced_refit_certificate(parent,rows,TRAIN_sha256=self.train_identity['source_sha256'])
        self.equivalence_cache[identity]=certificate
        self.records.append(dict(stage='EXACT_REFIT_EQUIVALENCE',parent=identity,certificate=copy.deepcopy(certificate),
                                 scope='No new labels,no learned utility,no SEARCH or acceptance authority'))
        return certificate
    def nomination_witness(self,profile):
        """Optional research adapters may provide a separately qualified witness."""
        return profile.get("operator_interaction_witness",{})
    def decision(self,parent,child,decision,reason,parent_loss,child_loss):
        super().decision(parent,child,decision,reason,parent_loss,child_loss)
        if decision=="ACCEPT":self.accepted_depth+=1
    def receipt(self):
        result=super().receipt();result["mechanism_policy"]=dict(bank=BANK,strategy=self.strategy,ablate_P1=self.ablate_P1,
            exact_refit_equivalence=self.exact_refit_equivalence,
            accepted_depth=self.accepted_depth,root_legacy_order=list(self.root_legacy_order) if self.root_legacy_order is not None else None,utility_forecast_qualified=False,
            witnesses=[copy.deepcopy(r) for r in self.records if r["stage"]=="PRE_NOMINATION_OPERATOR_WITNESS"])
        return result


class FixedOrderIntrospection(OpportunityIntrospection):
    """Strong preregistered control: order cannot depend on OOF or residuals.

    STATIC_EXPANDED is retained unchanged. It follows the caller's legacy
    diagnostic order and must not be described as a diagnosis-free control.
    This class uses the same finite bank, capacity and SEARCH as the guide.
    """
    ORDER=('growth_policy:lookahead','split_program:objective_balance','growth_policy:depthwise')
    def __init__(self,*,candidate_observer=None):
        super().__init__(strategy='static_expanded',candidate_observer=candidate_observer)
    def fresh_session(self):return type(self)(candidate_observer=self.observer)
    def requires_OOF(self):return False
    def nominate(self,parent,pending,legacy_order,generation):
        from .scalable import digest
        with self._timed():
            indexed={p['choice']:p for p in pending}
            if len(indexed)!=len(pending) or any(k not in self.ORDER for k in indexed):
                raise ValueError('Fixed control requires the unchanged finite opportunity bank')
            order=[k for k in self.ORDER if k in indexed and indexed[k]['active']]
            order+=[k for k in self.ORDER if k in indexed and not indexed[k]['active']]
            self.records.append(dict(stage='NOMINATION',policy='PRECOMMITTED_FIXED_ORDER_1',generation=generation,
                parent=digest(parent.packet()),profile_parent_used=None,order=order,
                information_used='Current executable program applicability only;no labels,OOF,residuals or SEARCH outcomes',
                expected_gain=None,additional_OOF_components=0,
                reason='Fixed order,with proved inactive operators last;no utility forecast',capacity_change=False))
            return tuple(order)
    def receipt(self):
        result=super().receipt()
        result['mechanism_policy'].update(strategy='fixed_order',fixed_order=list(self.ORDER),OOF_requested=False)
        return result
