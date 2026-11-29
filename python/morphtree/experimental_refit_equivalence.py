"""Sufficient, X-only reference-refit equivalence; never a utility forecast.

For a complete equally replicated binary product, every nonconstant eligible
axis split at every reachable node is balanced. OBJECTIVE_GAIN * BALANCE is
then OBJECTIVE_GAIN exactly. Induction preserves split ties, topology, leaf
values and every full-row boosting update. This is not a proof for bagging,
subsampling, arbitrary backends or a merely balanced marginal distribution.
"""
from collections import Counter

SCHEMA='PRIVATE_BALANCED_REFERENCE_REFIT_EQUIVALENCE_1'

def balanced_refit_certificate(parent,binned_rows,*,TRAIN_sha256):
    from .backend import PythonBackend
    from .scalable_backend import ScalableBackend
    from .scalable import digest
    result=dict(schema=SCHEMA,status='UNKNOWN',parent_sha256=digest(parent.packet()),
                TRAIN_sha256=TRAIN_sha256,scope='Reference Python full-row Boost,identical seed,capacity,preprocessing and numerical parameters',
                native_execution_qualified=False,observed_predictive_benefit=None)
    def unknown(reason):return dict(result,reason=reason)
    g=parent.genome;p=parent.params
    if parent.family!='boost' or len(parent.models)!=1:return unknown('Bagging/member bootstrap not covered')
    if type(parent.models[0].backend) not in (PythonBackend,ScalableBackend):return unknown('Backend semantics outside reference proof')
    if p.row_fraction!=1. or p.feature_fraction!=1.:return unknown('Subsampling outside proof')
    if g.sample_policy!='uniform' or g.error_policy!='none' or g.local_policy!='none':return unknown('Adaptive weighting/local gates outside proof')
    if g.growth_policy not in ('leafwise','depthwise') or g.growth_program:return unknown('Growth rule outside proof')
    if g.split_program not in (('OBJECTIVE_GAIN',),('OBJECTIVE_GAIN','BALANCE','MUL')):return unknown('Split program outside proof')
    if not binned_rows or not binned_rows[0]:return unknown('No feature observations')
    n=len(binned_rows);width=len(binned_rows[0])
    if any(len(row)!=width or any(type(v) is not int or v<0 for v in row) for row in binned_rows):
        raise ValueError('Rectangular nonnegative exact bin codes required')
    axes={};constants=0;duplicates=0
    for j in range(width):
        values=tuple(row[j] for row in binned_rows);levels=sorted(set(values))
        if len(levels)==1:constants+=1;continue
        if len(levels)!=2:return unknown('At least one feature has more than two observed bins')
        # Identify the same axis and its complement without treating correlated
        # but distinct binary columns as independent axes.
        bits=tuple(int(v!=values[0]) for v in values)
        if bits in axes:duplicates+=1
        else:axes[bits]=j
    d=len(axes)
    if d>=n.bit_length():return unknown('Insufficient rows for the complete binary product')
    counts=Counter(zip(*axes)) if d else Counter({():n})
    if len(counts)!=(1<<d) or len(set(counts.values()))!=1:
        return unknown('Missing or unequally replicated joint binary cells')
    result.update(status='PROVED_REFERENCE_REFIT_EQUIVALENT',reason='Every reachable nonconstant eligible split has BALANCE exactly1',
                  rows=n,features=width,binary_axes=d,joint_cells=len(counts),replicates_per_cell=next(iter(counts.values())),
                  constant_features=constants,duplicate_or_complement_features=duplicates,
                  X_bins_sha256=digest(binned_rows),
                  conclusion='Changing only OBJECTIVE_GAIN to OBJECTIVE_GAIN BALANCE MUL cannot create a new reference-fitted predictor. UNKNOWN never excludes a candidate.')
    return result
