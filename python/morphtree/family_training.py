"""The common ordered training inputs of Boost and Bag.

This generator performs no learner fit. Callers retain their own resources,
provenance,backend and component accounting. Autonomous exports embed this same
source when preparing a parametric family qualification.
"""
from array import array
from dataclasses import replace
from ._experimental.sampling import bootstrap


def member_inputs(family,task,parameters,seed,table,labels,encoder,encoded,check):
    if family not in('boost','bag')or task not in('regression','binary','multiclass'):
        raise ValueError('A supported native task and family are required')
    if not len(labels)or len(table)!=len(labels)or len(encoded)!=len(labels):
        raise ValueError('Aligned nonempty encoded training inputs are required')
    for member in range(1 if family=='boost'else parameters.n_estimators):
        check()
        actual=parameters if family=='boost'else replace(parameters,n_estimators=1,learning_rate=1.)
        if family=='bag':
            indices=bootstrap(labels,task,seed+member+1)
            sampled=table.take(indices)
            yy=array(labels.typecode,(labels[i]for i in indices))
            del indices
            xx=encoder.transform(sampled)
        else:
            xx,yy=encoded,labels
        yield member,actual,xx,yy
