"""Exact SGKF 1.5.1 shuffle/assignment reproduction, not a new split design.

Algorithm adapted from scikit-learn 1.5.1 StratifiedGroupKFold (BSD-3-Clause),
whose implementation credits the Apache-2.0 Jakub Wasikowski kernel. Preserve
the original shuffle/count-index behavior for historical OOF reproducibility.
No sklearn import, model fit, or prediction is performed.
"""
import numpy as np

def fold_ids(y,groups,n_splits=3,seed=20261106):
    y=np.asarray(y);groups=np.asarray(groups)
    if y.ndim!=1 or groups.shape!=y.shape or len(y)==0:raise ValueError('SPLIT_INPUT')
    _,yi,yc=np.unique(y,return_inverse=True,return_counts=True)
    _,gi,gc=np.unique(groups,return_inverse=True,return_counts=True)
    if np.any(yc<n_splits):raise ValueError('SPLIT_CLASS_COUNTS')
    counts=np.zeros((len(gc),len(yc)))
    for c,g in zip(yi,gi):counts[g,c]+=1
    totals=np.zeros((n_splits,len(yc)));assignment=np.full(len(gc),-1,dtype=int)
    np.random.RandomState(seed).shuffle(counts)
    order=np.argsort(-np.std(counts,axis=1),kind='mergesort')
    for g in order:
        best=None;min_eval=np.inf;min_samples=np.inf;v=counts[g]
        for f in range(n_splits):
            totals[f]+=v
            score=np.mean(np.std(totals/yc.reshape(1,-1),axis=0))
            totals[f]-=v
            samples=np.sum(totals[f])
            if score<min_eval or np.isclose(score,min_eval) and samples<min_samples:
                best=f;min_eval=score;min_samples=samples
        totals[best]+=v;assignment[g]=best
    return assignment[gi]
