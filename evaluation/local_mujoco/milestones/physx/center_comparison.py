"""Compare the unchanged center to its six perturbations on exactly the same starts."""
from pathlib import Path
import json
import sys

import numpy as np

from inactive_scores import read, measure, digest


def summarize(flags, mask):
    # [update, 7, 4], [update, 4]. Each condition is paired across candidates.
    assert flags.shape == (len(mask),7,4) and mask.shape == (len(flags),4)
    a=flags.transpose(0,2,1)[mask]
    parent,perturb=a[:,0],a[:,1:]
    hits=perturb.sum(axis=1)
    return dict(starts=len(a),center=int(parent.sum()),tested_perturbations=6*len(a),
                perturbation_safe=int(hits.sum()),center_only=int((parent & (hits==0)).sum()),
                improved_on_center=int((~parent & (hits>0)).sum()),
                all_failed=int((~parent & (hits==0)).sum()),
                safe_candidates_histogram=np.bincount(a.sum(1),minlength=8).tolist())


def report(first,last,cache=None):
    assert first>100 and first<=last
    registry=read(Path('physx/search/registry.json'))
    paths=[Path(registry[str(i)]) for i in range(first,last+1)]
    ck=[read(p) for p in paths]
    if cache is None:
        frames=[measure(i,p) for i,p in enumerate(paths,first)]
        scores,safe,depth=map(np.stack,zip(*frames))
    else:
        with np.load(cache,allow_pickle=False) as copy:
            np.testing.assert_array_equal(copy['sha'],[digest(p) for p in paths])
            scores,safe,depth=[copy[k] for k in ('scores','safe','d')]
    assert safe.shape==depth.shape==scores.shape==(len(ck),2,7,4)
    assert np.isfinite(depth).all() and safe.dtype==bool
    for j,state in enumerate(ck):
        assert state['update']==first+j
        assert digest(paths[j])==read(Path('physx/search/verified')/paths[j].name)['sha256']
        assert state['pop'][0]==read(Path('physx/search/records')/f'update-{first+j-1:06d}.json')['center']
        assert [v['direction'] for v in state['starts']]==['UP','DOWN']*2
        np.testing.assert_array_equal(safe[j],[state['safe'],state['paired']['safe']])
        np.testing.assert_array_equal(scores[j,0],state['scores'])
    active=(depth<.531).all(axis=2)
    up=np.array([True,False,True,False])
    ranks=np.argsort(-np.array([v['objectives'] for v in ck]),kind='stable').argmin(1)
    score=dict(first=first,last=last,center_rank_histogram=np.bincount(ranks,minlength=7).tolist(),
               active_up_physx=summarize(safe[:,0],active[:,0]&up),
               active_up_mujoco=summarize(safe[:,1],active[:,1]&up),
               active_up_both=summarize(safe.all(1),active.all(1)&up),
               active_down_both=summarize(safe.all(1),active.all(1)&~up))
    return score


if __name__=='__main__':
    print(json.dumps(report(int(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:]),indent=2,allow_nan=False))
