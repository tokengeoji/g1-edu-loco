"""Matched ankle tests against a frozen 400-update residual. Never a new training boundary."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_panel(root, model, suffix):
    prefix = root/model/model
    folder = root/(model+suffix)
    p = folder/folder.name
    cfg = read(p/'residual.json')
    meta = read(p/'feedback.json')
    assert cfg['step']==400 and meta['recipe_sha256']==sha(p/'residual.json')
    assert cfg['base']==meta['base_sha256'] and sha(p/'feedback.onnx')==meta['feedback_sha256']
    for name in ('feedback.onnx','feedback.json','residual.json'):
        assert sha(p/name)==sha(prefix/name)
    proof = read(folder/'verified.json')
    assert proof['episodes']==200 and proof['verified']
    raw = [json.loads(t) for t in (folder/'trials.jsonl').read_text().splitlines()]
    assert len(raw)==200 and all(r['pt']==meta['recipe_sha256'] and r['speed']==.5 for r in raw)
    assert max(r['feedback_error'] for r in raw)<1.e-5
    cases = [json.loads(t) for t in (folder/'details.jsonl').read_text().splitlines()]
    geometry = read(folder/'support_geometry.json')
    summary = read(folder/'summary.json')
    assert {r['id'] for r in raw}=={r['id'] for r in cases}
    assert sum(r['steps'] for r in raw)==proof['physics_ticks']
    result = {}
    for item in cases:
        key = (item['di'], item['index'], item['dist'], item['y'])
        assert key not in result
        geo = geometry['episodes'].get(item['id'])
        ok = bool(item['safe'] and item['vertical_support'] and geo and geo['geometry']
                  and geo['landing'] and not geo['contact'])
        result[key] = dict(general=item['outcome']=='complete',safe=item['safe'],confirmed=ok,
                           right_roll='right_ankle_roll_joint' in item['axis']['edu'],
                           right_pitch='right_ankle_pitch_joint' in item['axis']['edu'],
                           contact=bool(item['contacts']),foot=item['seq'][:1])
    for side in ('UP','DOWN'):
        group = [v for k,v in result.items() if k[0]==side]
        assert [len(group),sum(r['general'] for r in group),sum(r['safe'] for r in group)]==summary[side]['counts']
        assert sum(r['confirmed'] for r in group)==geometry['aggregate'][side]['confirmed']
    return dict(data=result, recipe=cfg, onnx=meta['feedback_sha256'], ticks=proof['physics_ticks'],
                matrix=sha(folder/'source/matrix_50.json'))


def changes(a,b):
    stats = {}
    assert set(a)==set(b)
    for side in ('UP','DOWN'):
        keys = [k for k in a if k[0]==side]
        table = {}
        for name in ('general','safe','confirmed','right_roll','right_pitch','contact'):
            c = Counter((bool(a[k][name]),bool(b[k][name])) for k in keys)
            table[name] = dict(before=c[(True,True)]+c[(True,False)], after=c[(True,True)]+c[(False,True)],
                               added=c[(False,True)], removed=c[(True,False)])
        table['episodes'] = len(keys)
        table['first_foot_changed'] = sum(a[k]['foot']!=b[k]['foot'] for k in keys)
        stats[side] = table
    return stats


def compare(root):
    base = 'gpu1_roll_4_0_400'
    combined = [{},{}]
    result = dict(episodes=0, ticks=0, models={}, panels={})
    seen = set()
    for label in ['ankledev400','fixed','confirmation10','confirmation11','confirmation12']:
        suffix = '' if label=='fixed' else '_'+label
        old = read_panel(root,base,suffix)
        assert old['matrix'] not in seen
        seen.add(old['matrix'])
        result['models'][base] = old['onnx']
        result['ticks'] += old['ticks']
        result['episodes'] += 200
        result['panels'][label] = {'matrix':old['matrix']}
        for model,index,value in [('gpu1_cap10_400',12,.1),('gpu1_lead28_400',0,.028),('gpu1_lead38_400',0,.038)]:
            if index==0 and label!='ankledev400':
                continue
            new = read_panel(root,model,suffix)
            ref = dict(old['recipe'],forecast=old['recipe']['forecast'].copy())
            ref['forecast'][index]=value
            assert ref==new['recipe'] and old['matrix']==new['matrix']
            result['panels'][label][model] = changes(old['data'],new['data'])
            result['models'][model] = new['onnx']
            result['ticks'] += new['ticks']
            result['episodes'] += 200
            if label.startswith('confirmation'):
                for group, sample in zip(combined,(old,new)):
                    assert not set(sample['data']).intersection(group)
                    group.update(sample['data'])
    result['reuse'] = changes(*combined)
    return result


if __name__=='__main__':
    print(json.dumps(compare(Path(sys.argv[1])),indent=2,allow_nan=False))
