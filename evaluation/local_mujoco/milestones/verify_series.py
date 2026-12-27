"""Verify consecutive local evaluations and independent confirmation panel identities."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tarfile

from panel import PANEL
from verify_ticks import require


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def passed_series(results):
    # Each entry must come from a separately verified checkpoint.
    if len(results)!=3:
        return False
    n=results[0]['update']
    return (n>0 and n%50==0 and
            [r['update'] for r in results]==[n,n+50,n+100] and
            len({r['training'] for r in results})==3 and
            all(r['evaluation'][side]['safe']>=80 for side in ('UP','DOWN') for r in results))


def check_series(root, end, count=3, *, variant='forecast_5_0'):
    require(variant in ('forecast_5_0','projected','roll_4_0','cap10','adapt','physxfit'), 'unknown policy family')
    new=variant in ('adapt','physxfit')
    start=50 if new else 100
    require(end % 50 == 0 and 1 <= count <= 3 and end >= start+50*(count-1), 'boundary')
    first = end-50*(count-1)
    require(variant!='cap10' or first>=450, 'before applying cap in training')
    require(variant!='roll_4_0' or first>=250, 'no retroactive roll series')
    matrix = root/'source/matrix_50.json'
    require(sha(matrix)==PANEL, 'original panel')
    starts = read(matrix)['episodes']
    reference = {(r['direction'],r['index']):(r['seed'],r['dist_to_first_step_m'],r['initial_y_m']) for r in starts}
    require(len(reference)==200, 'fixed starts')
    raw = root/('adapt' if variant=='adapt' else 'refine')
    seed = root/'pilots/gpu1_projected_200/gpu1_projected_200/residual.json'
    if variant=='physxfit':
        raw=root/'physx/search'
        parent=sha(seed)
    else:
        parent=sha(raw/'source/initial.json')
        if new:
            require(parent==sha(seed),'expected projected parent')
    prior = []
    family = None
    results = []
    for n in range(1,end+1):
        p = raw/'records'/f'update-{n:06d}.json'
        train = read(p)
        require(train['update']==n and train['parent']==parent, 'training continuity')
        parent = sha(p)
        if variant=='physxfit':
            proof=read(raw/'verified'/p.name)
            require(proof['sha256']==parent and proof['episodes']==28 and proof['max_error']<1.e-5,
                    'PhysX verification')
            require(train['init']==sha(seed),'PhysX parent')
            train['base']=read(seed)['base']
            prior.extend(dict(dist_to_first_step_m=k['dist'],initial_y_m=k['y']) for k in train['starts'])
        else:
            prior.extend(train['starts'])
        if variant=='cap10' and n>400:
            cap=raw/'cap/source'
            require(sha(cap/'dynamic.onnx')==train['sources']['dynamic.onnx'] and
                    sha(cap/'roll_training.py')==train['sources']['roll_training.py'] and
                    sha(cap/'cap.json')==train['sources']['cap.json'],'training policy graph')
        if n%10==0 and variant!='physxfit':
            proof = read(raw/'archive'/f'block-{n-9:06d}-{n:06d}.verified.json')
            require(proof['verified'] and proof['checkpoint']==parent and proof['episodes']==360,
                    'training archive')
            if variant=='cap10' and n>400:
                require(len(proof['roll_training'])==10 and
                        all(e['max_error']<1.e-5 and e['decisions']>0 for e in proof['roll_training']) and
                        sum(e['changed'] for e in proof['roll_training'])>0,'active feedback')
        if n<first or n%50:
            continue
        model = f'gpu1_{variant}_{n}'
        d = root/'pilots'/model
        require((d/'ready').is_file() and read(d/'verified.json')['verified'], 'audit')
        m = d/model
        cfg = read(m/'residual.json')
        meta = read(m/'feedback.json')
        require(cfg['training_checkpoint']==parent and cfg['theta']==train['center'] and
                cfg['base']==train['base']==meta['base_sha256'], 'weights')
        require(sha(m/'residual.json')==meta['recipe_sha256'] and
                sha(m/'feedback.onnx')==meta['feedback_sha256'], 'ONNX digest')
        reference_code=read(seed)['code'] if variant=='physxfit' else train['sources']['residual.py']
        require(sha(d/'source/residual.py')==cfg['code']==reference_code, 'feedback source')
        if new:
            original=read(seed)['theta']
            if variant=='physxfit' and n>100:
                anchor=raw/'records/update-000100.json'
                require(train['short_parent']==sha(anchor) and cfg['theta'][:10]==read(anchor)['center'][:10] and
                        cfg['theta'][20:]==original[20:],'preserved range and far-field coefficients')
            else:
                require(cfg['theta'][10:]==original[10:],'preserved coefficients')
            require(sha(d/'source/raw_eval.py')==sha(root/'forecast/source/raw_eval.py'),'same simulator')
        if variant=='projected' or new:
            require('forecast' not in cfg and cfg.get('action_projection') and meta['projected'],
                    'expected bounded action history')
        else:
            require(sha(d/'source/protect.py')==cfg['protect_sha256'] and not meta['projected'],
                    'forecast source')
            spec,index,code=('approach5',4,'roll') if variant in ('roll_4_0','cap10') else ('approach3',5,'forecast')
            fixed=read(root/spec/'params.json')['params'][index]
            if variant=='cap10':
                fixed[12]=.10
                require(fixed==read(raw/'cap/source/cap.json')['forecast'],'frozen ankle setting')
            require(cfg['forecast']==fixed and
                    sha(d/'source/protect.py')==sha(root/code/'source/protect.py') and
                    sha(d/'source/raw_eval.py')==sha(root/code/'source/raw_eval.py'), 'predeclared series')
        profile = (cfg['base'],cfg['code'],cfg.get('protect_sha256'),cfg.get('forecast'),cfg.get('action_projection'),
                   sha(d/'source/raw_eval.py'),sha(d/'after1/hardware.json'))
        if family is None:
            family = profile
        require(family==profile, 'mixed series')
        rows = list(map(json.loads,open(d/'trials.jsonl')))
        require(len(rows)==200 and all(r['speed']==.50 and r['pt']==meta['recipe_sha256'] and
                r['model']==model and r['feedback_error']<1.e-5 for r in rows), 'policy identity')
        actual = {(r['di'],r['index']):(r['seed'],r['dist'],r['initial_y_m']) for r in rows}
        require(actual==reference,'trial starts')
        details = list(map(json.loads,open(d/'details.jsonl')))
        require(len(details)==200 and {r['id'] for r in details}=={r['id'] for r in rows}, 'decision set')
        ev = read(d/'summary.json')
        checks = read(d/'support_geometry.json')['aggregate']
        stats = {}
        for side in ('UP','DOWN'):
            a = [x for x in details if x['di']==side]
            done = sum(x['outcome']=='complete' for x in a)
            safe = sum(x['safe'] for x in a)
            require([len(a),done,safe]==ev[side]['counts'] and len(a)==100 and
                    checks[side].get('tested',0)==safe, 'counts')
            confirmed=checks[side].get('confirmed',0)
            require(0<=confirmed<=safe<=done<=100,'nested decisions')
            stats[side] = dict(complete=done,safe=safe,additional=confirmed)
        results.append(dict(update=n,training=parent,feedback=meta['feedback_sha256'],evaluation=stats))
    passed = passed_series(results)
    conservative=passed and all(r['evaluation'][k]['additional']>=80 for r in results for k in ('UP','DOWN'))
    return dict(fixed=results,three_boundaries=passed,three_geometry=conservative),prior


def previous_rollouts(folder):
    """Read the exact sampled starts after verified raw frames have moved to Drive."""
    tar = folder/'archive/output.tar'
    if tar.exists():
        with tarfile.open(tar) as f:
            yield from map(json.loads, f.extractfile('output/rollouts.jsonl'))
        return
    import gzip
    index = read(tar.with_suffix('.drive.json'))
    data = gzip.decompress((folder/'archive/rollouts.jsonl.gz').read_bytes())
    require(index['dataset']=='gpu1_local_'+folder.name and index['name']==tar.name,
            'prior search identity')
    require(hashlib.sha256(data).hexdigest()==index['rollout_sha256'] and
            len(data.splitlines())==index['entries'] and index['entries']>0, 'prior search sample log')
    yield from map(json.loads, data.splitlines())


def check_fresh(root, training, labels):
    observed = set()
    seeds = set()

    def add(r):
        observed.add((r['dist_to_first_step_m'],r['initial_y_m']))
        if 'seed' in r:
            seeds.add(r['seed'])

    def original(r):
        observed.add((r['dist'],r['initial_y_m']))
        seeds.add(r['seed'])

    for r in training:
        add(r)
    for line in ('adapt','refine'):
        for record in (root/line/'records').glob('update-*.json'):
            for r in read(record)['starts']:
                add(r)
    for record in (root/'physx').glob('fit*/update-*.json'):
        for r in read(record)['starts']:
            observed.add((r['dist'],r['y']))
    for p in [root/'source/matrix_50.json',*sorted((root/'panels').glob('validation*/matrix_50.json'))]:
        for r in read(p)['episodes']:
            add(r)
    for stage in ('study','study2','lateral','selection','close','balance','joint'):
        d = root/stage
        for r in previous_rollouts(d):
            original(r['record'])
    for p in sorted(root.glob('approach*/trials.jsonl')):
        for r in map(json.loads,open(p)):
            original(r)
    for p in sorted((root/'pilots').glob('*/trials.jsonl')):
        if any(p.parent.name.endswith('_'+k) for k in labels):
            continue
        for r in map(json.loads,open(p)):
            original(r)
    result = dict(prior_coordinates=len(observed),prior_seeds=len(seeds),panels={})
    for label in labels:
        d = root/'panels'/label
        p = d/'matrix_50.json'
        require(sha(p)==(d/'sha256').read_text().strip(),'reserved panel')
        a = read(p)['episodes']
        require(Counter(r['direction'] for r in a)=={'UP':100,'DOWN':100}, 'directions')
        for r in a:
            require(r['seed'] not in seeds and (r['dist_to_first_step_m'],r['initial_y_m']) not in observed,
                    'non-independent starts')
            require(.4<=r['dist_to_first_step_m']<=.7 and abs(r['initial_y_m'])<=.1 and
                    r['initial_yaw_deg']==0, 'range')
            add(r)
        result['panels'][label]=sha(p)
    return result


if __name__=='__main__':
    n = int(sys.argv[1])
    flags={'--projected':'projected','--roll':'roll_4_0','--cap10':'cap10','--adapt':'adapt','--physxfit':'physxfit'}
    options=[a for a in sys.argv[2:] if a.startswith('--')]
    require(len(options)<=1 and all(a in flags for a in options),'policy selection')
    variant=flags[options[0]] if options else 'forecast_5_0'
    first={'roll_4_0':250,'cap10':450,'adapt':50,'physxfit':50}.get(variant,100)
    result,history=check_series(Path('.'),n,min(3,1+(n-first)//50),variant=variant)
    labels=[a for a in sys.argv[2:] if a not in flags]
    if labels:
        require(result['three_boundaries'], 'confirmation not yet due')
        result['fresh'] = check_fresh(Path('.'),history,labels)
    print(json.dumps(result,indent=2,allow_nan=False))
