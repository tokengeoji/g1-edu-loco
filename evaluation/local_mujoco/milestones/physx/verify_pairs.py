"""Recheck local MuJoCo evidence before using paired scores from the two engines."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from strict import episode
from support_geometry import validate
from verify_ticks import check_episode


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def verify(folder, dynamic, original, checkpoint):
    request = folder / 'request.json'
    result = load(folder/'result.json')
    cfg = load(request)
    assert result['request'] == sha(request)
    assert result['records'] == sha(folder/'rollouts.jsonl')
    if checkpoint:
        state = load(checkpoint)
        assert all(state[k] == cfg[k] for k in ('update', 'starts', 'pop'))
        if 'paired' in state:
            assert state['parent'] == cfg['parent']
            assert state['paired']['result'] == sha(folder/'result.json')
            assert state['paired']['source'] == cfg['source'] == result['source']
            assert state['paired']['safe'] == result['safe']
    seen = set()
    all_ticks = Counter()
    errs = []
    starts, pop = cfg['starts'], np.array(cfg['pop'])
    rows = [json.loads(r) for r in (folder/'rollouts.jsonl').read_text().splitlines()]
    assert len(rows) == result['episodes'] == len(pop)*len(starts)
    for row in rows:
        j, i = row['slot'], row['case']
        assert 0 <= j < len(pop) and 0 <= i < len(starts) and (j, i) not in seen
        seen.add((j, i))
        r = dict(row['record'])
        assert r['pt'] == original
        assert (r['di'], r['dist'], r['initial_y_m']) == tuple(starts[i][k] for k in ['direction', 'dist', 'y'])
        assert (r['profile'], r['speed'], r['hz'], r['depth'], r['delay'], r['n'], r['rise'], r['go']) == (
            1, .5, 200, 50, .02, 10, .18, .29)
        p = folder/(r['id'] + '.npz')
        h = folder/(r['id'] + '.control')
        assert p.parent == h.parent == folder and sha(p) == r.pop('sha256') and sha(h) == row['inputs']
        with np.load(p, allow_pickle=False) as z:
            arrays = dict(z)
            check_episode(arrays, r, all_ticks)
            judged = episode(z, r)
            geo = validate(z) if judged['safe'] else None
            assert json.loads(json.dumps(judged, allow_nan=False)) == row['summary']
            assert geo == row['extra']
        with np.load(h, allow_pickle=False) as z:
            inp = z['inputs']
        ctrl = arrays['control']
        assert inp.shape == (len(ctrl), 62)
        assert np.allclose(inp[:, -2], ctrl[:, 1], atol=1e-8, rtol=0)
        assert np.allclose(inp[:, -1], np.maximum(ctrl[:, 0]*.02-1., 0.), atol=1e-10, rtol=0)
        assert np.all(inp[:, -3] == inp[0, -4])
        pred = dynamic.run(None, dict(mean=inp[:, :29].astype(np.float32), joint=inp[:, 29:58],
                                      context=inp[:, -4:], coefficients=pop[j]))[0]
        err = float(np.max(np.abs(pred - ctrl[:, -29:])))
        assert 0 <= err < 1.e-5 and 0 <= row['parity'] < 1.e-5
        errs.append(max(err, row['parity']))
        valid = bool(geo and judged['vertical_support'] and geo['geometry'] and geo['landing'] and not geo['contact'])
        assert valid == row['safe'] == result['safe'][j][i]
        a = arrays['state']
        lo, hi, elo, ehi, vmax, tmax = arrays['bounds']
        flags = np.column_stack((a[:, :29] < np.maximum(lo, elo), a[:, :29] > np.minimum(hi, ehi),
                                 abs(a[:, 29:58]) > vmax, abs(a[:, 58:]) > tmax))
        first = min([1+int(t) for t in np.flatnonzero(flags.any(axis=1))[:1]]
                    + [round(v['first_s']*200) for v in judged['contacts'].values()] + [r['steps']+1])
        clean = sum(t < first for t in judged['ticks'])
        score = (60.*valid + 4.*clean + judged['level'] + 5.*judged['flat'] + min(2., first*.001)
                 - min(5., judged['leg_events']) - 2.*flags.any() - min(2., 5.*abs(judged['vx']-.5)))
        assert clean == row['clean'] and abs(score-row['score']) < 1.e-10
        assert abs(score-result['score'][j][i]) < 1.e-10
    assert all_ticks['physics_ticks'] == result['ticks']
    return dict(**all_ticks, update=cfg['update'], result=sha(folder/'result.json'),
                max_action_error=max(errs), verified=True)


if __name__ == '__main__':
    root = Path('paired')
    s = root / 'source'
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    assert sha(s/'dynamic.onnx') == load(s/'dynamic.json')['graph']
    graph = ort.InferenceSession(str(s/'dynamic.onnx'), opts, providers=['CPUExecutionProvider'])
    base = load(s/'initial.json')['base']
    for u in map(int, sys.argv[1:]):
        f = root/'output'/f'u{u:06d}'
        ck = Path(f'physx/search/records/update-{u:06d}.json') if u else None
        data = verify(f, graph, base, ck)
        p = f/'verified.json'
        if p.exists():
            assert data == load(p)
        else:
            p.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
        print(u, data['episodes'], data['physics_ticks'], data['max_action_error'], flush=True)
