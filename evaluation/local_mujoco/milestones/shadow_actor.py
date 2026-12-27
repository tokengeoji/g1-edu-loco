"""Record the other Actor's response at the reference policy's unaltered observations."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import raw_eval as sim


class Recorder(sim.rollout.StairPolicy):
    def action(self, *args, **kwargs):
        output = super().action(*args, **kwargs)
        x = self.last_actor_input
        self.observed.append(x[0].copy())
        self.reference.append(output.copy())
        self.alternative.append(self.second.run(None, {self.input_name: x})[0][0].copy())
        return output


def digest(array):
    x = np.ascontiguousarray(array)
    h = hashlib.sha256(str((x.dtype.str, x.shape)).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def record(args):
    task, other = args
    name = task[0]
    if name not in sim.cache:
        policy = Recorder(name, config_path=sim.cfg, verify_public_sha256=False)
        second = sim.rollout.StairPolicy(other, config_path=sim.cfg, verify_public_sha256=False)
        policy.second = second.actor
        policy.input_name = policy.second.get_inputs()[0].name
        policy.alt_digest = second.model_info['export_json']['files']['actor.onnx']
        sim.cache[name] = policy
    policy = sim.cache[name]
    policy.observed, policy.reference, policy.alternative = [], [], []
    row = sim.trial(task)
    path = Path('output') / name / (row['id'] + '.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
    with np.load(path, allow_pickle=False) as z:
        hashes = {k: digest(z[k]) for k in z.files if k != 'record'}
        np.testing.assert_array_equal(np.array(policy.reference), z['control'][:, -29:])
    x, a, b = map(np.asarray, [policy.observed, policy.reference, policy.alternative])
    assert x.shape == (len(a), 896) and a.shape == b.shape == (len(x), 29)
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in (a, b, x))
    target = Path('observations') / path.name
    np.savez_compressed(target, obs=x, reference=a, other=b, array_digests=json.dumps(hashes),
                        primary=row['pt'], other_actor=policy.alt_digest)
    return row['id'], hashlib.sha256(target.read_bytes()).hexdigest(), len(x)


if __name__ == '__main__':
    name, other = sys.argv[1:3]
    sim.mode = name
    assert name != other and name.startswith('gpu1_u') and other.startswith('gpu1_u')
    (Path('output') / name).mkdir(parents=True)
    Path('observations').mkdir()
    tasks = [(task, other) for task in sim.make(name)]
    with open('observations/hashes.txt', 'x') as f, sim.mp.get_context('fork').Pool(int(sys.argv[3])) as pool:
        for i, (tid, sha, n) in enumerate(pool.imap_unordered(record, tasks), 1):
            print(tid, sha, n, file=f, flush=True)
            if i % 25 == 0:
                print(name, i, flush=True)
