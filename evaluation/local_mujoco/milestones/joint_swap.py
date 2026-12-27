"""Closed-loop diagnostic choosing a few coordinates from the older action at the very same input."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from cross_modules import load


class Switch(torch.nn.Module):
    def __init__(self, old, new, mask):
        super().__init__()
        self.old = old
        self.new = new
        self.register_buffer('mask', torch.as_tensor(mask, dtype=torch.bool).reshape(1, 29))

    def forward(self, x):
        return torch.where(self.mask, self.old(x), self.new(x))


def build(a, b, old, new, label, joints, ex):
    hp = Path('boundary') / f'gpu1_u{b}' / 'after1/hardware.json'
    hw = json.loads(hp.read_text())
    mask = np.zeros(29, dtype=bool)
    for name in joints:
        mask[hw['actor_indices'][hw['order_physx'].index(name + '_joint')]] = True
    assert mask.sum() == len(joints)
    name = f'gpu1_swap{b}_{label}'
    d = Path('pilots') / name / name
    assert not (d.parent / 'traces.tar').exists()
    (d / 'params').mkdir(exist_ok=True, parents=True)
    (d / 'exported').mkdir(exist_ok=True)
    shutil.copyfile(new[0] / 'params/env.yaml', d / 'params/env.yaml')
    enc = d / 'exported/0-depth_encoder.onnx'
    out = d / 'exported/actor.onnx'
    shutil.copyfile(new[0] / 'exported' / enc.name, enc)
    base, donor = ex.StairMeanPolicy().eval(), ex.StairMeanPolicy().eval()
    base.load_state_dict(new[2], strict=True)
    donor.load_state_dict(old[2], strict=True)
    base.actor = Switch(donor.actor, base.actor, mask).eval()
    ir = ex._export_module(base.actor, torch.zeros((1, 896)), out, opset=new[1]['opset_version'])
    parity = ex._verify_parity(base, enc, out)
    # Check the actual exported graph against the two independently exported source networks.
    opts = ex.ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sessions = [ex.ort.InferenceSession(str(f), opts, providers=['CPUExecutionProvider']) for f in
                [old[0] / 'exported/actor.onnx', new[0] / 'exported/actor.onnx', out]]
    rng = np.random.default_rng(427)
    err = 0.
    for _ in range(64):
        x = rng.standard_normal((1, 896)).astype('f')
        o, n, r = [s.run(None, {s.get_inputs()[0].name: x})[0] for s in sessions]
        err = max(err, float(np.max(abs(r - np.where(mask, o, n)))))
        assert np.isfinite(r).all() and err < 1e-5
    plan = dict(old_actor=old[1]['files']['actor.onnx'], new_actor=new[1]['files']['actor.onnx'],
                donor=a, base=b, joint_names=joints, indices=np.flatnonzero(mask).tolist())
    parents = dict(actor=hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
                   encoder=new[1]['sha256'])
    key = hashlib.sha256(json.dumps(parents, sort_keys=True).encode()).hexdigest()
    export = dict(checkpoint=None, update=None, sha256=key, parents=parents,
                  files={p.name: ex.sha256_file(p) for p in (out, enc)}, parity=parity,
                  opset_version=new[1]['opset_version'], ir_version=dict(new[1]['ir_version'], actor=ir),
                  policy='Offline joint-output ablation only', plan=plan, source_max_abs_diff=err)
    assert export['files'][enc.name] == new[1]['files'][enc.name]
    meta = dict(model_name=name, category='OFFLINE_MODULE_CROSS', update=None, pt_sha256=None,
                module_pair_sha256=key, onnx_parity_e2e_max_abs_diff=parity['end_to_end_max_abs_diff'])
    for f, obj in [('export.json', export), ('meta.json', meta)]:
        (d / f).write_text(json.dumps(obj, indent=2) + '\n')
    print(name, plan['indices'], err, meta['onnx_parity_e2e_max_abs_diff'])


if __name__ == '__main__':
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    import export_pt_to_onnx as ex
    torch.set_num_threads(1)
    a, b = 1000, 1050
    old, new = load(a, ex), load(b, ex)
    ankle = ['right_ankle_pitch']
    leg = ['left_hip_pitch', 'left_knee']
    variants = [('ankle', ankle), ('leg', leg), ('both', ankle + leg), ('hip', leg[:1]), ('knee', leg[1:])]
    selected = set(sys.argv[2:]) or {label for label, _ in variants}
    assert selected <= {label for label, _ in variants}
    for label, coords in variants:
        if label not in selected:
            continue
        build(a, b, old, new, label, coords, ex)
