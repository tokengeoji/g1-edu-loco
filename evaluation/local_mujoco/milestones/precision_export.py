"""Re-export an exact FP32 checkpoint with FP64 accumulation for actor GEMMs."""
from pathlib import Path
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_pt_to_onnx as ex
import torch


class AccurateLinear(torch.nn.Linear):
    def forward(self, x):
        return torch.nn.functional.linear(x.double(), self.weight.double(), self.bias.double()).float()


def main(folder):
    model = folder.name
    ck, = folder.glob('after*/*.pt')
    expected = json.loads(ck.with_suffix('.json').read_text())
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    if expected['checkpoint_sha256'] != sha:
        raise ValueError('Checkpoint digest')
    ex.PUBLIC_ENV_YAML = Path.home() / 'g1-local-eval/models/public_stair/params/env.yaml'
    base = ex.StairMeanPolicy
    class Accurate(base):
        def __init__(self):
            super().__init__()
            for i, layer in enumerate(self.actor):
                if isinstance(layer, torch.nn.Linear):
                    self.actor[i] = AccurateLinear(layer.in_features, layer.out_features)
    ex.StairMeanPolicy = Accurate
    out = folder / model
    ex.export_checkpoint(ck, out)
    original = base().eval()
    original.load_state_dict(ex._load_checkpoint(ck)['mean_policy'], strict=True)
    parity = ex._verify_parity(original, out/'exported/0-depth_encoder.onnx', out/'exported/actor.onnx')
    info = json.loads((out/'export.json').read_text())
    if info['update'] != int(model.split('_u')[1]) or info['sha256'] != sha:
        raise ValueError('Checkpoint identity')
    info.update(parity=parity, actor_accumulation='fp64 GEMM, fp32 activation, fp32 original reference')
    (out/'export.json').write_text(json.dumps(info, indent=2))
    (out/'meta.json').write_text(json.dumps(dict(model_name=model, update=info['update'],
        pt_sha256=sha, category='NEW_RUN', onnx_parity_e2e_max_abs_diff=parity['end_to_end_max_abs_diff'])))
    print(model, parity['actor_max_abs_diff'], parity['end_to_end_max_abs_diff'])


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        main(Path(arg))
