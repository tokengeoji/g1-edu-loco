"""Compare deployed actions with the complete training-time mean on the same saved inputs."""
import io
from pathlib import Path
import sys
import tarfile
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from adapt_export import ex, read, save, sha, export_residual


def check(d,net=None):
    torch.set_num_threads(1)
    meta = read(d/'checkpoint.json')
    if net is None:
        assert meta['base_pt_sha256']==sha(next((d/'after1').glob('*.pt')))
        net = ex.StairMeanPolicy().eval()
        net.load_state_dict(ex._load_checkpoint(next((d/'after1').glob('*.pt')))['mean_policy'])
    correction,_,recipe,model = export_residual.prepare(d)
    assert recipe['base']==meta['base_pt_sha256'] and meta['pt_sha256']==sha(model/'residual.json')
    assert meta['feedback']['feedback_sha256']==sha(model/'feedback.onnx')
    hw = read(d/'after1/hardware.json')
    order = np.argsort(hw['actor_indices'])
    offset = (np.asarray(hw['q_default_rad'],'f')*np.asarray(hw['actor_to_physx_sign'],'f'))[order]
    samples = []
    with tarfile.open(d/'traces.tar','r|*') as tar:
        for f in tar:
            if not f.name.endswith('.npz'):
                continue
            with np.load(io.BytesIO(tar.extractfile(f).read())) as z:
                samples.append({k:z['sample_'+k] for k in ('body','depth','mean','action','context','joint')})
    batch = {k:torch.from_numpy(np.concatenate([r[k] for r in samples])) for k in samples[0]}
    assert len(samples)==read(d/'verified.json')['episodes']
    assert len(batch['mean'])==read(d/'verified.json')['actor_probes']
    q = batch['body'][:,275:304].double()+torch.from_numpy(offset).double()
    joint_error = float((q-batch['joint']).abs().max())
    assert joint_error<1.e-6
    with torch.no_grad():
        # Collection and deployment use a single robot per call on this test engine.
        mean = torch.cat([net(x[None],d[None]) for x,d in zip(batch['body'],batch['depth'],strict=True)])
        action = correction(mean,q,batch['context'])
        graph = correction(batch['mean'],batch['joint'],batch['context'])
    result = dict(checkpoint=meta['base_pt_sha256'],probe_count=len(mean),episodes=len(samples),
                  joint_error_rad=joint_error,mean=float((mean-batch['mean']).abs().max()),
                  feedback=float((graph-batch['action']).abs().max()),
                  full=float((action-batch['action']).abs().max()))
    print(result,flush=True)
    assert max(result[k] for k in ('mean','feedback','full'))<1.e-5
    save(d/'on_policy_inputs.json',result)


if __name__=='__main__':
    check(Path(sys.argv[1]))
