"""Decompose policy changes on measured, frozen training observations from excluded seeds."""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import numpy as np
import torch
from torch.distributions import Independent, Normal, kl_divergence
sys.path.insert(0,str(Path(__file__).resolve().parent))
from adapt_export import read, sha, ex, export_residual


def prepare_inputs(archive,reference):
    """Make the common panel once from the four original decision archives."""
    reference.mkdir(exist_ok=True)
    for side in ('x','y'):
        tag = 'gpu1_ppo_346_f'+side
        info = read(archive/(tag+'_sample.json'))
        for window in (0,1):
            name = f'{tag}_batch{window}.npz'
            path = archive/name
            digest = sha(path)
            assert digest==info['windows'][window]['batch']
            with np.load(path,allow_pickle=False) as z:
                assert len(z['slot'])==5880
                index = np.arange(5880)
                mask = (index//14)%5==index%14%5
                rows = {k:z[k][mask] for k in ('raw_action','episode_tick','old_log_prob','feedback_memory','slot')}
                rows.update(source_sha=digest,body=z['critic_input'][mask,:768],
                            depth=z['depth_frames'][z['depth_index'][mask]])
                dest = reference/name
                if dest.exists():
                    with np.load(dest) as saved:
                        for k,v in rows.items():
                            np.testing.assert_array_equal(v,saved[k])
                else:
                    np.savez_compressed(dest,**rows)


def inputs(source):
    data = []
    names = {}
    for letter in ('x','y'):
        prefix = f'gpu1_ppo_346_f{letter}'
        meta = read(Path('upload')/(prefix+'_sample.json'))
        assert meta['seed']==(31003 if letter=='x' else 31004)
        for i in range(2):
            name = f'{prefix}_batch{i}.npz'
            with np.load(source/name) as z:
                assert str(z['source_sha'])==meta['windows'][i]['batch']
                names[name] = str(z['source_sha'])
                data.append({k:torch.from_numpy(z[k]) for k in z.files if k!='source_sha'})
    return names, {k:torch.cat([q[k] for q in data]) for k in data[0]}


def change(base,current):
    # Entries are ordered as (old or new Actor, old or new depth encoder).
    a00,a01,a10,a11 = current
    torch.testing.assert_close(a00,base,rtol=0,atol=1.e-6)
    actor = .5*((a10-a00)+(a11-a01))
    encoder = .5*((a01-a00)+(a11-a10))
    torch.testing.assert_close(actor+encoder,a11-base,rtol=0,atol=1.e-6)
    return a11-base,actor,encoder


@torch.no_grad()
def analyze(base_path,candidate,source):
    torch.set_num_threads(1)
    parent = '8cb6d411c41db75a2263ee070162842b734aed4044499f8f46648480d06cbc34'
    assert sha(base_path)==parent
    snapshots = [torch.load(p,weights_only=True,map_location='cpu') for p in (base_path,candidate)]
    meta = snapshots[1]['metrics']
    assert meta['run_id']=='local-f200b' and meta['original_checkpoint']==parent
    assert sha(candidate)==read(candidate.with_suffix('.json'))['checkpoint_sha256']
    nets = [ex.StairMeanPolicy().eval(),ex.StairMeanPolicy().eval()]
    for net,s in zip(nets,snapshots):
        net.load_state_dict(s['mean_policy'])
    names,x = inputs(source)
    pilot = Path('pilots/gpu1_physxfit_200')
    correction,_,recipe,folder = export_residual.prepare(pilot)
    assert recipe['base']==parent and sha(folder/'feedback.onnx')==meta['feedback_sha256']
    hw = read(pilot/'after1/hardware.json')
    index = np.argsort(hw['actor_indices'])
    joint_names = [hw['order_physx'][j] for j in index]
    sign = torch.tensor(hw['actor_to_physx_sign'])[index]
    nominal = torch.tensor(hw['q_default_rad'])[index]*sign
    body,depth,memory = x['body'],x['depth'],x['feedback_memory']
    assert body.shape==(4704,768) and depth.shape==(4704,8,18,32)
    assert torch.equal(memory[:,1],(x['episode_tick']//4-50).clamp_min(0).float())
    context = torch.stack((depth[:,-1].mean((1,2)),memory[:,0],body[:,69],.02*memory[:,1].double()),dim=1)
    q = nominal.double()+body[:,275:304].double()
    features = [torch.cat([m.encoder(z) for z in depth.split(256)]) for m in nets]
    y = [correction(m.actor(torch.cat((body,f),1)),q,context).double() for m in nets for f in features]
    total,head,encoder = change(y[0],y)
    std0,std1 = [s['log_std'].exp() for s in snapshots]
    old = Independent(Normal(y[0].float(),std0),1)
    error = float(abs(old.log_prob(x['raw_action'])-x['old_log_prob']).max())
    assert error<=3.e-4
    # Convert each component of mean movement into a signed target change in physical joint order.
    motor = correction.scale*sign*1000
    before = Independent(Normal(y[0],std0.double()),1)
    kl = kl_divergence(before,Independent(Normal(y[3],std1.double()),1))
    width = kl_divergence(before,Independent(Normal(y[0],std1.double()),1))
    displacement = .5*(total/std1).square().sum(1)
    torch.testing.assert_close(width+displacement,kl)
    def rms(t):
        return float(t.square().mean().sqrt())
    def group(mask):
        full,a,b = (u[mask]*motor for u in (total,head,encoder))
        assert len(full)>0
        dq = torch.tensor(hw['kp_nm_per_rad'])[index].double()*full/1000
        return dict(n=len(full),kl=float(kl[mask].mean()),mean_kl=float(displacement[mask].mean()),
                    width_kl=float(width[mask].mean()),rms_mrad=rms(full),head_mrad=rms(a),
                    encoder_mrad=rms(b),mean_error_p95_mrad=float(torch.quantile(full.abs(),.95)),
                    p_term_rms_nm=rms(dq),correlation=float((a*b).mean())/(rms(a)*rms(b)),
                    axes={k:dict(full=rms(full[:,j]),head=rms(a[:,j]),encoder=rms(b[:,j]),
                                 mean_mrad=float(full[:,j].mean()),p_term_rms_nm=rms(dq[:,j]))
                          for j,k in enumerate(joint_names)})
    def saturation(mask):
        # Probability of an EDU position target clamp. It is not a measured joint trip.
        def clipping(mu,std):
            indices = np.asarray(hw['actor_indices'])
            signs = np.asarray(hw['actor_to_physx_sign'])
            scales = np.asarray(hw['action_scale_rad'])
            lo,hi = [np.asarray(hw[k]) for k in ('position_lower_rad','position_upper_rad')]
            position = np.asarray(hw['q_default_rad'])+mu[mask].numpy()[:,indices]*signs*scales
            spread = std.numpy()[indices]*scales
            assert (spread>0).all() and ((position>=lo)&(position<=hi)).all()
            p = torch.special.ndtr(torch.from_numpy((lo-position)/spread))
            p += torch.special.ndtr(torch.from_numpy((position-hi)/spread))
            return dict(any_pct=float(100*(1.-(1.-p).prod(1)).mean()),
                        pct_by_joint=dict(zip(hw['order_physx'],(100*p.mean(0)).tolist())))
        return {k:clipping(mu,std) for k,mu,std in [
            ('base_mean_base_std',y[0],std0),('new_mean_base_std',y[3],std0),
            ('base_mean_new_std',y[0],std1),('new_mean_new_std',y[3],std1)]}
    moving = body[:,69]>0
    up = x['slot']%2==0
    result = dict(B=meta['local_update'],original_checkpoint=parent,checkpoint=sha(candidate),
                  decision_sources=names,old_logp_error=error,
                  up=group(up&moving),down=group(~up&moving),stand=group(~moving))
    for label,mask in (('up',up&moving),('down',~up&moving),('stand',~moving)):
        result[label]['clamp_expectation'] = saturation(mask)
    return result


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare_inputs(Path(sys.argv[2]),Path('audit/f200b_reference'))
        sys.exit(0)
    n = int(sys.argv[1])
    ck = Path(f'pilots/gpu1_f200b_{n}/after1/update-{n+346:06}.pt')
    out = analyze(Path(os.environ['G1_EARLY_UPDATE']),ck,Path('audit/f200b_reference'))
    for key in ('up','down','stand'):
        r=out[key]
        print(key,r['n'],[round(r[k],6) for k in ('kl','width_kl','rms_mrad','head_mrad','encoder_mrad','correlation')],
              sorted(r['axes'],key=lambda j:-r['axes'][j]['full'])[:2])
    print('replay',out['old_logp_error'])
    Path(f'reports/gpu1_f200b_{n}_drift.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
