"""Match feedback memory across auto-resets, shuffled minibatches and the ONNX evaluator."""
from pathlib import Path
import torch
from observed_feedback import ObservedFeedback
from compare_mirror import load_policy
import onnxruntime as ort
import numpy as np
def session(p):
 opt=ort.SessionOptions()
 opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
 return ort.InferenceSession(str(p),providers=['CPUExecutionProvider'],sess_options=opt)
torch.backends.cudnn.allow_tf32=False
m=load_policy(346).cuda().eval()
with np.load('physx/roll_u346t/batch0.npz') as z:
 x=z['critic_input'][:,:768].reshape(420,14,768)
 y=z['depth_frames'][z['depth_index']].reshape(420,14,8,18,32)
 age=z['episode_tick'].reshape(420,14)
 x0=x.reshape(-1,768)
 y0=y.reshape(-1,8,18,32)
reset=(x[:,:,-29:]==0).all(-1)
np.testing.assert_array_equal(reset,age==0)
t,j=np.indices(age.shape)
first=t-age//4
z=np.stack((y[first,j,-1].mean((2,3)),(age//4-50).clip(min=0)),axis=-1).reshape(-1,2)
for name in ('gpu1_physxfit_200','gpu1_cap10_550'):
 path=Path('pilots')/name
 h=ObservedFeedback(m,path).cuda()
 actor=session(path/name/'feedback.onnx')
 with torch.no_grad():
  hist=torch.stack([h(torch.as_tensor(a,device='cuda'),torch.as_tensor(b,device='cuda'))for a,b in zip(x,y)]).flatten(0,1)
  stored=h.take(len(x))
  np.testing.assert_allclose(z,stored.cpu().numpy(),atol=2.e-7,rtol=0.)
  b=torch.as_tensor(x0,device='cuda');d=torch.as_tensor(y0,device='cuda')
  v=h(torch.cat((b,stored),dim=-1),d)
  raw=m(b,d)
  print(name,'max replay',float((v-hist).abs().max()))
  diffs=[]
  for i in np.linspace(0,len(v)-1,512,dtype=int):
   sig=b[i:i+1]
   c=torch.stack((d[i:i+1,-1].mean((1,2)),stored[i:i+1,0],sig[:,69],stored[i:i+1,1].double()*.02),1)
   q=h.nominal+sig[:,275:304].double()
   feed=dict(mean=raw[i:i+1].cpu().numpy(),joint=q.cpu().numpy(),context=c.cpu().numpy())
   if h.feedback.has_roll_cap:feed['velocity']=(sig[:,507:536].double()/.05).cpu().numpy()
   r=actor.run(None,feed)[0]
   diffs.append(abs(r-v[i:i+1].cpu().numpy()).max())
  print('feedback ONNX',max(diffs),len(diffs))
  assert max(diffs)<5.e-6 and float((v-hist).abs().max())<2.e-5
