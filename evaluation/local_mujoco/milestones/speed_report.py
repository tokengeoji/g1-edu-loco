"""Compare fixed command speeds, reusing all integrity checks from independent-panel evaluation."""
from pathlib import Path
import json
import sys
from confirmation import aggregate
from panel import PANEL
from verify_series import sha
from verify_ticks import require


def compare(root):
    data={}
    for s in [45,50,55]:
        p=root if s==50 else root.with_name(root.name+f'_v_{s}')
        for part in ('exported/actor.onnx','exported/0-depth_encoder.onnx','feedback.onnx',
                     'feedback.json','residual.json'):
            require(sha(p/p.name/part)==sha(root/root.name/part),'different controller')
        v=aggregate(p,root,PANEL,s/100)
        v['actual_minus_command_mps']={side:v['evaluation'][side]['mean_vx']-s/100
                                       for side in ['UP','DOWN']}
        data[str(s)]=v
    return data


if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    data=compare(root)
    out.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
