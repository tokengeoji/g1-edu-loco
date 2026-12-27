"""Check fixed initial states, actuator mapping and original reference bounds."""
import json
import hashlib
import io
from pathlib import Path
import sys
import tarfile
import numpy as np
from verify_ticks import require

PANEL='3c186dee42c1edf730fc998c4fc8c5ad2207139edc79421662751a7f11f8e3e1'


def check(d, matrix, expected_sha=PANEL):
    require(hashlib.sha256(matrix.read_bytes()).hexdigest()==expected_sha,'panel digest')
    episodes={(r['direction'],r['index']):r for r in json.loads(matrix.read_text())['episodes']}
    hw=json.loads((d/('after'+d.name[3])/'hardware.json').read_text())
    peak=0.
    with tarfile.open(d/'traces.tar','r|*') as tar:
        for member in tar:
            if not member.name.endswith('.npz'):
                continue
            with np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False) as z:
                r=json.loads(str(z['record']))
                ep=episodes.pop((r['di'],r['index']))
                require((ep['dist_to_first_step_m'],ep['initial_y_m'],ep['seed'],ep['initial_yaw_deg'])==
                        (r['dist'],r['initial_y_m'],r['seed'],0.),'starting conditions')
                require(.4<=r['dist']<=.7 and abs(r['initial_y_m'])<=.1,'range')
                require(r['profile']==int(d.name[3]) and r['hz']==hw['physics_hz'] and
                        r['depth']==hw['depth_hz'] and hw['policy_hz']==50,'clocks')
                names=z['joint_names'].tolist()
                order=[names.index(j) for j in hw['order_physx']]
                sign=np.array([-1 if j.startswith('waist_') else 1 for j in hw['order_physx']])
                require(order==hw['actor_indices'] and sorted(order)==list(range(29)),'permutation')
                require(np.array_equal(sign,hw['actor_to_physx_sign']),'waist signs')
                u=z['control']
                target=hw['q_default_rad']+sign*hw['action_scale_rad']*u[:,36:][:,order]
                error=float(abs(target-u[:,7:36][:,order]).max())
                require(error<1e-6,'action mapping')
                if 'preproject' in z:
                    # Check the action projection independent of PD saturation.
                    pre=hw['q_default_rad']+sign*hw['action_scale_rad']*z['preproject'][:,order]
                    projected=np.clip(pre,np.asarray(hw['position_lower_rad'])+2e-6,
                                        np.asarray(hw['position_upper_rad'])-2e-6)
                    require(np.max(abs(projected-target))<1e-6,'projected action')
                    require((u[:,7:36]>=z['bounds'][2]).all() and
                            (u[:,7:36]<=z['bounds'][3]).all(),'command within EDU limits')
                peak=max(peak,error)
                limits=np.vstack((np.asarray(hw['position_trip_urdf_bounds_rad']).T,
                         hw['position_lower_rad'],hw['position_upper_rad'],hw['max_speed_rad_s'],
                         hw['max_motor_torque_nm']))
                require(np.allclose(limits,z['bounds'][:,order],atol=1e-6,rtol=0),'bounds')
    require(not episodes,'missing starts')
    print(d,peak,flush=True)


if __name__=='__main__':
    for path in sys.argv[2:]:
        check(Path(path),Path(sys.argv[1]))
