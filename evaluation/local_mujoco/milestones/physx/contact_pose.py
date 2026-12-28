"""Validate tread 10 contact geometry from measured G1 joint states, without advancing physics."""
from pathlib import Path
import json
import io
import tarfile
import sys
import numpy as np
import mujoco as mj


def inspect(m,d,z):
    rec = json.loads(str(z['record']))
    assert rec['di']=='DOWN' and rec['hz']==200 and rec['n']==10
    q = z['state'][:,:29]
    ids = [m.joint(k).qposadr[0] for k in z['joint_names'].tolist()]
    bodies = z['body_names'].tolist()
    step = z['geom_names'].tolist().index('iic_tread_10')
    c = z['contact_extra']
    root = z['root']
    out = []
    for side in ('left','right'):
        link = side+'_ankle_roll_link'
        b = m.body(link).id
        points = np.flatnonzero((m.geom_bodyid==b)&((m.geom_contype>0)|(m.geom_conaffinity>0)))
        assert len(points)==4 and np.all(m.geom_type[points]==int(mj.mjtGeom.mjGEOM_SPHERE))
        np.testing.assert_allclose(m.geom_size[points,0],.005,rtol=0,atol=1.e-10)
        rows = c[(c[:,1]==bodies.index(link))&(c[:,2]==step)&(c[:,3]>0)&(c[:,4]>.999999)]
        if not len(rows):
            continue
        ticks,id_ = np.unique(rows[:,0].astype(int),return_inverse=True)
        assert ticks[0]>1
        centers = []
        for t in ticks:
            # Contacts reported by mj_step use the pre-integration state of this tick.
            d.qpos[:7] = root[t-2,:7]
            d.qpos[ids] = q[t-2]
            mj.mj_kinematics(m,d)
            centers.append(d.xpos[b]+m.geom_pos[points]@d.xmat[b].reshape(3,3).T)
        a = np.array(centers)[id_]
        idx = np.linalg.norm(a[:,:,:2]-rows[:,None,5:7],axis=-1).argmin(1)
        xyz = a[np.arange(len(a)),idx]
        err_xy = np.max(abs(xyz[:,:2]-rows[:,5:7]),axis=1)
        zmin = xyz[:,2]-.005
        plane_err = rows[:,7]-.5*rows[:,14]*rows[:,4]
        center_err = 2*rows[:,7]-zmin
        valid = ((xyz[:,0]>=3.61-1.e-8)&(xyz[:,0]<=3.9+1.e-8)&(abs(xyz[:,1])<=.65+1.e-8))
        limited = abs(rows[:,14]+.005)<1.e-8
        missed = abs(plane_err)>=1.e-6
        mask = missed&limited
        if not mask.any():
            continue
        out.append(dict(side=side,n=int(mask.sum()),inside=int(valid[mask].sum()),
                        negative_center=int((xyz[mask,2]<0).sum()),heel=int((idx[mask]<2).sum()),
                        max_xy_error=float(err_xy[mask].max()),max_plane_error=float(abs(center_err[mask]).max()),
                        deepest_mm=float(-zmin[mask].min()*1000),peak_vertical=float(rows[mask,10].max()/rec['weight_n'])))
    return out


def main():
    m = mj.MjModel.from_xml_path('/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml')
    d = mj.MjData(m)
    results = {}
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|*') as tar:
        for item in tar:
            if not item.name.endswith('.npz') or '_DOWN_' not in item.name:
                continue
            with np.load(io.BytesIO(tar.extractfile(item).read())) as z:
                key = Path(item.name).stem
                assert key not in results
                results[key] = inspect(m,d,z)
    print(json.dumps(dict(version=mj.__version__,episodes=results),allow_nan=False))


if __name__=='__main__':
    main()
