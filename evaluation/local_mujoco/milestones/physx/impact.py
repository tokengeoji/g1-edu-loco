"""Locate the physical collision shape nearest to each positive shin contact."""
from pathlib import Path
import sys,json
import numpy as np
from collections import Counter
def local(rel,q):
    w=q[:,0:1];axis=-q[:,1:]
    cross=2*np.cross(axis,rel)
    return rel+w*cross+np.cross(axis,cross)

def measure(p):
    m=json.load(open(p/'meta.json'))
    r=json.load(open(p/'verified.json'))
    rows=[]
    for f in sorted(p.glob('physx-*.npz')):
        with np.load(f) as z:
            c=z['contact']
            k0=z['tick'][0]
            for side in ['right','left']:
                link=side+'_knee_link'
                which=m['links'].index(link)
                contact=c[(c[:,2]==which)&(c[:,5]>0)]
                if not contact.size:continue
                t,j,k,g,s=contact[:,:5].astype(int).T
                parts=[m['terrain'][a][0][b] for a,b in zip(g,s)]
                shape=np.full(len(t),-1)
                dist=np.full(len(t),np.nan)
                if 'knee_pose' in z:
                    pose=z['knee_pose'][t-k0,j,int(side=='right')]
                    point=local(contact[:,6:9]-pose[:,:3],pose[:,3:])
                    gaps=[]
                    for label,v in m['shapes'].items():
                        if not label.startswith(link+'/'):continue
                        mat=np.array(v['xform'])
                        body=(point-mat[3,:3])@mat[:3,:3].T
                        plane=np.c_[np.linalg.norm(body[:,:2],axis=1)-float(v['attrs']['radius']),np.abs(body[:,2])-float(v['attrs']['height'])/2]
                        gaps.append(np.linalg.norm(np.maximum(plane,0),axis=1)+np.minimum(plane.max(1),0))
                    shape=np.argmin(np.abs(gaps),axis=0)
                    dist=np.min(np.abs(gaps),axis=0)
                for a,b,e,u,x,slot in zip(t,j,parts,shape,contact,dist):
                    record=r['episodes'][b]
                    rows.append((record['id'],int(a),side,e,int(u),float(x[5]),float(x[12]),float(slot),x[6:9].tolist(),x[9:12].tolist()))
    rows.sort(key=lambda v:(v[0],v[1]))
    return rows
def summary(paths):
    rows=sum((measure(Path(p)) for p in paths),[])
    first={}
    for x in rows:first.setdefault(x[0],x)
    return dict(any=len(first),per_leg=dict(Counter(x[2] for x in rows)),per_surface=dict(Counter(x[3] for x in rows)),
                first_leg=dict(Counter(x[2] for x in first.values())),first_surface=dict(Counter(x[3] for x in first.values())),
                first_time_s=np.percentile([x[1]*.005 for x in first.values()],[10,50,90]).tolist() if rows else [],
                shape=dict(Counter(x[4] for x in rows)),first_shape=dict(Counter(x[4] for x in first.values())),
                force=np.percentile([x[5] for x in rows],[50,90,100]).tolist() if rows else [],
                separation=np.percentile([x[6] for x in rows],[0,10,50,90,100]).tolist() if rows else [],
                surface_distance=np.percentile([x[7] for x in rows if x[4]>=0],[50,90,100]).tolist() if any(x[4]>=0 for x in rows) else [],
                positive_separation=sum(x[6]>0. for x in rows))
if __name__=='__main__':print(json.dumps(summary(sys.argv[1:])))
