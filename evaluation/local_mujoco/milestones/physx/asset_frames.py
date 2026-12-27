"""Compare USD joint anchors and MJCF parent translations in the two simulation assets."""
from pathlib import Path
from xml.etree import ElementTree
import hashlib
import json
import sys


def xml_joints(p):
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='423e28bd718b19f7a65cda539b6f794ddbb268b4b9bdbd85f4bd982b30729617'
    out={}
    for parent in ElementTree.parse(p).iter('body'):
        for body in parent.findall('body'):
            joint=body.find('joint')
            if joint is not None:
                out[joint.attrib['name']]=[[el.get('name'),list(map(float,obj.get('pos','0 0 0').split()))]
                                           for el,obj in [(parent,body),(body,joint)]]
    return out


def usd_joints(p):
    from pxr import Usd,UsdPhysics
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='cfed730bb043c42708260f25bf3bdf49ac80deed5d5a49384721b8e01059a96e'
    scene=Usd.Stage.Open(str(p))
    out={}
    for element in scene.Traverse():
        if element.IsA(UsdPhysics.Joint):
            joint=UsdPhysics.Joint(element)
            entries=[]
            for rel,anchor in [(joint.GetBody0Rel(),joint.GetLocalPos0Attr()),
                               (joint.GetBody1Rel(),joint.GetLocalPos1Attr())]:
                entries.append([str(rel.GetTargets()[0]).split('/')[-1] if rel.GetTargets() else '',
                                list(anchor.Get())])
            out[str(element.GetName())]=entries
    return out


def compare(u,x):
    assert len(u)==len(x)==29 and set(u)==set(x)
    table=[]
    for name in x:
        assert [a[0] for a in u[name]]==[a[0] for a in x[name]]
        p0,p1=[a[1] for a in u[name]]
        m0,m1=[a[1] for a in x[name]]
        assert all(abs(v-w)<1.e-5 for v,w in zip(p1,m1))
        diff=[round(1000*(v-w),4) for v,w in zip(p0,m0)]
        if max(map(abs,diff))>1.e-3:
            table.append(dict(joint=name,body=u[name][1][0],usd_parent_m=p0,mj_parent_m=m0,delta_mm=diff))
    return dict(joints=len(u),changes=table)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='xml':
        result=xml_joints(Path(sys.argv[2]))
    elif mode=='usd':
        result=usd_joints(Path(sys.argv[2]))
    elif mode=='compare':
        result=compare(*[json.loads(Path(f).read_text()) for f in sys.argv[2:]])
    else:
        raise ValueError(mode)
    print(json.dumps(result,indent=2,allow_nan=False))
