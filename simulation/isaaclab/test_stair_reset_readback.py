"""Origin-local G1 FK and five actual PhysX failures at the 256 and 512 m binades."""
from types import SimpleNamespace

import pytest
import torch

from simulation.isaaclab.stair_domain import sample
from simulation.isaaclab.stair_reset_readback import TOLERANCE, check_reset
from simulation.isaaclab.stair_straight_exposure import balance_entry_pose

# Actual near-origin XY from native release, then turned torso Y, issued root Y,
# link Ys after the write, and torso Y observed at the best representable root.
REF = torch.tensor([[-3.666219e-12,0.], [1.8626451e-9,5.675247e-10],
                    [-.00396349281,1.897206e-9],[-.00396349141,1.949957e-9]])
CASES = [
    (322,64,511.9998474121094,512.0887451171875,
     [512.0887451171875,512.0887451171875,512.088623046875,512.0885620117188],512.088623046875),
    (326,64,512.,511.9042663574219,
     [511.9042663574219,511.9042663574219,511.90435791015625,511.90435791015625],511.9042663574219),
    (328,32,255.99974060058594,256.08673095703125,
     [256.08673095703125,256.08673095703125,256.08648681640625,256.0865173339844],256.0864562988281),
    (398,32,255.9999237060547,256.01824951171875,
     [256.01824951171875,256.01824951171875,256.0181884765625,256.0182189941406],256.0181579589844),
    (449,64,511.9997863769531,512.099365234375,
     [512.099365234375,512.099365234375,512.09912109375,512.0990600585938],512.0991821289062),
]


class Scene:
    def _read_state(self):
        return self.state

    def _write_state(self, updated, joints, velocities, efforts, ids):
        assert efforts.shape == (75,29) and joints.shape == velocities.shape == (len(ids),29)
        self.writes.append(ids.tolist())
        links = self.robot.data.body_link_pose_w
        links[ids,:,1] += (updated[:,1]-self.state["root"][ids,1])[:,None]
        self.state["root"][ids,1] = updated[:,1]
        self.state["torso_pose"][ids,1] = links[ids,-1,1]


def scene(update,seed=31001):
    draws = sample("entry-pose-v1", seed, update, 75, 1)
    balance_entry_pose(draws,seed,update)
    deltas = torch.tensor([[0.,r["y_m"],r["yaw_rad"]] for r in draws])
    baseline = torch.zeros(75,3)
    baseline[:,1] = torch.arange(75)*8
    roots = torch.zeros(75,13)
    roots[:,3] = 1.
    roots[:,1] = baseline[:,1]
    joints = torch.zeros(75,29)
    initial = dict(root=roots.clone(),q=joints.clone())
    yaw = deltas[:,2]
    roots[:,3] = (.5*yaw).cos()
    roots[:,6] = (.5*yaw).sin()
    relative = yaw.double().sin()[:,None]*REF[:,0]+yaw.double().cos()[:,None]*REF[:,1]
    turned = dict(root=roots.clone(),torso_pose=roots[:,:7].clone())
    turned["torso_pose"][:,1] = (roots[:,1].double()+relative[:,-1]).float()
    roots[:,1] += baseline[:,1]+deltas[:,1]-turned["torso_pose"][:,1]
    links = torch.zeros(75,4,7)
    links[:,:,1] = (roots[:,1,None].double()+relative).float()
    links[:,0,1] = roots[:,1]
    pose = roots[:,:7].clone()
    pose[:,1] = links[:,-1,1]
    env = Scene()
    env.writes = []
    env.robot = SimpleNamespace(data=SimpleNamespace(body_link_pose_w=links))
    env.state = dict(root=roots.clone(),torso_pose=pose,q=joints.clone(),dq=joints.clone())
    return env,roots,joints,joints.clone(),baseline,deltas,(initial,turned,0,list(range(4)),REF)


def native(r):
    update,lane,turned_y,issued_y,links_y,_ = r
    env,root,q,z,b,d,source = scene(update)
    source[1]["torso_pose"][lane,1] = turned_y
    computed = b[lane,1] + (b[lane,1]+d[lane,1]-turned_y)
    assert computed == issued_y
    root[lane,1] = env.state["root"][lane,1] = issued_y
    env.robot.data.body_link_pose_w[lane,:,1] = torch.tensor(links_y)
    env.state["torso_pose"][lane,1] = links_y[-1]
    return env,root,q,z,b,d,source


@pytest.mark.parametrize("r",CASES,ids=[str(r[0]) for r in CASES])
def test_recorded_waist_link_resets(r):
    args = native(r)
    env = args[0]
    result = check_reset(*args)
    assert result["slots"] == [r[1]] and env.writes == [[r[1]]]
    assert result["after_world_y_m"] == [r[-1]] and max(result["after_error_y_m"]) <= TOLERANCE
    assert result["unaffected_state_rows_bitwise"] == 74
    assert check_reset(*args) is None


@pytest.mark.parametrize("error",["wrong_link","wrong_root","near_lane","x","yaw","nan","stale","other_lane"])
def test_unrelated_geometry_control_and_cross_lane_failures_rejected(error):
    args = native(CASES[0])
    env,root,q,z,b,d,source = args
    pose = env.state["torso_pose"]
    if error=="wrong_link": env.robot.data.body_link_pose_w[64,1,1]+=.001
    if error=="wrong_root": env.state["root"][64,1]+=.001
    if error=="near_lane": pose[0,1]+=.00008
    if error=="x": pose[64,0]+=.00008
    if error=="yaw": pose[64,6]+=.001
    if error=="nan": pose[64,1]=torch.nan
    if error=="stale": env._write_state=lambda *a:env.writes.append(a[-1].tolist())
    if error=="other_lane":
        original_write=env._write_state
        def leak(*a):
            original_write(*a)
            env.state["dq"][3,27]=.01
        env._write_state=leak
    with pytest.raises(RuntimeError,match="verification reset delta"):
        check_reset(*args)
    assert env.writes == ([[64]] if error in ("stale","other_lane") else [])


def test_balanced_grid_across_many_seeded_rotations():
    for seed in (101,31001,123456,300721):
        for update in range(320,344):
            args = scene(update,seed)
            env,_,_,_,baseline,deltas,_ = args
            pose = env.state["torso_pose"]
            before = pose.clone()
            failed = (pose[:,1]-baseline[:,1]-deltas[:,1]).abs() > TOLERANCE
            check_reset(*args)
            assert torch.equal(before[~failed],pose[~failed])
            assert ((pose[:,1]-baseline[:,1]-deltas[:,1]).abs()<=TOLERANCE).all()
