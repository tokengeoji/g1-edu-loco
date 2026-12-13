"""Round 2 native rollout 322 lane 64 lateral readback and limits of the correction."""
import numpy as np
import pytest
import torch

from simulation.isaaclab.stair_domain import sample
from simulation.isaaclab.stair_reset_readback import check_reset
from simulation.isaaclab.stair_straight_exposure import balance_entry_pose


def scene():
    draws = sample("entry-pose-v1", 31001, 322, 75, 1)
    balance_entry_pose(draws,31001,322)
    n = 75
    baseline = torch.zeros(n,3)
    baseline[:,1] = 8*torch.arange(n)
    delta = torch.tensor([[0.,r["y_m"],r["yaw_rad"]] for r in draws])
    root = torch.zeros(n,13)
    root[:,:2] = baseline[:,:2] + delta[:,:2]
    root[:,3] = (delta[:,2]*.5).cos()
    root[:,6] = (delta[:,2]*.5).sin()
    q = torch.zeros(n,29)
    class MockScene:
        def __init__(self):
            self.state = {"torso_pose":root[:,:7].clone()}
            self.writes = []
        def _write_state(self, revised, joints, velocities, all_efforts, ids):
            assert all_efforts.shape == (n,29) and joints.shape == velocities.shape == (len(ids),29)
            self.writes.append(ids.tolist())
            # A 1:1 rigid translation at fixed yaw, with the same float32 lattice as the stored pose.
            self.state["torso_pose"][ids,1] += (revised[:,1] - root[ids,1])
        def _read_state(self):
            return self.state
    return MockScene(), root, q, torch.zeros_like(q), baseline, delta


def test_native_signed_rollout322_one_ulp_miss_is_corrected_with_original_tolerance():
    env,root,q,z,b,d = scene()
    assert float(d[64,1]) == np.float32(.08863471494883604)
    assert check_reset(env,root,q,z,b,d) is None and not env.writes
    env.state["torso_pose"][64,1] = 512.0885620117188
    untouched = env.state["torso_pose"].clone()
    note = check_reset(env,root,q,z,b,d)
    assert note["slots"] == [64] and env.writes == [[64]]
    assert note["before_error_y_m"] == [7.270276546478271e-05]
    assert note["after_world_y_m"] == [512.088623046875]
    assert note["after_error_y_m"] == [1.1667609214782715e-05]
    mask = torch.arange(75)!=64
    assert torch.equal(env.state["torso_pose"][mask], untouched[mask])


@pytest.mark.parametrize("bad",["two_ulp","near_lane","x","yaw","nan","retry_failed"])
def test_other_reset_violations_remain_strict(bad):
    env,root,q,z,b,d = scene()
    pose = env.state["torso_pose"]
    pose[64,1] = 512.0885620117188
    if bad=="two_ulp": pose[64,1] = 512.0885009765625
    if bad=="near_lane": pose[0,1]+=8.e-5
    if bad=="x": pose[64,0]+=8.e-5
    if bad=="yaw": pose[64,6]+=.001
    if bad=="nan": pose[64,1]=torch.nan
    if bad=="retry_failed":
        env._write_state=lambda *args:env.writes.append(args[-1].tolist())
    with pytest.raises(RuntimeError,match="verification reset delta"):
        check_reset(env,root,q,z,b,d)
    assert env.writes == ([[64]] if bad=="retry_failed" else [])
