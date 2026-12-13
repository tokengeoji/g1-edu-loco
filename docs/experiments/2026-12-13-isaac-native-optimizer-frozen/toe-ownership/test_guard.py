import numpy as np
from simulation.isaaclab.stair_entry_bilateral_guard import BilateralToeGuard,select_guard_owner
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
from simulation.isaaclab.stair_entry_readiness_v2 import FirstTread
from simulation.isaaclab.stair_policy import load_config
from pathlib import Path

def samples():
    return [(t,np.array([[x,z],[-.064,.001]])) for t,x,z in [(100,-.177,.004),(110,-.165,.012),(120,-.152,.026)]]

def test_visible_rising_foot_with_stationary_planted_opposite_in_either_direction():
    p=samples();g=np.array([-.155,-.062])
    assert select_guard_owner(p,1,g)==0
    assert select_guard_owner([(t,a[::-1]) for t,a in p],0,g[::-1])==1

def test_ambiguous_latched_or_rising_foot_retains_low_toe_guard():
    g=np.array([-.155,-.062])
    for fn in (lambda a:a.__setitem__((0,1),.003), lambda a:a.__setitem__((1,1),.017),
               lambda a:a.__setitem__((1,0),-.031),lambda a:a.__setitem__((0,0),-.080),
               lambda a:a.__setitem__((0,0),.010),lambda a:a.__setitem__((1,1),np.nan)):
        p=samples();fn(p[-1][1]);assert select_guard_owner(p,1,g) is None
    for candidate in ([.01,-.062],[-.078,-.062],[-.155,.001]):
        assert select_guard_owner(samples(),1,np.array(candidate)) is None
    assert select_guard_owner(samples()[1:],1,g) is None

def test_declines_stale_invalid_or_downhill_without_overriding_v3(monkeypatch):
    cfg=load_config(Path("/workspace/stair-model"))["scene"]["camera"]
    for rise,vision,age,foot_ok in ((-.05,True,0,True),(.05,False,0,True),(.05,True,66,True),(.05,True,0,False)):
        gate=BilateralToeGuard(1,cfg)
        gate.phase[0]="step";gate.swing[0]=1;gate.anchor[0]=[.2,-.8,rise,0.]
        gate.tread[0]=FirstTread(.2,.46,-.8,rise,0.,120-age,0.,120,0.)
        gate.frame_tick=120;gate.valid_frame[0]=vision;gate.edge[0]=object()
        gate.guard_history[0].extend(samples()[:2])
        def base(self,i,tick,requested,gravity,ang,feet):
            self.last[i]={"reason":"low_toe_at_lip"}
            return np.array([0.,.02,-.03])
        monkeypatch.setattr(OrdinalStairEntryReadiness,"_decision",base)
        feet=np.zeros((2,7));feet[:,3]=1.
        if not foot_ok:feet[0,0]=np.nan
        out=gate._decision(0,120,np.array([.35,0.,0.]),np.array([0.,0.,-1.]),np.zeros(3),feet)
        np.testing.assert_array_equal(out,[0.,.02,-.03]);assert not gate.guard_history[0]
        assert gate.last[0]["bilateral_guard_owner"]==-1


def test_one_command_lookahead_rejects_an_advancing_low_toe_that_will_enter_the_lip_band():
    p = samples()
    for (_, frame), x in zip(p, (-.185, -.155, -.125)):
        frame[0, 0] = x
    assert select_guard_owner(p, 1, np.array([-.125, -.062])) is None


def test_preserves_existing_clock_horizon_and_training_registry():
    from simulation.isaaclab.stair_command import FORWARD_INTERVALS, BILATERAL_OWNER_EVAL
    from simulation.isaaclab.stair_course import geometry_batch
    from simulation.isaaclab.stair_random_command import MODES
    assert BILATERAL_OWNER_EVAL not in MODES
    assert FORWARD_INTERVALS == ((500, 2950), (3950, 6150))
    assert all(course.horizon_s == (24. if course.kind == "continuous" else 12.) for course in geometry_batch(75))
    assert BilateralToeGuard.max_target_age_ticks == 65
