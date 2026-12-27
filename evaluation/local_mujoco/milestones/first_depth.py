"""Reconstruct the first local depth frame and command from a fixed starting matrix."""
import json
import multiprocessing as mp
import random
import sys

import numpy as np


def onset(ep):
    # The depth means were not recorded in the original MuJoCo physics traces.
    from raw_eval import e, sc, rollout, xml, cfg, mujoco
    seed=ep['seed']
    di=ep['direction']
    random.seed(seed)
    np.random.seed(seed)
    global agent
    if agent is None:
        agent=rollout.StairPolicy(model,config_path=cfg,verify_public_sha256=False)
    agent.prev=np.zeros(29,np.float32)
    agent.depth_history.clear()
    for h in agent.histories.values():
        h.clear()
    agent.delay_ticks=0
    agent.last_actor_input=agent.last_encoder_input=agent.last_frame_times_s=None
    sc.RISER_HEIGHT_M=.18
    sc.GOING_M=.29
    sc.STEP_COUNT=10
    sc.TOTAL_RISE_M=10*.18
    robot,_,_=e._build_robot(xml,di,agent.cfg,terrain_fix='thick_col',mu=1.,
        pelvis_x_m=1.-ep['dist_to_first_step_m'],initial_y_m=ep['initial_y_m'],
        initial_yaw_deg=0.,initial_knee_offset_rad=0.,camera_hz=50,camera_delay_s=.020,
        camera_rng=np.random.default_rng(seed+1000003),landing_hold_s=1.,hw_profile='edu_aligned')
    robot.model.opt.timestep=.005
    mujoco.mj_forward(robot.model,robot.data)
    assert sc.check_t0_containment_and_noncontact(robot.model,robot.data,robot.truth,robot.feet)['passed']
    target,depth,fid,t,_,_,_,_=e._observe_robot(robot,agent,np.zeros(3,dtype=np.float32))
    assert t==0 and int(fid)==0 and np.isfinite(depth).all()
    # With zero command the cap10 control law uses the unmodified mean action.
    return dict(di=di,seed=seed,index=ep['index'],distance=ep['dist_to_first_step_m'],
                depth=float(depth.mean()),action=agent.prev.tolist(),target=target.tolist())


if __name__=='__main__':
    sys.path.insert(0,'source')
    import raw_eval
    model=sys.argv[1]
    agent=None
    episodes=json.load(sys.stdin)
    # The fixed panel reuses seeds. Independently drawn panels reject duplicate seeds.
    keys={(r['direction'],r['index'],r['seed']) for r in episodes}
    assert episodes and len(keys)==len(episodes)
    if len(episodes)==1200:
        assert len({r['seed'] for r in episodes})==1200
    with mp.get_context('fork').Pool(int(sys.argv[2])) as pool:
        for r in pool.imap(onset,episodes):
            print(json.dumps(r,allow_nan=False),flush=True)
