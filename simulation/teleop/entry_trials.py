# Author: Codex (IIC)
"""Headless test of a manual switch event at the first 50 Hz sample within 0.5 m."""
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
from b0_stairs import MODEL, check_assets

check_assets(Path.cwd())
import raw_eval as ev
from entry_alignment import UnitreeFlat
from verify_ticks import check_episode
from strict import episode
from support_geometry import validate

ev.mode = MODEL
OUT = Path("output") / MODEL


class Blocked(RuntimeError):
    pass


class Trial:
    @property
    def entry(self):
        return self

    def __init__(self, variant):
        if variant not in ('moving','stop','pause','standing','slew'):
            raise ValueError(variant)
        self.variant = variant
        self.flat = variant != 'standing'
        self.stop = self.switch = self.start = None
        self.stable = self.level = 0
        self.log = {}

    def start_distance(self, ep):
        # Keep the paired lateral offsets and vary gait phase on the one-metre flat.
        dist = .72 + (ep['dist_to_first_step_m']-.40)*.14/.30 if self.flat else .5
        self.log['initial_m'] = dist
        return dist

    def setup(self, r, scene):
        self.r = r
        if not self.flat:
            self.start = 50
            return
        self.walk = UnitreeFlat(r, Path('/opt/unitree_rl_lab'))
        self.ground = r.model.geom(r.truth['start_flat_name']).id
        d = r.data
        d.qpos[r.qidx] = self.walk.default
        ev.mujoco.mj_forward(r.model, d)
        soles = scene.foot_sphere_bounds(r.model, d, r.feet)['combined']
        d.qpos[2] += r.truth['start_flat_z_m']+.001-soles['z_min_m']
        self.applied = d.qpos[r.qidx].copy()

    def wait(self, tick, level):
        self.level = level

    def age(self, tick):
        return 0. if self.start is None else max(0., self.r.data.time-self.start*.02)

    def flat_target(self, r, cmd):
        raw = self.walk.target(r, np.array([cmd,0.,0.],np.float32))
        return np.clip(raw,r.limits.lower,r.limits.upper), self.walk.kp, self.walk.kd

    def limit(self, r, goal):
        self.applied = r.limits.limit_position_commands(goal,self.applied,r.model.opt.timestep)
        return self.applied

    def support(self, r, contacts, step, feet, weight):
        loads = [0.,0.]
        for row in reversed(contacts):
            if row[0] != step:
                break
            _,body,geom,force,nz = row[:5]
            if geom != self.ground:
                raise Blocked('flat_contact_outside_start')
            if nz >= .95:
                loads[feet[body]] += force
        self.supported = min(loads) >= .10*weight
        slow = np.linalg.norm(r.data.qvel[:2]) <= .08 and np.linalg.norm(r.data.qvel[3:6]) <= .15
        self.stable = self.stable+1 if self.stop is not None and self.supported and slow else 0

    def command(self, t, r):
        d = r.data
        if self.flat:
            distance = 1.-d.qpos[0]
            if t < 50:
                return 0.
            if self.stop is None:
                if t >= 350:
                    raise Blocked('approach_timeout')
                if distance > .5:
                    return .30
                self.stop = t
                self.log.update(event_m=distance, event_vx=d.qvel[0], double_support=self.supported)
            if self.variant == 'stop':
                if distance < .40 or distance > .7:
                    raise Blocked('stop_outside_band')
                if t-self.stop >= 150:
                    raise Blocked('not_settled')
                if self.stable < 20:
                    return 0.
            self.flat = False
            self.switch = t
            self.start = t+(0 if self.variant in ('moving','slew') else 50)
            self.log.update(switch_m=distance, switch_vx=d.qvel[0], switch_tick=t)
            self.before = d.qpos.copy(), d.qvel.copy(), d.time
        if t == self.start:
            self.log.update(go_m=1.-d.qpos[0], go_vx=d.qvel[0])
        return .50 if t >= self.start else 0.

    def stair_target(self, tick, r, target, previous):
        if self.variant == 'slew' and tick < self.switch+5:
            if tick==self.switch:
                self.log['original_jump_rad'] = float(np.max(abs(target-previous)))
            target = r.limits.limit_position_commands(target,previous,.02)
            assert np.all(abs(target-previous) <= r.limits.velocity*.02+1e-9)
        if tick != self.switch:
            return target
        d = r.data
        q, v, ts = self.before
        assert np.array_equal(q, d.qpos) and np.array_equal(v, d.qvel) and ts == d.time
        delta = abs(target-previous)
        self.log.update(continuous=True, jump_rad=delta.max(), jump_joint=ev.rollout.JOINTS[delta.argmax()],
                        jump_ratio=float((delta/(r.limits.velocity*.02)).max()))
        return target


def run(case):
    variant, di, index = case
    trial = Trial(variant)
    log = trial.log
    log.update(variant=variant, direction=di, index=index, ordinary=False, safe=False)
    try:
        row = ev.trial((MODEL,di,index,.50,.18,.29,10,1),variant=variant+'_',operator=trial)
    except RuntimeError as exc:
        msg = str(exc)
        if isinstance(exc,Blocked):
            reason = msg
        elif '한계 또는 비정상 값' in msg or '발 이외의 접촉' in msg:
            reason = msg.split(' · ',1)[1]
        elif msg == '잘못된 관절 목표':
            reason = msg
        else:
            raise
        log.update(reason=reason, level=trial.level, end_m=1.-trial.r.data.qpos[0],
                   phase='flat' if trial.flat else 'stairs',time_s=trial.r.data.time)
        return log
    path = OUT / (row['id']+'.npz')
    assert row.pop('sha256') == hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path,allow_pickle=False) as z:
        prefix = None if variant=='standing' else (trial.stop,trial.switch,trial.start)
        check_episode(dict(z),row,Counter(),approach=prefix)
        audit = episode(z,row)
        geo = validate(z) if audit['safe'] else {}
        safe = bool(geo and geo['geometry'] and geo['landing'] and not geo['contact'])
        reason = 'safe' if safe else row['outcome'] if row['outcome']!='complete' else 'strict_support_or_landing'
        log.update(ordinary=row['outcome']=='complete',safe=safe,level=row['level'],reason=reason,
                   end_m=1.-trial.r.data.qpos[0],phase='stairs',time_s=trial.r.data.time)
    path.unlink()
    return log


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    count = int(sys.argv[1])
    if not 1 <= count <= 100 or len(sys.argv)<3:
        raise ValueError('entry_test.sh 100 moving stop pause standing slew')
    cases = [(v,d,i) for i in range(1,count+1) for v in sys.argv[2:] for d in ('UP','DOWN')]
    with mp.Pool(min(8,len(cases)),maxtasksperchild=20) as pool:
        for result in pool.imap(run,cases):
            print(json.dumps(result,ensure_ascii=False,default=lambda x:x.item()),flush=True)
