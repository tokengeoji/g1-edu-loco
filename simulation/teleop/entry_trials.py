# Author: Codex (IIC)
"""Headless MuJoCo tests of moving and fully stopped operator handoffs."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from b0_stairs import MODEL, check_assets

check_assets(Path.cwd())
import raw_eval as ev
from entry_alignment import UnitreeFlat
from verify_ticks import check_episode
from strict import episode
from support_geometry import validate
import stop_balance as balance

ev.mode = MODEL
OUT = Path("output") / MODEL


@lru_cache(maxsize=1)
def evaluation_digest():
    """Tie the headless results to the same staged runtime, assets and judges."""
    from b0_stairs import HASHES

    h = hashlib.sha256(json.dumps(HASHES,sort_keys=True).encode())
    for path in (Path(__file__),Path(ev.rollout.__file__),Path('entry_alignment.py'),
                 Path('raw_eval.py'),Path('stop_balance.py'),Path('b0_stairs.py'),Path('residual.py'),
                 Path('strict.py'),Path('verify_ticks.py'),Path('support_geometry.py')):
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


REFERENCES = ('public','u346','public_limit','u346_limit')
STOPPED = ('balanced','settled','hip_only','ankle_only')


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

    def episode(self, ep):
        return dict(ep, dist_to_first_step_m=self.start_distance(ep))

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

    def stair_target(self, tick, r, target, previous, initial_depth=None):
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


class Settled(Trial):
    """Brake on the flat, then accept the manual stair start from measured rest."""

    # Allow for a later first verified support on the landing than the
    # provisional online contact. The independent 1 m audit is unchanged.
    landing_distance = 1.30

    def __init__(self, variant='settled', *, panel=0, speed=.50, jitter=False, delay=False,
                 stamped=False, probe='none', keys=None, prior='target'):
        super().__init__('stop')
        self.variant = variant
        self.panel, self.speed = panel, speed
        self.jitter, self.delay_test = jitter, delay
        self.stamped = stamped
        self.last_request = None
        self.probe = probe
        if prior != 'target':
            self.log['prior_goal'] = prior
            self.history_input = self.measure_history
        self.friction, self.pitch = 1., 0.
        self.keys = keys
        self.mark, self.dwell = balance.STOP_AT, balance.READY_TICKS
        self.hold = None
        self.ready = False
        self.corrections = 0
        self.trip_log = self.log
        if variant in ('public_limit','u346_limit'):
            self.log.update(limited_cycles=0, max_projection_rad=0.)
        self.brake_ankles = balance.ankle_torque if variant in ('settled','ankle_only') else None

    def measure_history(self, q, dq, tau):
        if self.log['prior_goal'] == 'pose':
            return q
        return balance.equivalent_rest_target(q, dq, tau*self.log.get('load_scale', 1.))

    def episode(self, ep):
        # The same generated start is used for both directions of a new pair.
        i = ep['index']
        if self.panel:
            rng = np.random.default_rng([20261229, self.panel, i])
            ep = dict(ep, dist_to_first_step_m=float(rng.uniform(.40,.70)),
                      initial_y_m=float(rng.uniform(-.10,.10)), seed=int(rng.integers(1,2**30)))
        if self.jitter:
            rng = np.random.default_rng([7919, self.panel, i])
            self.mark = float(rng.uniform(.58,.64))
            self.dwell += int(rng.integers(0,301))
        # Diagnostic perturbations, never selected through the live keyboard.
        sign = 1 if i%2 else -1
        if self.log.get('prior_goal') == 'load10':
            # Sensitivity test only. These are not measured G1 torque errors.
            self.log['load_scale'] = 1. + sign*.10
        if self.probe == 'mount':
            self.pitch = sign*.5
        elif self.probe == 'traction':
            self.friction = 1.+sign*.1
        if self.probe != 'none':
            self.log.update(probe=self.probe, friction=self.friction, pitch_deg=self.pitch)
        self.log.update(panel=self.panel, speed=self.speed, y=ep['initial_y_m'], seed=ep['seed'],
                        mark=self.mark, dwell=self.dwell, jitter=self.jitter, delay=self.delay_test,
                        stamped=self.stamped)
        return super().episode(ep)

    def setup(self, r, scene):
        self.neutral = r.data.qpos[r.qidx].copy()
        super().setup(r, scene)
        r.pelvis = self.walk.pelvis
        self.weight = r.model.body_mass.sum()*9.81
        self.loads = np.zeros(2)
        if self.pitch:
            theta = np.deg2rad(self.pitch)
            c, s = np.cos(theta), np.sin(theta)
            r.camera.rotation = np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]]) @ r.camera.rotation
        if self.friction != 1.:
            geoms = [self.ground] + [r.model.geom('iic_tread_'+str(i)).id for i in range(1,11)]
            if not np.allclose(r.model.geom_friction[geoms,0], self.friction):
                raise ValueError('terrain friction mismatch')

    def support(self, r, contacts, step, feet, weight):
        self.loads.fill(0.)
        for row in reversed(contacts):
            if row[0] != step:
                break
            _, body, geom, force, nz = row[:5]
            if geom != self.ground:
                raise Blocked('flat_contact_outside_start')
            if nz >= .95:
                self.loads[feet[body]] += force
        d = r.data
        ok = self.hold is not None and balance.stopped(
            d.qvel[:3], d.qvel[3:6], d.qvel[r.vidx], self.loads/weight)
        self.stable = self.stable+1 if ok else 0

    def flat_target(self, r, cmd):
        if self.stop is not None and self.hold is None:
            if balance.can_balance(r, self.loads, self.weight, 1.-r.data.qpos[0]):
                self.hold = balance.Balance(r, self.tick, self.neutral, self.weight)
                self.log['hold_tick'] = self.tick
        if self.hold is None:
            return super().flat_target(r, cmd)
        target, kp, kd = self.hold.target(r, self.tick)
        if not np.isfinite(target).all() or np.any(target<r.limits.lower) or np.any(target>r.limits.upper):
            raise Blocked('balance_target_range')
        return target, kp, kd

    def command(self, t, r):
        self.tick = t
        if not self.flat:
            return self.speed
        d = r.data
        distance = 1.-d.qpos[0]
        if t < 50:
            return 0.
        if self.stop is None:
            if t >= 350 or distance < .40:
                raise Blocked('approach_timeout')
            brake = self.keys.brake if self.keys is not None else distance <= self.mark
            if not brake:
                return balance.APPROACH
            self.stop = t
            self.log.update(event_m=distance, event_vx=d.qvel[0], event_tick=t)
        if not .40 <= distance <= .70:
            raise Blocked('stop_outside_band')
        if t-self.stop >= 450:
            raise Blocked('not_settled_or_no_confirmation')
        self.ready = (self.stable >= self.dwell and balance.MIN_DISTANCE <= distance <= balance.MAX_DISTANCE)
        if self.keys is not None and self.keys.go and not self.ready:
            raise Blocked('lost_stability')
        if not self.ready or (self.keys is not None and not self.keys.go):
            return 0.
        self.flat = False
        self.switch = self.start = t
        self.log.update(switch_m=distance, switch_vx=d.qvel[0], switch_tick=t, stable_ticks=self.stable,
                        foot_gap_m=abs(d.xpos[r.feet[0],0]-d.xpos[r.feet[1],0]),
                        speed_norm=np.linalg.norm(d.qvel[:3]), omega_norm=np.linalg.norm(d.qvel[3:6]),
                        min_load=float(self.loads.min()/self.weight))
        self.before = d.qpos.copy(), d.qvel.copy(), d.time
        return self.speed

    def on_delivery(self, r, target, age):
        corrected = balance.received_target(target, self.last_request, age, r.limits.lower, r.limits.upper)
        self.last_request = target
        return corrected

    def stair_target(self, tick, r, target, previous, initial_depth=None):
        if self.variant in ('settled','hip_only'):
            adjusted = balance.damp_retraction(target, r.data.qpos[r.qidx], r.data.qvel[r.vidx])
            if self.speed != .50:
                adjusted = balance.pace_target(adjusted,self.speed,initial_depth,r.limits.lower,r.limits.upper)
            self.corrections += int(not np.array_equal(target, adjusted))
            self.log['correction_cycles'] = self.corrections
            target = adjusted
        return super().stair_target(tick, r, target, previous)


def run(case):
    variant, di, index, options = case
    reference = variant in REFERENCES
    model = 'gpu1_'+variant.split('_')[0] if reference else MODEL
    controlled = reference or variant in STOPPED
    trial = Settled(variant, **options) if controlled else Trial(variant)
    log = trial.log
    log.update(variant=variant, direction=di, index=index, ordinary=False, safe=False)
    if controlled:
        log['evaluation_sha256'] = evaluation_digest()
    try:
        row = ev.trial((model,di,index,options['speed'],.18,.29,10,1),
                       variant=variant+'_',operator=trial,command_delay=options['delay'])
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
    digest = row.pop('sha256')
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    if controlled and trial.switch is None:
        log.update(reason=row['outcome'], level=row['level'], end_m=1.-trial.r.data.qpos[0],
                   phase='flat', time_s=trial.r.data.time)
        path.unlink()
        return log
    with np.load(path,allow_pickle=False) as z:
        prefix = None if variant=='standing' else (trial.stop,trial.switch,trial.start)
        check_episode(dict(z),row,Counter(),approach=prefix,
                      landing_distance=trial.landing_distance if controlled else 1.,
                      approach_speed=balance.APPROACH if controlled else .30,
                      depth60=controlled and trial.probe=='depth60')
        if controlled:
            log.update(balance.verify_rest(z, trial.switch, trial.stop, trial.dwell, row))
            log.update(balance.verify_effort(z, row, trial))
        audit = episode(z,row)
        geo = validate(z) if audit['safe'] else {}
        safe = bool(geo and geo['geometry'] and geo['landing'] and not geo['contact'])
        reason = 'safe' if safe else row['outcome'] if row['outcome']!='complete' else 'strict_support_or_landing'
        log.update(ordinary=row['outcome']=='complete',safe=safe,level=row['level'],reason=reason,
                   end_m=1.-trial.r.data.qpos[0],phase='stairs',time_s=trial.r.data.time)
        if controlled:
            log.update(strict_level=geo.get('level',audit['level']), sequence=geo.get('foot'),
                       flat_ok=geo.get('landing'), advance=geo.get('distance'), raw_sha256=digest)
    path.unlink()
    return log


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('count', type=int)
    parser.add_argument('variants', nargs='+', choices=('moving','stop','pause','standing','slew',*STOPPED,*REFERENCES))
    parser.add_argument('--panel', type=int, default=0)
    parser.add_argument('--speed', type=float, choices=(.45,.50,.55), default=.50)
    parser.add_argument('--jitter', action='store_true')
    parser.add_argument('--prior', choices=('target','pose','load','load10'), default='target',
                        help='previous target, pose, load-equivalent history or 10 percent load stress')
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument('--delay', action='store_true')
    timing.add_argument('--stamped-delay', action='store_true')
    parser.add_argument('--probe', choices=('none','mount','traction','depth60'), default='none')
    args = parser.parse_args()
    if not 1 <= args.count <= 100 or not 0 <= args.panel < 1000000 or len(set(args.variants))!=len(args.variants):
        parser.error('invalid count, panel or duplicate variant')
    references = set(args.variants).intersection(REFERENCES)
    if references:
        from entry_delta import check_references
        check_references()
    delayed = args.delay or args.stamped_delay
    opts = dict(panel=args.panel, speed=args.speed, jitter=args.jitter, delay=delayed,
                stamped=args.stamped_delay, probe=args.probe)
    if (args.panel or args.jitter or delayed or args.probe!='none' or args.speed!=.50) and set(args.variants)-set(STOPPED):
        parser.error('extra options require a stopped controller')
    if args.speed!=.50 and set(args.variants).intersection(('hip_only','ankle_only')):
        parser.error('isolate feedback at 0.50 m/s only')
    if args.prior != 'target':
        if args.variants != ['settled'] or args.probe != 'depth60' or args.speed != .5:
            parser.error('use settled --probe depth60 at 0.50 m/s for the measured-prior diagnostic')
        opts['prior'] = args.prior
    cases = [(v,d,i,opts) for i in range(1,args.count+1) for v in args.variants for d in ('UP','DOWN')]
    workers = 2 if references else 8
    with mp.Pool(min(workers,len(cases)),maxtasksperchild=20) as pool:
        for result in pool.imap(run,cases):
            print(json.dumps(result,ensure_ascii=False,default=lambda x:x.item()),flush=True)
