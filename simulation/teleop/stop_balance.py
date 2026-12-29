# Author: Codex (IIC)
"""Local MuJoCo only. Keep both feet planted through the operator's mode change."""
import math

import numpy as np


# Paired indices in simulation.policy.rollout.JOINTS order.
HIP, ROLL, YAW, KNEE, PITCH, ANKLE_ROLL = 11, 15, 19, 23, 25, 27
WAIST_PITCH = 2
APPROACH = .10
STOP_AT = .62
READY_TICKS = 180  # 0.90 s at 200 Hz, consecutive, evaluated on physics samples.
MIN_DISTANCE, MAX_DISTANCE = .45, .55


# The separate damping term can only remove energy. Never change the joint
# angles, velocity limits, desired positions, or the motor torque limits.
HORIZON = .035
EXTRA_KD = 6.
MAX_BRAKE = 15.
RESERVE = np.array([.002, .002, .014, .014])
LEAD_GAIN = 1.25
MAX_LEAD_RAD = .30


def ankle_torque(q, dq, lower, upper):
    """Brake motion that would reach the end of available ankle travel soon."""
    remaining = np.where(dq > 0., upper-q, q-lower)
    safe_speed = np.maximum(remaining-RESERVE, 0.)/HORIZON
    excess = np.maximum(np.abs(dq)-safe_speed, 0.)
    return -np.sign(dq)*np.minimum(EXTRA_KD*excess, MAX_BRAKE)


def received_target(target, previous, age, lower, upper):
    """Optional transport experiment. Age is known only at packet delivery."""
    if not 0. <= age <= .020:
        raise ValueError('unverified command age')
    if previous is None or age == 0.:
        return target
    lead = LEAD_GAIN * (age/.020) * (target-previous)
    return np.clip(target+np.clip(lead,-MAX_LEAD_RAD,MAX_LEAD_RAD), lower, upper)


def verify_effort(z, row, entry):
    """Replay all 29 applied motor torques using the preceding physics sample."""
    start = entry.switch * 4
    r = entry.r
    state = z['state']
    q, dq = state[start-1:-1,:29], state[start-1:-1,29:58]
    lo, hi = z['bounds'][2:4]
    ticks = np.arange(start, len(state))
    cycle, sub = ticks//4, ticks%4
    issued = z['control'][:,7:36].copy()
    if 'control_delay_ticks' in row:
        delay = np.asarray(row['control_delay_ticks'])
        if entry.stamped:
            first = entry.switch + 1
            slope = np.diff(issued[entry.switch:],axis=0)
            correction = slope * (delay[first:,None] * LEAD_GAIN/4.)
            issued[first:] = np.clip(issued[first:]+np.clip(correction,-MAX_LEAD_RAD,MAX_LEAD_RAD),lo,hi)
        cycle = cycle - (sub < delay[cycle])
    old = cycle < entry.switch
    target = issued[cycle]
    kp = np.broadcast_to(r.kp, q.shape).copy()
    kd = np.broadcast_to(r.kd, q.shape).copy()
    if old.any():
        kp[old], kd[old] = entry.hold.kp, entry.hold.kd
        target[old] = entry.applied
    minimum = np.minimum(0., (lo[25:]+RESERVE-q[:,25:])/HORIZON)
    maximum = np.maximum(0., (hi[25:]-RESERVE-q[:,25:])/HORIZON)
    brake = np.zeros_like(q)
    if entry.variant in ('settled','ankle_only'):
        change = np.clip(dq[:,25:],minimum,maximum)-dq[:,25:]
        brake[:,25:] = np.clip(EXTRA_KD*change, -MAX_BRAKE, MAX_BRAKE)
    effort = kp*(target-q)-kd*dq
    expected = np.clip(effort+brake, r.ctrl_lower, r.ctrl_upper)
    actual = state[start:,58:87]
    delta = actual - np.clip(effort, r.ctrl_lower, r.ctrl_upper)
    error = float(abs(actual-expected).max())
    if not np.isfinite(error) or error > 1.e-8 or np.any(delta*dq > 1.e-8):
        raise ValueError('motor torque or braking direction')
    return dict(brake_ticks=int(np.any(abs(delta)>1.e-8,axis=1).sum()),
                brake_max_nm=float(abs(delta).max()), torque_error_nm=error)


def stopped(linear, angular, joints, support_fraction):
    """Each argument is either one sample or a matrix with one row per physics tick."""
    return ((np.linalg.norm(linear, axis=-1) <= .03)
            & (np.linalg.norm(angular, axis=-1) <= .08)
            & (np.max(np.abs(joints), axis=-1) <= .30)
            & (np.min(support_fraction, axis=-1) >= .35))


def damp_retraction(target, q, dq):
    """Use encoder signals only. Never branch on direction, step number or world pose."""
    out = target.copy()
    for j in (0, 1):
        # The extended swing leg is moving back rapidly while the other ankle flexes.
        h, k, p = HIP+j, KNEE+j, PITCH+j
        if q[k] > .56 or q[p] < -.05:
            continue
        gain = min(1., (.56-q[k])/.19) * min(1., (q[p]+.05)/.18)
        gain *= min(1., max(0., (-q[PITCH+1-j]-.38)/.25))
        gain *= min(1., max(0., (dq[h]-1.+min(q[h], 0.)*6.)/2.))
        # With similar thigh and shank lengths, hip + half knee angle
        # approximates the leg's sagittal angle. Taper as the legs separate.
        spread = (q[HIP+1-j]-q[h]) + .5*(q[KNEE+1-j]-q[k])
        gain *= min(1., max(0., (.59-spread)/.14+.5))
        out[h] -= .085*gain
    return out


def pace_target(target, speed, initial_depth, lower, upper):
    """Small symmetric leg offsets for deviations from the nominal speed."""
    if not np.isfinite(initial_depth) or not .45 <= speed <= .55:
        raise ValueError('invalid stair command or depth')
    # Reuse the continuous open-view factor from F200. No terrain identifiers.
    view = min(1.,max(0.,(initial_depth-.57)/.13))
    gain = view * (speed-.50)/.05
    out = target.copy()
    out[HIP:HIP+2] += .012*gain
    out[KNEE:KNEE+2] += .009*gain
    return np.clip(out, lower, upper)


def can_balance(r, loads, weight, distance):
    """Double support, feet nearly side by side and centre of mass within reach."""
    import mujoco

    d = r.data
    if min(loads) <= .10*weight or abs(d.xpos[r.feet[0], 0]-d.xpos[r.feet[1], 0]) >= .045:
        return False
    mujoco.mj_subtreeVel(r.model, d)
    offset = d.subtree_com[r.pelvis, 0]-d.xpos[r.feet, 0].mean()
    velocity = d.subtree_linvel[r.pelvis, 0]
    # Approximate capture point from a linear inverted pendulum, sqrt(h / g) ~ .28 s.
    return (-.04 < offset+.28*velocity < .12 and abs(velocity) < .25
            and distance+offset-.03 < .525)


def _support_torque(r, d, weight):
    """Quasistatic gravity compensation using the two foot Jacobians."""
    import mujoco

    jac = np.empty((3, r.model.nv))
    midpoint = d.xpos[r.feet].mean(axis=0)
    tau = d.qfrc_bias[r.vidx].copy()
    for foot in r.feet:
        point = d.xpos[foot].copy()
        point[:2] += d.subtree_com[r.pelvis, :2]-midpoint[:2]
        point[2] = midpoint[2]-.035
        mujoco.mj_jac(r.model, d, jac, None, point, foot)
        tau -= jac[2, r.vidx]*(weight/2)
    return tau


def rest_gains():
    """Gains of our stationary reference, independent of the built-in walker."""
    kp, kd = np.full(29, 30.), np.full(29, 1.8)
    kp[[2,5,8]], kd[[2,5,8]] = 200., 5.
    for pair in (HIP, ROLL, YAW, KNEE):
        kp[pair:pair+2], kd[pair:pair+2] = 260., 6.
    kp[PITCH:], kd[PITCH:] = 145., 2.7
    return kp, kd


def equivalent_rest_target(q, dq, tau):
    """Encode the measured load as the target of our virtual stationary PD loop.

    This is a history input only. It does not recover the vendor controller's gains or goals.
    """
    kp, kd = rest_gains()
    return q + (tau + kd*dq)/kp


class Balance:
    """Generate bounded PD targets, with no forces on the base or pose resets."""

    def __init__(self, r, tick, neutral, weight):
        import mujoco

        self.tick = tick
        m, d = r.model, r.data
        self.kp, self.kd = rest_gains()
        kp = self.kp
        self.first = d.qpos[r.qidx] + _support_torque(r, d, weight)/kp

        # This separate kinematic reference is never installed in the simulation.
        ref = mujoco.MjData(m)
        ref.qpos[:3] = d.qpos[:3]
        ref.qpos[3:7] = [1., 0., 0., 0.]
        ref.qpos[r.qidx] = neutral
        ref.qpos[r.qidx[WAIST_PITCH]] = .025
        mujoco.mj_forward(m, ref)
        feet = d.xpos[r.feet] - d.xpos[r.feet].mean(axis=0)
        nominal = ref.xpos[r.feet] - ref.xpos[r.feet].mean(axis=0)
        for j, foot in enumerate(r.feet):
            # First-order angle offsets for the ~0.57 m bent leg in the B0 stance.
            dx, dy = (feet[j]-nominal[j])[:2]/.57
            ref.qpos[r.qidx[HIP+j]] -= dx
            ref.qpos[r.qidx[PITCH+j]] += dx-.006
            ref.qpos[r.qidx[ROLL+j]] += dy
            ref.qpos[r.qidx[ANKLE_ROLL+j]] -= dy
            ref.qpos[r.qidx[YAW+j]] = math.atan2(d.xmat[foot, 3], d.xmat[foot, 0])
        mujoco.mj_forward(m, ref)
        self.last = ref.qpos[r.qidx] + _support_torque(r, ref, weight)/kp
        self.offset = ref.subtree_com[r.pelvis, :2] - ref.xpos[r.feet, :2].mean(axis=0)

    def target(self, r, tick):
        import mujoco

        d = r.data
        mujoco.mj_subtreeVel(r.model, d)
        u = min(1., (tick+1-self.tick)/35.)
        target = self.first + (u*u*(3.-2.*u))*(self.last-self.first)
        offset = d.subtree_com[r.pelvis, :2] - d.xpos[r.feet, :2].mean(axis=0)
        feedback = 145.*(offset-self.offset) + 48.*d.subtree_linvel[r.pelvis, :2]
        target[PITCH:PITCH+2] += np.clip(feedback[0], -15., 15.)/self.kp[PITCH]
        target[ANKLE_ROLL:] -= np.clip(feedback[1], -7., 7.)/self.kp[ANKLE_ROLL]
        return target, self.kp, self.kd


def verify_rest(z, switch, stop, dwell, row):
    """Independently reconstruct support on the start flat from vertical contact loads."""
    hz = row['hz']
    end = switch*(hz//50)
    start = end-dwell
    if hz != 200 or dwell < READY_TICKS or start < stop*4 or not end <= row['steps']:
        raise ValueError('invalid rest interval')
    if 'control_delay_ticks' in row:
        delays = row['control_delay_ticks']
        rng = np.random.default_rng(row['seed']+4309)
        expected = [0]*switch + rng.integers(5, size=len(z['control'])-switch).tolist()
        if delays != expected:
            raise ValueError('invalid delayed command sequence')
    root = z['root'][start:end]
    joint_vel = z['state'][start:end,29:58]
    distance = 1.-root[-1,0]
    if not MIN_DISTANCE <= distance <= MAX_DISTANCE:
        raise ValueError('switch outside the half-metre band')
    geoms = z['geom_names'].tolist()
    ground = geoms.index('iic_start_flat' if row['di']=='UP' else 'iic_upper_approach')
    bodies = z['body_names'].tolist()
    contacts = z['contact_extra']
    use = ((contacts[:,0] > start) & (contacts[:,0] <= end) & (contacts[:,3] > 0.)
           & (contacts[:,2] == ground) & (contacts[:,4] >= .95))
    load = np.zeros((dwell,2))
    for j, side in enumerate(('left','right')):
        rows = contacts[use & (contacts[:,1]==bodies.index(side+'_ankle_roll_link'))]
        np.add.at(load[:,j], rows[:,0].astype(int)-start-1, rows[:,10])
    load /= row['weight_n']
    speed = np.linalg.norm(root[:,7:10], axis=1)
    omega = np.linalg.norm(root[:,10:13], axis=1)
    if (not np.all(speed <= .03) or not np.all(omega <= .08)
            or not np.all(abs(joint_vel) <= .30) or not np.all(load >= .35)
            or not np.all(z['control'][stop:switch,1] == 0.)):
        raise ValueError('rest or double support not confirmed')
    return dict(verified_rest_ticks=dwell, rest_speed_max=speed.max(), rest_spin_max=omega.max(),
                rest_joint_speed_max=abs(joint_vel).max(), rest_load_min=load.min(),
                rest_motion_m=np.linalg.norm(root[:,:3]-root[-1,:3],axis=1).max())
