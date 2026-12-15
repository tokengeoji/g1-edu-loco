"""Verify realized reset poses. Recompute an affected G1 root from its measured fixed waist geometry."""
import torch

TOLERANCE = 5e-5
WAIST_CHAIN = ("pelvis", "waist_yaw_link", "waist_roll_link", "torso_link")


def reset_error(pose, baseline, deltas):
    w, x, y, z = pose[:, 3:7].unbind(dim=1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    turn = (yaw - baseline[:,2] + torch.pi).remainder(2*torch.pi) - torch.pi
    measured = torch.column_stack((pose[:,:2]-baseline[:,:2], turn))
    return (measured-deltas).abs()


def _spacing(value):
    magnitude = value.abs()
    return (torch.nextafter(magnitude,torch.full_like(magnitude,torch.inf))-magnitude).double()


def _waist_geometry(env, ids, chain, reference, yaw):
    """Compare each translated waist segment to the origin-lane FK rotated in float64."""
    observed = env.robot.data.body_link_pose_w[ids][:,chain,:2]
    ref_edges = reference.double().diff(dim=0)
    expected = yaw.sin()[:,None]*ref_edges[:,0] + yaw.cos()[:,None]*ref_edges[:,1]
    observed_edges = observed[:,:,1].double().diff(dim=1)
    # A revolute PhysX joint composes two attachments (parent to joint, joint to
    # child). Allow one rounding per world translation plus the two rounded
    # published link endpoints. G1 waist attachments and COM frames are within
    # 1 m of the links. Local rotation arithmetic contributes sub-micrometre error.
    mag = observed[:,:,1].abs()
    endpoint = _spacing(mag)
    attachment = _spacing(torch.maximum(mag[:,:-1], mag[:,1:]) + 1.)
    ref_mag = reference.abs().amax() + 1.
    local_error = 8*torch.finfo(observed.dtype).eps + 4*_spacing(ref_mag)
    bound = .5*(endpoint[:,:-1]+endpoint[:,1:]) + attachment + local_error
    delta = (observed_edges-expected).abs()
    return observed, delta, bound


def check_reset(env, root, joints, zeros, baseline, deltas, source):
    pose = env.state["torso_pose"]
    errors = reset_error(pose, baseline, deltas)
    invalid = (~torch.isfinite(errors) | (errors > TOLERANCE)).any(dim=1)
    if not invalid.any():
        return None
    ids = torch.nonzero(invalid,as_tuple=True)[0]
    initial, turned, ref_slot, chain, reference = source
    initial_errors = errors[ids].clone()
    target = baseline[ids,1].double() + deltas[ids,1].double()
    before = pose[ids,1].clone()
    untouched = {k:v[~invalid].clone() for k,v in env.state.items()}
    initial_command = turned["root"][ids,1] + (baseline[ids,1]+deltas[ids,1]-turned["torso_pose"][ids,1])
    yaw = deltas[ids,2].double()

    def reject():
        raise RuntimeError(f"Measured torso pose did not reach the verification reset delta in lanes "
                           f"{ids.tolist()}: absolute x/y/yaw errors {errors[ids].tolist()}")

    def check_articulation(requested):
        state = env.state
        if (not torch.equal(state["root"][ids,1], requested)
                or not torch.allclose(state["root"][ids,3:7],turned["root"][ids,3:7],rtol=0,atol=1e-6)
                or not torch.allclose(state["torso_pose"][ids,3:7],turned["torso_pose"][ids,3:7],rtol=0,atol=1e-6)
                or not torch.equal(state["q"][ids], joints[ids])
                or not torch.equal(state["dq"][ids], zeros[ids])):
            reject()
        links, deviations, bounds = _waist_geometry(env, ids, chain, reference, yaw)
        if (not (deviations <= bounds).all() or not torch.equal(links[:,0,1], requested)
                or not torch.equal(links[:,-1,1],state["torso_pose"][ids,1])):
            reject()
        return deviations, bounds

    # Every affected robot must have the canonical release configuration. Check
    # the old write against its actual float32 expression before replacing it.
    if (not torch.isfinite(initial_errors).all() or (initial_errors[:,[0,2]]>TOLERANCE).any()
            or not torch.equal(initial_command,root[ids,1])
            or not torch.equal(initial["q"][ids],initial["q"][ref_slot].expand_as(joints[ids]))
            or not torch.allclose(initial["root"][ids,3:7],initial["root"][ref_slot,3:7].expand(len(ids),4),
                                  rtol=0,atol=1e-6)):
        reject()
    deviations, bounds = check_articulation(root[ids,1])

    # Compute directly in root-local coordinates at the intended binade, subtracting
    # only float64 values and casting once. The physical link geometry above
    # independently validates this offset at each joint against near-origin FK.
    offset = before.double() - env.state["root"][ids,1].double()
    candidate = (target-offset).to(root.dtype)
    revised = root[ids].clone()
    revised[:,1] = candidate
    env._write_state(revised, joints[ids], zeros[ids], zeros, ids)
    env.state = env._read_state()
    errors = reset_error(env.state["torso_pose"],baseline,deltas)
    check_articulation(candidate)
    if (not torch.isfinite(errors).all() or (errors>TOLERANCE).any()
            or any(not torch.equal(env.state[k][~invalid],previous) for k,previous in untouched.items())):
        reject()
    return dict(slots=ids.tolist(), attempts=1, target_world_y_m=target.tolist(), before_world_y_m=before.tolist(),
                after_world_y_m=env.state["torso_pose"][ids,1].tolist(), before_error_y_m=initial_errors[:,1].tolist(),
                after_error_y_m=errors[ids,1].tolist(), reference_lane=ref_slot, waist_chain=list(WAIST_CHAIN),
                waist_edge_abs_error_m=deviations.tolist(), waist_edge_roundoff_bound_m=bounds.tolist(),
                unaffected_state_rows_bitwise=int((~invalid).sum()), strict_xy_yaw_tolerance=TOLERANCE)
