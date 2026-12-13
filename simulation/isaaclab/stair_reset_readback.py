"""Validate the realized pose and correct a one-ULP lateral placement miss in a distant lane."""
import torch

TOLERANCE = 5e-5


def reset_error(pose, baseline, deltas):
    w, x, y, z = pose[:, 3:7].unbind(dim=1)
    yaw = torch.atan2(2 * (w*z+x*y), 1-2*(y*y+z*z))
    turn = (yaw - baseline[:, 2] + torch.pi).remainder(2*torch.pi) - torch.pi
    measured = torch.column_stack((pose[:, :2] - baseline[:, :2], turn))
    return (measured - deltas).abs()


def check_reset(env, root, joints, zeros, baseline, deltas):
    pose = env.state["torso_pose"]
    error = reset_error(pose, baseline, deltas)
    failed = (~torch.isfinite(error) | (error > TOLERANCE)).any(dim=1)
    if not failed.any():
        return None

    ids = torch.nonzero(failed, as_tuple=True)[0]
    actual = pose[ids, 1]
    target = baseline[ids, 1].double() + deltas[ids, 1].double()
    nearest = target.to(actual.dtype)
    # The ordinary float32 readback may sit one world-coordinate ULP from the
    # best representable torso pose. Do not repair a larger error or any other axis.
    recoverable = (torch.isfinite(error[ids]).all(dim=1)
        & (error[ids, 0] <= TOLERANCE) & (error[ids, 2] <= TOLERANCE)
        & (error[ids, 1] > TOLERANCE) & (actual != nearest)
        & (torch.nextafter(nearest, actual) == actual))
    if recoverable.all():
        revised = root[ids].clone()
        revised[:, 1] = (root[ids, 1].double() + (target-actual.double())).to(root.dtype)
        env._write_state(revised, joints[ids], zeros[ids], zeros, ids)
        env.state = env._read_state()
        final = env.state["torso_pose"]
        final_error = reset_error(final, baseline, deltas)
        failed = (~torch.isfinite(final_error) | (final_error > TOLERANCE)).any(dim=1)
        if not failed.any():
            return dict(slots=ids.tolist(), target_world_y_m=target.tolist(), before_world_y_m=actual.tolist(),
                        after_world_y_m=final[ids,1].tolist(), before_error_y_m=error[ids,1].tolist(),
                        after_error_y_m=final_error[ids,1].tolist(), strict_xy_yaw_tolerance=TOLERANCE)
        ids = torch.nonzero(failed, as_tuple=True)[0]
        error = final_error
    raise RuntimeError(f"Measured torso pose did not reach the verification reset delta in lanes "
                       f"{ids.tolist()}: absolute x/y/yaw errors {error[ids].tolist()}")
