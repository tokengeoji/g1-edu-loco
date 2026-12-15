# Author: Codex (IIC)
"""Check the PhysX readback guard for a rejected transition in a distant lane."""
from importlib.util import find_spec
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


def check_readback():
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    import torch
    from isaaclab.utils.math import convert_quat
    from simulation.isaaclab.stair_vector_env import StairVectorEnv

    expected = {key: torch.zeros((2, width)) for key, width in
                [('root', 13), ('q', 29), ('dq', 29), ('torque', 29)]}
    expected['root'][:, 1] = 192.
    expected['root'][:, 3] = 1.
    ids = torch.arange(2)

    def restore(field, index, value, *, lane_z=None):
        values = {name: tensor.clone() for name, tensor in expected.items()}
        values[field][0, index] = value
        root = values['root']
        transforms = torch.cat([root[:, :3], convert_quat(root[:, 3:7], to='xyzw')], dim=1)
        if lane_z is not None:
            transforms[:, 2] += lane_z
        view = SimpleNamespace(get_root_transforms=lambda: transforms,
                               get_root_velocities=lambda: root[:, 7:],
                               get_dof_positions=lambda: values['q'],
                               get_dof_velocities=lambda: values['dq'],
                               get_dof_actuation_forces=lambda: values['torque'])
        env = SimpleNamespace(view=view, _write_state=Mock())
        if lane_z is not None:
            env.elevated, env.lane_z_t = True, lane_z
        return StairVectorEnv._reject_restore(env, expected, ids)

    assertion = unittest.TestCase()
    world_y = expected['root'][0, 1]
    infinity = torch.tensor(float('inf'))
    one_step = torch.nextafter(world_y, infinity)
    two_steps = torch.nextafter(one_step, infinity)
    assertion.assertEqual(restore('root', 2, 0., lane_z=torch.tensor([-16., 16.]))[0]['root'], 0.)
    error = restore('root', 1, one_step)
    assertion.assertGreater(float(one_step-world_y), 1e-5)
    assertion.assertEqual(error[0]['root'], float(one_step-world_y))
    assertion.assertEqual(error[1]['root'], 0.)
    for field, index, value in [('root', 1, two_steps), ('root', 0, 2e-5), ('root', 3, 1.00002),
                                ('root', 7, 2e-5), ('q', 0, 2e-5), ('dq', 0, 2e-5), ('torque', 0, 2e-5),
                                ('root', 1, float('nan')), ('root', 1, infinity)]:
        with assertion.assertRaisesRegex(RuntimeError, 'terminal state restoration failed'):
            restore(field, index, value)
    print('ROLLBACK_CHECK_PASSED', flush=True)
    app.close()


class RestorationTest(unittest.TestCase):
    @unittest.skipUnless(find_spec('isaaclab'), 'requires the Isaac Lab environment')
    def test_world_position_roundoff_and_other_state_errors(self):
        # Kit shutdown can consume a nonzero Python exit code; also check the end marker.
        result = subprocess.run([sys.executable, '-m', 'simulation.isaaclab.test_stair_restore', '--check'],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout[-4000:])
        self.assertIn('ROLLBACK_CHECK_PASSED', result.stdout, result.stdout[-4000:])


if __name__ == '__main__':
    if sys.argv[1:] == ['--check']:
        check_readback()
    else:
        unittest.main()
