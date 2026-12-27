"""A separate sensitivity test of the two waist and shoulder offsets in the USD."""
import numpy as np


def compile_scene(spec, mode):
    if mode not in ('lift', 'frames'):
        raise ValueError(mode)
    original=spec.compile()
    if mode=='lift':
        return original,original
    changes={'waist_roll_link':(.035,.044), 'torso_link':(.019,0.),
             'left_shoulder_pitch_link':(.23778,.24778), 'right_shoulder_pitch_link':(.23778,.24778)}
    expect=original.body_pos.copy()
    for name,(old,new) in changes.items():
        body=spec.find_body(name)
        assert abs(body.pos[2]-old)<1.e-7
        body.pos[2]=new
        expect[original.body(name).id,2]=new
    model=spec.compile()
    np.testing.assert_allclose(expect,model.body_pos,atol=1.e-10,rtol=0.)
    for field in ('body_mass','body_inertia','body_ipos','body_quat','dof_armature','dof_damping',
                  'jnt_range','jnt_axis','jnt_pos','geom_size','geom_type','geom_pos','geom_quat',
                  'geom_friction','geom_solref','geom_contype','geom_conaffinity','actuator_ctrlrange'):
        np.testing.assert_array_equal(getattr(original,field),getattr(model,field))
    return original,model
