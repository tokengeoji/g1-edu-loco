"""Ablation only. Augment the official MuJoCo shapes with selected USD terrain colliders."""
import math
import numpy as np
import mujoco

FLAG=16


def compile_scene(spec,mode):
    if mode not in ('shin','tip','both','outer'):
        raise ValueError(mode)
    original=spec.compile()
    if np.any((original.geom_contype|original.geom_conaffinity)&FLAG):
        raise ValueError('reserved collision bit in use')
    g=spec.worldbody.first_geom()
    while g is not None:
        if g.name.startswith('iic_') and (g.contype|g.conaffinity):
            g.conaffinity|=FLAG
        g=spec.worldbody.next_geom(g)
    names=[]
    for side in ('left','right'):
        def add(body,tag,kind,pos,size,theta=0.):
            name='usd_'+side+'_'+tag
            spec.find_body(side+"_"+body+"_link").add_geom(
                name=name,type=kind,pos=pos,size=size,quat=[math.cos(theta/2),0.,math.sin(theta/2),0.],
                group=5,rgba=[0.,0.,0.,0.],mass=0.,contype=FLAG,conaffinity=0)
            names.append(name)
        if mode in ('shin','both','outer'):
            add('knee','front',mujoco.mjtGeom.mjGEOM_CYLINDER,[.055,0.,-.13],[.01,.10,0.],.10)
        if mode in ('shin','both'):
            add('knee','central',mujoco.mjtGeom.mjGEOM_CYLINDER,[0.,0.,-.20],[.023,.075,0.])
        if mode in ('tip','both'):
            add('ankle_roll','tip',mujoco.mjtGeom.mjGEOM_SPHERE,[.14,0.,-.028],[.005,0.,0.])
    model=spec.compile()
    for k in ('body_mass','body_inertia','body_ipos','body_iquat','jnt_range','dof_damping','dof_armature','actuator_ctrlrange'):
        np.testing.assert_array_equal(getattr(model,k),getattr(original,k),err_msg=k)
    assert model.ngeom==original.ngeom+len(names)
    terrain={}
    for i in range(model.ngeom):
        name=model.geom(i).name
        if name in names:
            assert model.geom_contype[i]==FLAG and model.geom_conaffinity[i]==0
        if model.geom_conaffinity[i]&FLAG:
            terrain[name]=i
    assert len(terrain)==13 and all('iic_tread_'+str(i) in terrain for i in range(1,11)),tuple(terrain)
    assert all(model.geom_bodyid[i]==0 for i in terrain.values())
    # Verify every original shape, separately accounting for the extra terrain-only mask bit.
    keep=[i for i in range(model.ngeom) if model.geom(i).name not in names]
    assert [model.geom(i).name for i in keep]==[original.geom(i).name for i in range(original.ngeom)]
    for key in ('geom_type','geom_bodyid','geom_group','geom_pos','geom_quat','geom_size','geom_friction',
                'geom_contype','geom_rgba','geom_dataid','geom_solref','geom_solimp','geom_margin','geom_gap'):
        np.testing.assert_array_equal(getattr(model,key)[keep],getattr(original,key),err_msg=key)
    np.testing.assert_array_equal(model.geom_conaffinity[keep]&~FLAG,original.geom_conaffinity)
    for key in ('body_pos','body_quat','jnt_axis','jnt_pos','jnt_type','jnt_limited','jnt_qposadr',
                'jnt_dofadr','actuator_trnid','actuator_ctrlrange','actuator_ctrllimited','actuator_gear',
                'actuator_gainprm','actuator_biasprm','dof_frictionloss','dof_armature','jnt_actfrcrange'):
        np.testing.assert_array_equal(getattr(model,key),getattr(original,key),err_msg=key)
    assert original.opt.disableflags==model.opt.disableflags
    return original,model
