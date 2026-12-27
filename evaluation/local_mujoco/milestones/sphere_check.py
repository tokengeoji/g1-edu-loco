import mujoco as mj
from pathlib import Path
import numpy as np
m=mj.MjModel.from_xml_path('/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml')
for i in range(m.ngeom):
 if m.geom_bodyid[i]==m.body('right_ankle_roll_link').id and (m.geom_contype[i] or m.geom_conaffinity[i]):
  print(i,int(m.geom_type[i]),m.geom_size[i],m.geom_pos[i])
print('engine',mj.__version__)
m=mj.MjModel.from_xml_string('<mujoco><worldbody><geom type="box" pos="0 0 -.1" size=".145 .65 .1"/><body><freejoint/><geom type="sphere" size=".005" mass="1"/></body></worldbody></mujoco>')
d=mj.MjData(m)
for z in [.004,.002,.00001,0.,-.001,-.005,-.008]:
 d.qpos[2]=z
 mj.mj_forward(m,d)
 c=d.contact[0]
 print(z,'pos_z',round(c.pos[2],6),'dist',round(c.dist,6),'normal_z',round(c.frame[2],6),'midpoint_error',round(c.pos[2]-.5*c.dist,6))
