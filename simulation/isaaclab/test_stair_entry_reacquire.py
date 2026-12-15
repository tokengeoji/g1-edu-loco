"""Check the versioned view-recovery budget and the active train/evaluation command routes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from simulation.isaaclab.stair_entry_readiness_v2 import FirstTread
from simulation.isaaclab.stair_entry_readiness_v4 import WaypointEntryReadiness
from simulation.isaaclab.stair_random_command import (
    EpisodeCommands, ORDINAL_ENTRY, REACQUIRE_ENTRY, WAYPOINT_ENTRY, apply_pending_curriculum,
    load_curriculum, milestone_command_spec,
)
from simulation.isaaclab.stair_vector_collect import _command_horizon, _configure_commands
from simulation.isaaclab.test_stair_entry_readiness import CAMERA


class ViewRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(mode=REACQUIRE_ENTRY, seed=31001, rollout=0)
        self.cam = EpisodeCommands(1, CAMERA, self.spec)
        self.gate = self.cam.gate

    def target(self, front):
        return FirstTread(front, front+.275, -.7, .10, 0., 1000, 0., 1000, 0.)

    def test_blind_lip_spends_bounded_travel_only_on_valid_observations(self):
        target = self.target(.263)
        for mode, expired in ((WAYPOINT_ENTRY, True), (REACQUIRE_ENTRY, False)):
            cmd = EpisodeCommands(1, CAMERA, {**self.spec, 'mode':mode})
            gate = cmd.gate
            gate.retreat_start[0] = (1000,.19)
            self.assertEqual(gate._retreat_limit(0, 1260, True, target), expired)
            self.assertTrue(gate._retreat_limit(0, 1260, False, target))
            self.assertTrue(gate._retreat_limit(0, 1260, True, None))

        self.gate.retreat_start[0] = (1000,.19)
        self.assertTrue(self.gate._retreat_limit(0, 1900, True, target))
        self.assertTrue(self.gate._retreat_limit(0, 1260, True, self.target(.35)))
        self.gate.odometry[0].distance = -.16
        self.assertTrue(self.gate._retreat_limit(0, 1260, True, target))

    def test_never_reverse_after_a_sole_crosses_or_on_bad_pose(self):
        feet = np.array([[.02,.09,-.77,1,0,0,0],[.02,-.09,-.77,1,0,0,0]])
        g = np.array([0.,0.,-1.])
        target=self.target(.25)
        self.assertTrue(self.gate._on_departure(0,target,feet,g))
        self.gate.crossed[0,1]=True
        self.assertFalse(self.gate._on_departure(0,target,feet,g))
        self.gate.crossed[0,1]=False
        feet[1,2]+=.1
        self.assertFalse(self.gate._on_departure(0,target,feet,g))

    def test_adoption_requires_the_exact_parent_update_and_hash(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            old=dict(schema=1,mode=ORDINAL_ENTRY,parent_update=232,parent_sha256='a'*64)
            phase=dict(schema=1,mode=REACQUIRE_ENTRY,parent_update=310,parent_sha256='b'*64,previous=old)
            (root/'training-command-curriculum.json').write_text(json.dumps(old))
            (root/'training-command-next.json').write_text(json.dumps(phase))
            def store(path,value):
                path.write_text(json.dumps(value))
            def adopt(update,sha):
                return apply_pending_curriculum(root,dict(ppo_updates=update),None,old,lambda _:sha,store)
            self.assertEqual(adopt(309,'b'*64),old)
            self.assertEqual(adopt(310,'c'*64),old)
            self.assertEqual(adopt(310,'b'*64),phase)
            progress=dict(ppo_updates=310,training_command_curriculum=old)
            self.assertEqual(load_curriculum(root,progress,None,lambda _:'b'*64),phase)

    def test_persistent_missing_localization_ends_before_rollout_deadline(self):
        # A future episode reset creates a fresh gate and clears the failure latch.
        gate=self.gate
        gate.phase[0]='step'
        gate.anchor[0]=[.20,-.7,.10,0.]
        gate.tread[0]=self.target(.20)
        feet=np.array([[[.02,.09,-.77,1,0,0,0],[.02,-.09,-.77,1,0,0,0]]])
        request=np.array([[.4,0.,0.]])
        gravity=np.array([[0.,0.,-1.]])
        for tick in range(0,800,10):
            gate.frame_tick=tick
            gate.valid_frame[0]=False
            cmd=gate.command(tick,request,gravity,np.zeros((1,3)),feet)
            np.testing.assert_array_equal(cmd,np.zeros((1,3)))
        self.assertTrue(gate.aborted[0])
        self.assertEqual(gate.last[0]['reason'],'entry_reacquisition_failed')
        self.assertFalse(EpisodeCommands(1,CAMERA,self.spec).gate.aborted[0])

    def test_training_evaluation_and_milestones_share_operator_protocol(self):
        env=SimpleNamespace(courses=[SimpleNamespace(kind='continuous',horizon_s=24.,pre_waypoint_horizon_s=None)],
                            cfg={'scene':{'camera':CAMERA}})
        _configure_commands(env,self.spec)
        self.assertTrue(isinstance(env.command_source.gate,WaypointEntryReadiness))
        self.assertTrue(env.command_source.gate.recover_to_view)
        self.assertEqual(_command_horizon(env.courses,self.spec),1500)
        self.assertEqual(milestone_command_spec(env.command_source.metadata(),1),self.spec)
        old_spec={**self.spec,'mode':ORDINAL_ENTRY}
        control=EpisodeCommands(1,CAMERA,old_spec)
        for tick in range(0,2950,10):
            np.testing.assert_array_equal(control.schedule.requested(tick),self.cam.schedule.requested(tick))
        self.assertTrue((self.cam.schedule.requested(9000)[:,0]>=.25).all())
        self.assertEqual(_command_horizon(env.courses,old_spec),1200)

if __name__=='__main__':
    unittest.main()
