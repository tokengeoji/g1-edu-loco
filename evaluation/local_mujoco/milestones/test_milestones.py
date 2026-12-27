import unittest
import numpy as np
from strict import sequence, landing, streaks
from costs import costs
from residual import adjust
from protect import predict
from verify_series import passed_series
from support_geometry import contiguous_start


class Support(unittest.TestCase):
    def test_released_sample_log(self):
        import gzip
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from verify_series import previous_rollouts
        body = b'{"record":{"seed":17}}'
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'example'
            base = folder/'archive'
            base.mkdir(parents=True)
            src = base/'rollouts.jsonl.gz'
            src.write_bytes(gzip.compress(body))
            (base/'output.drive.json').write_text(json.dumps(dict(
                dataset='gpu1_local_example', name='output.tar', entries=1,
                rollout_sha256=hashlib.sha256(body).hexdigest())))
            self.assertEqual(list(previous_rollouts(folder)),[json.loads(body)])
            src.write_bytes(gzip.compress(body+b' '))
            with self.assertRaises(ValueError):
                list(previous_rollouts(folder))

    def test_same_foot_and_one_tick_gap(self):
        for width in (8,20):
            a=np.zeros((width,1,2))
            a[:width//2,0,0]=35.
            a[width//2:,0,1]=35.
            self.assertEqual(sequence(a,35.,width),([], ''))
            a[:,0,0]=35.
            self.assertEqual(sequence(a,35.,width),([width], 'L'))
            a[width//2,0,0]=34.999
            self.assertEqual(sequence(a,35.,width),([], ''))

    def test_no_reuse_or_skipping(self):
        a=np.zeros((80,10,2))
        a[:,0,1]=36.
        a[:8,1,0]=40.
        a[16:,2:,0]=41.
        self.assertEqual(sequence(a,35.,8),([8], 'R'))
        a[8:16,1,0]=35.
        self.assertEqual(sequence(a,35.,8),(list(range(8,81,8)), 'R'+'L'*9))

    def test_flat(self):
        p=np.ones((101,4))
        p[:,0]=np.linspace(3.90,4.91,101)
        a=np.zeros((101,2))
        a[:8,0]=35.
        a[-8:,1]=35.
        self.assertTrue(landing(p,a,1,100.,200))
        self.assertFalse(landing(p,a,None,100.,200))
        self.assertFalse(landing(p,a,2,100.,200))
        self.assertFalse(landing(p,a,1,100.,500))
        a[-8,1]=34.999
        self.assertFalse(landing(p,a,1,100.,200))
        a[-8,1]=35.
        p[-1,0]=4.89
        self.assertFalse(landing(p,a,1,100.,200))
        p[-1,0]=4.91
        p[-1,3]=.79
        self.assertFalse(landing(p,a,1,100.,200))

    def test_recovery_after_mixed_window(self):
        a=np.zeros((11,1,2))
        a[:3,0,0]=36.
        a[3:,0,1]=35.
        self.assertEqual(sequence(a,35.,8),([11],'R'))
        self.assertEqual(streaks(a[:,0]>=35.)[-1].tolist(),[0,8])


class GeometryCheck(unittest.TestCase):
    def test_one_foot_windows(self):
        from support_geometry import contiguous_start
        a=np.zeros((16,2))
        a[:4,0]=35.
        a[4:11,1]=35.
        self.assertEqual(contiguous_start(a,35.,8),(None,None))
        a[11,1]=35.
        self.assertEqual(contiguous_start(a,35.,8),(4,1))
        a[6,1]=34.999
        self.assertEqual(contiguous_start(a,35.,8),(None,None))
        self.assertEqual(contiguous_start(a[:4],35.,8),(None,None))



class FaceSupport(unittest.TestCase):
    @staticmethod
    def make_trace():
        import json
        n=181
        p=np.zeros((n,14))
        p[:80,0]=np.linspace(.45,3.89,80)
        p[80:,0]=np.linspace(3.90,4.91,n-80)
        p[:,3]=.9
        c=np.zeros((n,15))
        c[:,0]=np.arange(1,n+1)
        c[:,1]=np.arange(n)//8%2
        c[:,2]=np.minimum(10,np.arange(n)//8)
        c[:,3]=c[:,10]=35.
        c[:,4]=1.
        c[:,5]=1.145+.29*c[:,2]
        names=[f'iic_tread_{j}' for j in range(1,11)]+['iic_landing']
        return dict(record=json.dumps(dict(hz=200,weight_n=100.,arrive=.405,checked_vx=[[n,.4]])),
                    pose=p,contact_extra=c,geom_names=np.array(names),
                    body_names=np.array(['left_ankle_roll_link','right_ankle_roll_link','pelvis']),
                    bounds=np.array([[-1.],[1.],[-.9],[.9],[5.],[10.]]),state=np.zeros((n,3)))

    def test_last_tread_is_separate_from_landing(self):
        import json
        from support_geometry import validate
        for di in ('UP','DOWN'):
            z=self.make_trace()
            z['record']=json.dumps(dict(json.loads(z['record']),di=di,n=10,rise=.18,go=.29))
            c=z['contact_extra']
            k=np.minimum(10,c[:,2]+1)
            c[:,7]=.18*(k if di=='UP' else 10-k)
            self.assertTrue(validate(z)['geometry'])
            self.assertTrue(validate(z)['landing'])
            # Both boxes share the same height. A force on the landing cannot fill the tenth window.
            saved=c[72].copy()
            c[72,2],c[72,5]=10,3.91
            self.assertEqual(validate(z)['level'],9)
            c[72]=saved
            # A sphere's contact point is midway between surfaces. Recover the original top.
            c[72,7]-=.001
            self.assertFalse(validate(z)['geometry'])
            c[72,-1]=-.002
            self.assertTrue(validate(z)['geometry'])
            c[72,10]=34.9999999
            self.assertEqual(validate(z)['level'],9)

    def test_landing_and_nonfoot_are_independent(self):
        import json
        from support_geometry import validate
        z=self.make_trace()
        z['record']=json.dumps(dict(json.loads(z['record']),di='UP',n=10,rise=.18,go=.29))
        c=z['contact_extra']
        c[:,7]=.18*np.minimum(10,c[:,2]+1)
        z['pose'][-1,0]=4.89999
        self.assertFalse(validate(z)['landing'])
        z['pose'][-1,0]=4.91
        self.assertTrue(validate(z)['landing'])
        z['contact_extra']=np.vstack((c,c[-1]))
        z['contact_extra'][-1,1]=2
        self.assertTrue(validate(z)['contact'])
        self.assertTrue(validate(z)['geometry'])

    def test_vertical_faces_and_nonfoot(self):
        from load_check import audit
        z=self.make_trace()
        self.assertTrue(audit(z)['ok'])
        for column,value in [(1,1.),(4,.999),(5,1.31),(10,-35.),(10,34.9999)]:
            z=self.make_trace()
            z['contact_extra'][0,column]=value
            self.assertEqual(audit(z)['reason'],'tread_1')
        z=self.make_trace()
        z['contact_extra'][99,1]=2
        z['contact_extra'][99,3]=0.
        self.assertIn('contact',audit(z)['reason'])

    def test_delayed_arrival_and_limits(self):
        from load_check import audit
        z=self.make_trace()
        z['contact_extra'][80:82,4]=.96
        self.assertEqual(audit(z)['reason'],'distance')
        z['pose'][80:,0]=np.linspace(3.90,5.00,101)
        self.assertTrue(audit(z)['ok'])
        z['state'][90,0]=.90001
        self.assertIn('limits',audit(z)['reason'])
        z['state'][90,0]=.9
        z['pose'][100,3]=.799
        self.assertIn('posture',audit(z)['reason'])

    def test_minimum_distance(self):
        from verify_ticks import check_episode
        with self.assertRaisesRegex(ValueError,'minimum landing distance'):
            check_episode({}, {}, {},landing_distance=.9999)


class Confirmation(unittest.TestCase):
    def test_independent_counts(self):
        from confirmation_stats import wilson
        lower,upper=wilson(418,500)
        self.assertAlmostEqual(lower,.80100536,places=7)
        self.assertAlmostEqual(upper,.86587108,places=7)
        self.assertLess(wilson(170,200)[0],.8)
        for k,n in ((0,0),(1,0),(-1,100),(101,100)):
            with self.assertRaises(ValueError):
                wilson(k,n)

    def test_no_partial_or_mixed_success(self):
        def point(n,up=80,down=80):
            return dict(update=n,training=str(n),evaluation={'UP':{'safe':up},'DOWN':{'safe':down}})
        good=[point(n) for n in (100,150,200)]
        self.assertTrue(passed_series(good))
        self.assertFalse(passed_series(good[:2]))
        self.assertFalse(passed_series(good[:2]+[point(250)]))
        self.assertFalse(passed_series([point(100,99,79),point(150,79,99),point(200,99,99)]))
        good[2]['training']=good[0]['training']
        self.assertFalse(passed_series(good))

    def test_independent_vertical_window(self):
        for width in (8,20):
            load=np.zeros((width+2,2))
            load[1:,0]=35.
            load[width//2,0]=34.99
            load[2:,1]=35.
            self.assertEqual(contiguous_start(load,35.,width),(2,1))
            self.assertEqual(contiguous_start(load[:-1],35.,width),(None,None))


class CostAndPolicy(unittest.TestCase):
    def test_rejected_tick_and_knee(self):
        names=['left_knee_joint','right_knee_joint','waist_pitch_joint']
        q=np.array([[-.01,.04,.95],[-.1,-.1,.99]])
        dq=np.ones_like(q)*10.
        bounds=np.stack([-np.ones(3),np.ones(3),np.zeros(3),np.ones(3),np.ones(3)*10.,np.ones(3)])
        for hz in (200,500):
            result=costs(q,dq,bounds,names,hz,True)
            np.testing.assert_allclose(result*hz,[[0,0,-.625],[-.9,0,0],[-.9,-.15,0],[-2,-2,-2]],atol=1e-12)
            accepted=costs(q,dq,bounds,names,hz,False)
            np.testing.assert_allclose(accepted[3],result[3])
            self.assertLess(accepted[1,0],result[1,0])

    def test_roll_feedback_is_directional(self):
        q=np.zeros(29);v=np.zeros(29);scales=np.ones(29)
        params=[.018,2.,1.5,.03,0.,0.,.06,.04,0.,0.,-.04,.054,.17]
        q[-2:]=[.226,-.226]
        x=np.zeros(29,dtype=np.float32)
        x[-2:]=[.31,-.31]
        np.testing.assert_allclose(predict(x.copy(),q,v,scales,params,.74,2.)[-2:],[.17,-.17])
        np.testing.assert_allclose(predict(-x.copy(),q,v,scales,params,.74,2.),-x)
        np.testing.assert_allclose(predict(x.copy(),q,v,scales,params,.5,2.),x)
        np.testing.assert_allclose(predict(x.copy(),q,v,scales,params[:11],.74,2.),x)

    def test_residual_respects_standing_and_no_mutation(self):
        x=np.zeros(29,dtype=np.float32)
        a=adjust(x,np.array([.49]),x,[0.],np.ones(29),np.ones(20),.5,0.)
        np.testing.assert_array_equal(a,x)
        b=adjust(x,np.array([.49]),x,[.5],np.ones(29),np.ones(20),.5,0.)
        self.assertGreater(abs(b).sum(),0.)
        self.assertEqual(abs(x).sum(),0.)
        c=adjust(x,np.array([.49]),x,[.5],np.ones(29),np.ones(20),.54,0.)
        e=adjust(x,np.array([.49]),x,[.5],np.ones(29),np.ones(10))
        np.testing.assert_array_equal(c,e)


if __name__ == '__main__':
    unittest.main()
