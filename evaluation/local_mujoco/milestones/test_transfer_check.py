# Author: Codex (IIC)
"""Coplanar landing forces cannot supply the last 40 ms of tread support."""
import hashlib
import io
import json
import unittest
import zipfile

import numpy as np

from transfer_check import confirm, review


class TransferCheck(unittest.TestCase):
    def rollout(self):
        n = 320
        r = dict(reason="landing", di="DOWN", n=10, rise=.18, go=.29, hz=200,
                 weight_n=100., arrive=0., accepted=n)
        rows = []

        def load(t, body, surface, x, top):
            rows.append([t, body, surface, 40., 1., x, 0., top-.001, 0., 0., 40., 0., 0., 0., -.002])

        for i in range(10):
            for j in range(8):
                load(8*i+j+1, i % 2, i, 1.145+i*.29, (9-i)*.18)
        for t in range(73, n+1):
            load(t, 1-((t-73)//12) % 2, 10, 4.0, 0.)
        pose = np.zeros((n, 4))
        pose[:, 0] = np.linspace(3.5, 5.3, n)
        pose[:, 3] = 1.
        state = np.zeros((n, 187))
        state[:, 7] = .5
        return dict(record=json.dumps(r), state=state, pose=pose, contact_extra=np.array(rows),
                    body_names=np.array(["left_ankle_roll_link", "right_ankle_roll_link", "pelvis"]),
                    geom_names=np.array(["iic_tread_%d" % i for i in range(1, 11)]+["iic_landing"]))

    def test_unresolved_top_breaks_same_foot_dwell(self):
        z = self.rollout()
        self.assertTrue(confirm(z))
        # A sphere centre inside the box can still have a large upward contact force.
        z["contact_extra"][75, [7, 14]] = [-.004, -.005]
        self.assertFalse(confirm(z))

    def test_landing_force_or_nonfoot_contact_cannot_pass(self):
        z = self.rollout()
        z["contact_extra"][75, [2, 5]] = [10., 4.]
        self.assertFalse(confirm(z))
        z = self.rollout()
        z["contact_extra"][-1, 1] = 2
        self.assertFalse(confirm(z))

    def test_early_exit_and_missing_ticks(self):
        self.assertFalse(confirm(dict(record='{"reason": "end"}')))
        z = self.rollout()
        z["state"] = z["state"][:-1]
        with self.assertRaises(ValueError):
            confirm(z)

    def test_final_forward_and_upright_are_required(self):
        z = self.rollout()
        z["state"][-1, 7] = .1
        self.assertFalse(confirm(z))
        z = self.rollout()
        z["pose"][-1, 3] = .9
        self.assertFalse(confirm(z))

    def test_archive_separates_variants_and_rejects_duplicates_or_bad_digest(self):
        def archive(bad_digest=False):
            data, manifest = io.BytesIO(), []
            with zipfile.ZipFile(data, "w") as out:
                for i, delay in enumerate((1, 2)):
                    z = self.rollout()
                    r = dict(json.loads(z["record"]), group="latpanel", index=i, ramp=False,
                             spec=[0.] * 4, params={"lat": delay})
                    z["record"] = json.dumps(r)
                    buf = io.BytesIO()
                    np.savez(buf, **z)
                    name = f"{i}.npz"
                    out.writestr(name, buf.getvalue())
                    digest = hashlib.sha256(buf.getvalue()).hexdigest()
                    manifest.append(f"{'0'*64 if bad_digest else digest}  {name}\n")
                out.writestr("SHA256SUMS.txt", "".join(manifest))
            return data

        batches = review([archive()])
        self.assertEqual([(r["variant"], r["confirmed"]) for r in batches], [(1, 1), (2, 1)])
        with self.assertRaisesRegex(ValueError, "duplicate rollout"):
            review([archive(), archive()])
        with self.assertRaisesRegex(ValueError, "0.npz"):
            review([archive(bad_digest=True)])
