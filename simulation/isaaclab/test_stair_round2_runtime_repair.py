from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from simulation.isaaclab import stair_round2_runtime_repair as repair
from simulation.isaaclab.stair_command_successor import RECORD, read, save, sha, signature, verify


class RuntimeRepairTest(unittest.TestCase):
    def test_verified_checkpoint_contract_and_restart_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / repair.ANKLE
            root.mkdir()
            weights = root / "weights"
            weights.write_bytes(b"seeded")
            h = sha(weights)
            d = dict(ppo_updates=320, sha256=h, remote_sha256=h, bytes=6, remote_bytes=6,
                     shared=False, parent_ids=[repair.FOLDER], permissions=[dict(type="user",role="owner")])
            receipt = root / "private-drive.json"
            save(receipt,d)
            state = dict(status="prepared",ppo_updates=320,checkpoint_sequence=320)
            with patch.object(repair,"PARENT_SHA256",h):
                self.assertEqual(repair.boundary(root,state,receipt,weights), (320,h))
                with self.assertRaisesRegex(ValueError,"unstarted"):
                    repair.boundary(root,dict(state,status="interrupted"),receipt,weights)
                other = root / "wrong-folder"
                save(other,dict(d,parent_ids=["elsewhere"]))
                with self.assertRaisesRegex(ValueError,"private"):
                    repair.boundary(root,state,other,weights)

    def test_subsequent_repair_requires_own_verified_file_and_explicit_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / repair.ROUND2
            root.mkdir()
            weights = root / "weights"
            weights.write_bytes(b"next")
            h = sha(weights)
            state = dict(status="failed",ppo_updates=325,checkpoint_sequence=325,
                         error="Measured torso pose did not reach the verification reset delta")
            save(root/"health.stop",dict(reason=repair.GENERAL_REPAIR))
            base = dict(experiment=root.name,checkpoint_sequence=325,ppo_updates=325,sha256=h,remote_sha256=h,
                        bytes=4,remote_bytes=4,shared=False,parent_ids=[repair.FOLDER],drive_file_id="remote",
                        sha256_verified_utc="verified",permissions=[dict(type="user",role="owner")])
            receipt=root/"remote.json"
            save(receipt,base)
            self.assertEqual(repair.boundary(root,state,receipt,weights,expected=(325,h)),(325,h))
            for name, change in (("foreign",dict(experiment="other")),("unverified",dict(sha256_verified_utc=None)),
                                 ("wrong_snapshot",dict(checkpoint_sequence=324))):
                wrong=root/name;save(wrong,dict(base,**change))
                with self.subTest(name=name),self.assertRaises(ValueError):
                    repair.boundary(root,state,wrong,weights,expected=(325,h))
            with self.assertRaises(ValueError):
                repair.boundary(root,state,receipt,weights,expected=(326,h))

    def test_preserves_old_manifest_and_checkpoint_when_rebound(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            code = base / "code"
            code.mkdir()
            def git(*args):
                return subprocess.check_output(["git",*args],cwd=code,text=True).strip()
            git("init","-q")
            for text in ("prior","repaired"):
                (code/"code.txt").write_text(text)
                git("add",".")
                git("-c","user.email=local@example.invalid","-c","user.name=Test","commit","-qm",text)
                if text=="prior":
                    old=git("rev-parse","HEAD")
            current=git("rev-parse","HEAD")
            run=base/repair.ANKLE
            (run/"training").mkdir(parents=True)
            weights=base/"weights.pt"
            weights.write_bytes(b"same")
            h=sha(weights)
            receipt=base/"private.json"
            save(receipt,dict(ppo_updates=320,sha256=h,remote_sha256=h,bytes=4,remote_bytes=4,shared=False,
                             parent_ids=[repair.FOLDER],permissions=[dict(type="user",role="owner")]))
            initial=dict(status="prepared",ppo_updates=320,checkpoint_sequence=320)
            save(run/"training/session.json",initial)
            save(run/"adaptive-ppo-launch.json",dict(commit=old,worktree="/previous"))
            save(run/"training/manifest.json",dict(should_be="immutable"))
            sealed={k:sha(run/k) for k in ("adaptive-ppo-launch.json","training/manifest.json")}
            save(run/RECORD,dict(source_commit=old,sealed_files_sha256=sealed))
            key=base/"key"
            subprocess.run(["openssl","genpkey","-algorithm","Ed25519","-out",str(key)],check=True)
            signature(run,key)
            old_attestation=sha(run/RECORD)
            with (patch.object(repair,"PARENT_SHA256",h),patch.object(repair,"HERE",code),
                  patch.object(repair,"PREVIOUS",old)):
                r=repair.install(run,weights,receipt)
                self.assertEqual(r["previous_attestation_sha256"],old_attestation)
                self.assertEqual(repair.install(run,weights,receipt),r)
            self.assertEqual(sha(run/"runtime-revisions"/old/RECORD),old_attestation)
            self.assertEqual(verify(run)["source_commit"],current)
            self.assertEqual(read(run/"training/session.json"),initial)
            self.assertEqual(sha(run/"training/manifest.json"),sealed["training/manifest.json"])
            self.assertEqual(sha(run/"runtime-revisions"/current/"checkpoint-320.pt"),h)
