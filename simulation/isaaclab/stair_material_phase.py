# Author: Codex (IIC)
"""Prepare an isolated strict-material successor from an immutable official PPO checkpoint."""
import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from simulation.isaaclab import stair_official
from simulation.isaaclab.stair_contact_motion import MATERIAL, RULE_IDS, configured_estimator
from simulation.isaaclab.stair_course import GAIT_RULE_ID, geometry_batch
from simulation.isaaclab.stair_dynamics import configured_dynamics, training_armature_profile
from simulation.isaaclab.stair_slip import LEGACY_SAFE_GAIT_RULE_ID, MATERIAL_GAIT_RULE_ID

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def verify_state(source, saved):
    """Check all model tensors, Adam scalars/moments, and exploration RNG after serialization."""
    def same(a, b):
        if type(a) is not type(b):
            return False
        if torch.is_tensor(a):
            return a.dtype == b.dtype and torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return a == b
    keys = ('mean_policy', 'critic', 'log_std', 'optimizer', 'torch_rng', 'cuda_rng')
    if not all(same(source[k], saved[k]) for k in keys):
        raise ValueError('Policy, critic, variance, Adam or RNG failed the continuation round-trip')


def prepare(source_run, checkpoint, expected_sha, destination, model):
    if GAIT_RULE_ID != MATERIAL_GAIT_RULE_ID or configured_estimator() != MATERIAL:
        raise ValueError('Prepare with both material phase and estimator enabled and G1_STAIR_SAFE_FINISH=1')
    source_run, checkpoint, destination = (p.resolve() for p in (source_run, checkpoint, destination))
    if destination.exists() or destination.is_relative_to(source_run):
        raise ValueError('Use a fresh successor output outside the original training directory')
    mfile = source_run/'manifest.json'
    manifest = read(mfile)
    origin = stair_official.provenance(model, GAIT_RULE_ID)
    if manifest['official_initialization'] != origin or manifest['gait_rule_id'] != LEGACY_SAFE_GAIT_RULE_ID:
        raise ValueError('Source is not the original official Stair training contract')
    with checkpoint.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != expected_sha:
            raise ValueError('Material phase parent SHA mismatch')
        f.seek(0)
        parent = torch.load(f, map_location='cpu', weights_only=True)
    progress = parent['progress']
    n = progress['ppo_updates']
    if (progress['initialization_mode'] != origin['mode'] or progress['gait_rule_id'] != LEGACY_SAFE_GAIT_RULE_ID
            or progress['command_protocol'] != origin['command_protocol'] or progress['physical_envs'] != 75
            or progress['nominal_eval_envs'] != 75 or n <= 1 or progress['status'] in ('interrupted','completed')
            or manifest['continual']['num_envs'] != 75 or manifest['continual']['nominal_envs'] != 75):
        raise ValueError('Unexpected parent initial policy, width, lifecycle or command/gait contract')
    phase = dict(schema=1, parent_update=n, parent_sha256=expected_sha, prior_gait=LEGACY_SAFE_GAIT_RULE_ID,
                 gait_rule_id=GAIT_RULE_ID, slip_rule_id=RULE_IDS[MATERIAL])
    profile = read(source_run/'training-command-curriculum.json')
    heading = read(source_run/'training-heading-reward.json')
    if (profile['mode'] != 'random-speed-entry-v3' or progress['training_command_curriculum'] != profile
            or progress['training_heading_reward'] != heading):
        raise ValueError('Command or heading phase disagrees with the official parent')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.preparing-material-', dir=destination.parent))
    try:
        proofs = staging/'initialization-evidence'
        proofs.mkdir()
        for idx, name in enumerate((stair_official.BASELINE, stair_official.CANDIDATE)):
            record = read(source_run/name)
            if record['gait_rule_id'] != LEGACY_SAFE_GAIT_RULE_ID:
                raise ValueError('Unexpected initialization evidence rule')
            for rel in (Path(name), Path(record['checkpoint_path']), Path('partial-traces')/record['archive']['receipt_path']):
                if rel.is_absolute() or '..' in rel.parts:
                    raise ValueError('Invalid relative provenance path')
                (proofs/rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_run/rel, proofs/rel)
            stair_official.verify_prior_boundary(proofs, idx, 75, expected_gait=LEGACY_SAFE_GAIT_RULE_ID)
        shutil.copyfile(source_run/'checkpoint-0000.provenance.json', proofs/'checkpoint-0000.provenance.json')
        shutil.copyfile(mfile, proofs/'parent-manifest.json')
        for name in ('training-command-curriculum.json','training-heading-reward.json','training-approach.json'):
            shutil.copyfile(source_run/name, staging/name)
        child = {k:v for k,v in parent.items() if k not in ('recovery_decision','recovery_state')}
        child['progress'] = dict(progress, status='prepared', gait_rule_id=GAIT_RULE_ID, material_phase=phase)
        child['official_initialization'] = origin
        (staging/'rolling').mkdir()
        boot = staging/'material-parent.pt'
        with boot.open('xb') as f:
            torch.save(child, f)
            f.flush()
            os.fsync(f.fileno())
        reloaded = torch.load(boot,map_location='cpu',weights_only=True)
        verify_state(parent,reloaded)
        bootstrap_sha = digest(boot)
        os.link(boot,staging/'rolling'/f"checkpoint-{progress['checkpoint_sequence']%2}.pt")
        write(staging/'session.json',child['progress'])
        courses=json.loads(json.dumps([c.metadata() for c in geometry_batch(75)]))
        for old,new in zip(manifest['courses'],courses,strict=True):
            # The parent stores measured USD collider geometry after scene creation.
            new['collider_geometry'] = old['collider_geometry']
            if any(new[k] != v for k,v in old.items() if k not in ('gait_rule_id','loaded_slip_criteria')):
                raise ValueError('Successor geometry, command or reward contract differs')
        argv=['simulation/isaaclab/stair_train.py','--headless','--enable_cameras','--device','cuda:0',
              '--until-complete','--eval-every','5','--vary-training-approach','--interleave-partial-checks',
              '--model',str(model.resolve()),'--seed',str(manifest['seed']),'--output',str(destination),
              '--num-envs','75','--resume']
        sources = [*Path(__file__).parent.glob('stair_*.py'),ROOT/'simulation/policy/training_prep/stair_network.py',
                   ROOT/'simulation/policy/training_prep/ppo_rollout.py']
        source_hashes = {str(p.relative_to(ROOT)):digest(p) for p in sources}
        manifest.update(argv=argv, started_utc=datetime.now(timezone.utc).isoformat(),
                        gait_rule_id=GAIT_RULE_ID,courses=courses,live_url=None,
                        material_phase=phase, material_bootstrap_sha256=bootstrap_sha,
                        source_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                        source_sha256=source_hashes)
        write(staging/'manifest.json',manifest)
        lineage=dict(parent_checkpoint=str(checkpoint), parent_manifest_sha256=digest(mfile),
                     bootstrap_sha256=bootstrap_sha, parent=phase, weights_adam_cpu_cuda_rng_exact=True,
                     inherited={k:progress[k] for k in ('ppo_updates','optimizer_steps','transitions','rollouts_attempted','checkpoint_sequence')},
                     archival_rules=LEGACY_SAFE_GAIT_RULE_ID, startup_command=argv)
        write(staging/'material-provenance.json',lineage)
        staging.rename(destination)
        return lineage
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def prepare_armature(source, checkpoint, expected_sha, destination, model):
    """Fork a material checkpoint byte-for-byte, with release armature restricted to training resets."""
    source, checkpoint, destination = (p.resolve() for p in (source, checkpoint, destination))
    profile = training_armature_profile()
    if (profile != "release-v1" or configured_dynamics()["armature"] != "asset"
            or GAIT_RULE_ID != MATERIAL_GAIT_RULE_ID or configured_estimator() != MATERIAL):
        raise ValueError("Use the strict material profile, nominal asset armature and training-only release-v1")
    if destination.exists() or destination.is_relative_to(source.parent):
        raise ValueError("Prepare a new output outside the source run")
    manifest = read(source / "manifest.json")
    if (manifest.get("gait_rule_id") != MATERIAL_GAIT_RULE_ID or not manifest.get("material_phase")
            or manifest["official_initialization"] != stair_official.provenance(model, GAIT_RULE_ID)
            or "training_armature_profile" in manifest["continual"]):
        raise ValueError("Expected a material parent under nominal armature")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "training"
        rolling = stage / "rolling"
        rolling.mkdir(parents=True)
        pin = stage / "armature-parent.pt"
        shutil.copyfile(checkpoint, pin)
        if digest(pin) != expected_sha:
            raise ValueError("Material training-armature parent checksum mismatch")
        weights = torch.load(pin, map_location="cpu", weights_only=True)
        p = weights["progress"]
        if (p["gait_rule_id"] != MATERIAL_GAIT_RULE_ID or p.get("material_phase") != manifest["material_phase"]
                or p.get("initialization_mode") != manifest["official_initialization"]["mode"]
                or p["status"] in ("interrupted", "completed") or p["ppo_updates"] < 1):
            raise ValueError("Checkpoint and material source disagree or session is inactive")
        for name, key in (("training-command-curriculum.json", "training_command_curriculum"),
                          ("training-heading-reward.json", "training_heading_reward")):
            if read(source / name) != p.get(key):
                raise ValueError(f"Checkpoint schedule mismatch for {name}")
        (stage / "verification").mkdir()
        for name in ("training-command-curriculum.json", "training-heading-reward.json", "training-approach.json",
                     "material-provenance.json", "material-parent.pt", MATERIAL_GAIT_RULE_ID + ".json",
                     "verification/plan.json"):
            shutil.copyfile(source / name, stage / name)
        if digest(stage / "material-parent.pt") != manifest["material_bootstrap_sha256"]:
            raise ValueError("Material bootstrap checkpoint digest mismatch")
        shutil.copytree(source / "initialization-evidence", stage / "initialization-evidence")
        for update in (0, 1):
            stair_official.verify_prior_boundary(stage / "initialization-evidence", update, 75,
                                                 expected_gait=LEGACY_SAFE_GAIT_RULE_ID)
        os.link(pin, rolling / f"checkpoint-{p['checkpoint_sequence'] % 2}.pt")
        phase = dict(profile=profile, parent_sha256=expected_sha, parent_update=p["ppo_updates"],
                     parent_sequence=p["checkpoint_sequence"], source=str(checkpoint), nominal_armature="asset",
                     source_manifest_sha256=digest(source / "manifest.json"))
        argv = list(manifest["argv"])
        argv[argv.index("--output") + 1] = str(destination)
        if "--live-port" in argv:
            index = argv.index("--live-port")
            del argv[index:index+2]
        child = dict(manifest, argv=argv, live_url=None, training_armature_phase=phase,
                     continual=dict(manifest["continual"], training_armature_profile=profile))
        write(stage / "manifest.json", child)
        write(stage / "session.json", dict(p, status="prepared"))
        stage.rename(destination)
    return dict(phase=phase, startup_command=argv)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source-training',type=Path,required=True)
    cli.add_argument('--checkpoint',type=Path,required=True)
    cli.add_argument('--sha256',required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--model',type=Path,required=True)
    cli.add_argument('--training-armature-only',action='store_true',
                     help='Prepare a training-only armature trial from an existing material checkpoint')
    args=cli.parse_args()
    prepare_phase = prepare_armature if args.training_armature_only else prepare
    print(json.dumps(prepare_phase(args.source_training,args.checkpoint,args.sha256,args.output,args.model),indent=2))
