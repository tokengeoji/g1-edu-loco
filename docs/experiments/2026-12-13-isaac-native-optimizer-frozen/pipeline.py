"""Pin requested model bytes then run a single frozen physics job at a time when GPU capacity allows."""
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
MATERIAL=RUNS / "isaac-g1-official-stair-ft-v1-material-v2"
LEGACY=RUNS / "isaac-g1-material-matched-legacy-311"
PROTOCOL=json.loads((ROOT/"protocol.json").read_bytes())
ARMS={"parent311": (MATERIAL,311), "adaptive315": (MATERIAL,315), "legacy315":(LEGACY,315)}
PINS=ROOT/"pins"
PINS.mkdir(exist_ok=True)
SEEDS=(PROTOCOL["primary_seed"],PROTOCOL["second_seed"])
FIXED_ENV={"G1_STAIR_SLIP_ESTIMATOR":"material-displacement-v2","G1_STAIR_MATERIAL_PHASE":"1",
           "G1_STAIR_SAFE_FINISH":"1","G1_STAIR_COMMAND_PROTOCOL":"operator-clock-v1","G1_STAIR_LANE_LAYOUT":"legacy"}
def write_json(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def pin(name, run, update):
    meta=PINS/(name+".json")
    if meta.exists():
        prior=json.loads(meta.read_text()); saved_path=Path(prior["path"])
        assert sha256(saved_path.read_bytes()).hexdigest()==prior["sha256"]
        return saved_path
    training=run/"training"
    if name=="parent311":
        candidates=[training/"trace-checkpoints"/(PROTOCOL["parent_sha256"]+".pt")]
    else:
        session=json.loads((training/"session.json").read_text())
        if session["ppo_updates"]<update: return None
        candidates=sorted((training/"rolling").glob("checkpoint-*.pt"))
        if session["ppo_updates"]>update+1:
            candidates.extend((training/"trace-checkpoints").glob("*.pt"))
    for candidate in candidates:
        blob=candidate.read_bytes()
        payload=torch.load(BytesIO(blob),map_location="cpu",weights_only=True)
        progress=payload["progress"]
        if progress["ppo_updates"]!=update: continue
        assert progress["gait_rule_id"]=="impact-free-balanced-route-slip-material-v4"
        assert progress["initialization_mode"]=="author-stair-onnx-finetune-v1"
        assert progress["checkpoint_sequence"]==update
        if name=="adaptive315":
            assert progress["optimizer_parent_sha256"]==PROTOCOL["parent_sha256"]
        else:
            assert not progress.get("optimizer_parent_sha256")
        digest=sha256(blob).hexdigest()
        if name=="parent311": assert digest==PROTOCOL["parent_sha256"]
        path=PINS/(digest+".pt")
        if not path.exists(): path.write_bytes(blob)
        assert sha256(path.read_bytes()).hexdigest()==digest
        write_json(meta,dict(path=str(path),source=str(candidate),sha256=digest,ppo_updates=update,original_run=str(run),
            model_groups=sorted({k.split(".")[0] for k in payload["mean_policy"]}),
            optimizer_steps=progress["optimizer_steps"],transitions=progress["transitions"],
            optimizer_parent_sha256=progress.get("optimizer_parent_sha256")))
        print("sealed",name,update,digest,flush=True)
        return path
    return None

def gpu_free():
    value=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    return int(value.strip())

if __name__=="__main__":
    lock=(ROOT/".pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    env={k:v for k,v in os.environ.items() if not k.startswith("G1_STAIR_")}
    env.update(FIXED_ENV)
    env["PYTHONPATH"]=str(ROOT/"source")+os.pathsep+env.get("PYTHONPATH","")
    env["OMP_NUM_THREADS"]="1"
    env["MKL_NUM_THREADS"]="1"
    env["OPENBLAS_NUM_THREADS"]="1"
    while True:
        available={name:pin(name,*config) for name,config in ARMS.items()}
        todo=[(s,n) for s in SEEDS for n in ARMS if not (ROOT/str(s)/n/"score.json").exists()]
        if not todo: break
        ready=[(s,n) for s,n in todo if available[n] and (n=="parent311" or (ROOT/str(s)/"parent311"/"score.json").exists())]
        free=gpu_free()
        state=dict(pins={n:str(p) if p else None for n,p in available.items()},todo=todo,ready=ready,
                   gpu_free_mib=free,required_free_mib=12800,status="waiting_for_capacity_or_checkpoints")
        if ready and free>=state["required_free_mib"]:
            seed,name=ready[0]
            state.update(status="frozen_physics",arm=name,seed=seed)
            write_json(ROOT/"state.json",state)
            log=ROOT/f"{name}-{seed}.log"
            with log.open("ab") as stream:
                result=subprocess.run([sys.executable,"-u",str(ROOT/"arm.py"),str(ROOT),str(seed),name,str(available[name])],
                                      cwd=ROOT/"source",env=env,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:
                state.update(status="frozen_error",returncode=result.returncode,log=str(log))
                write_json(ROOT/"state.json",state)
                raise SystemExit(result.returncode)
        else:
            write_json(ROOT/"state.json",state)
            time.sleep(25)
    write_json(ROOT/"state.json",dict(status="all_physics_sealed",seeds=SEEDS,arms=list(ARMS)))
    subprocess.run([sys.executable,"-u",str(ROOT/"audit.py"),str(ROOT)],env=env,cwd=ROOT/"source",check=True)
