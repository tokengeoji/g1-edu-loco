# Author: Codex (IIC)
"""Export a separate mean policy and compare its ONNX inference to recorded reset/success/failure tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path, help="new directory for derived graph and evidence")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    student = StairMeanPolicy(args.model).eval()
    torch.set_num_threads(1)
    file = args.output / "stair_mean.onnx"
    inputs = (torch.zeros(1,768), torch.zeros(1,8,18,32))
    with torch.no_grad():
        torch.onnx.export(student, inputs, file, opset_version=17, input_names=["body_history", "depth_history"],
                          output_names=["raw_action"], dynamic_axes={k:{0:"batch"} for k in
                                                                    ("body_history","depth_history","raw_action")})
    # The LAB runner has two inference boundaries, so retain the matching split ABI too.
    split_sha = {}
    for name, module, sample in (("0-depth_encoder.onnx", student.encoder, inputs[1]),
                                 ("actor.onnx", student.actor, torch.zeros(1,896))):
        output = args.output / name
        with torch.no_grad():
            torch.onnx.export(module, sample, output, opset_version=17,
                              input_names=["input"], output_names=["output"])
        onnx.checker.check_model(str(output))
        split_sha[name] = hashlib.sha256(output.read_bytes()).hexdigest()
    onnx.checker.check_model(str(file))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])
    ports = {p.name: p.shape for p in session.get_inputs()}
    if ports != {"body_history":["batch",768], "depth_history":["batch",8,18,32]}:
        raise ValueError(f"Unexpected exported actor input {ports}")
    actual = []
    for name in ("M0-stairs05-v050-r1", "M0-stairs15-v050-r1"):
        with np.load(args.matrix / "M0" / name / "policy_steps.npz") as trace:
            body, images, targets = trace["body_history"], trace["encoder_input"], trace["action"]
            batch = session.run(None, {"body_history":body, "depth_history":images})[0]
            singles = np.concatenate([session.run(None, {"body_history":b[None], "depth_history":d[None]})[0]
                                      for b,d in zip(body,images)])
            for output in (batch, singles):
                if output.shape != targets.shape or not np.isfinite(output).all():
                    raise ValueError("Export yielded invalid tensor")
            actual.append(dict(run_id=name, policy_calls=len(batch), reset_s=float(trace["time_s"][0]),
                               batch_error=float(np.abs(batch-targets).max()),
                               single_error=float(np.abs(singles-targets).max())))
    passed = all(r["batch_error"] <= 1e-5 and r["single_error"] <= 1e-5 for r in actual)
    result = dict(status="PASS" if passed else "FAIL", torch=str(torch.__version__), ort=ort.__version__,
                  opset=17, split_graph_sha256=split_sha, input_shapes=ports, output_shape=session.get_outputs()[0].shape,
                  provider=session.get_providers(), file=file.name, bytes=file.stat().st_size,
                  sha256=hashlib.sha256(file.read_bytes()).hexdigest(), abs_tol=1e-5, trials=actual)
    (args.output / "export.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
