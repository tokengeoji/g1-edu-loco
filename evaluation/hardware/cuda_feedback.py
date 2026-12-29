# Author: Codex (IIC)
"""Fuse only the pinned batch-one F200 graph. Compile in a private temporary directory."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import weakref

import numpy as np


def expression(data):
    # This is a lowering for ONE exact graph, not a general ONNX parser.
    # No names, attributes or strings from the model become C++ identifiers.
    if hashlib.sha256(data).hexdigest() != "0a62c1a38a32abe7eefb167cd937abcc41a1a012cfd8b3e85b826b8872c35241":
        raise ValueError("F200 CUDA 그래프 해시 불일치")
    import onnx

    def constants(tensor):
        return [repr(x) for x in onnx.numpy_helper.to_array(tensor).reshape(-1).tolist()]

    graph = onnx.load_model_from_string(data).graph
    values = {t.name: constants(t) for t in graph.initializer}
    for name, count in (("mean", 29), ("joint", 29), ("context", 4)):
        values[name] = [f"{name}[{i}]" for i in range(count)]
    ops = dict(Add="({}+{})", Sub="({}-({}))", Mul="({}*{})", Div="({}/{})",
               Neg="(-({}))", Abs="fabs({})", Sign="(({0}>0)-({0}<0))",
               Greater="({}>{})", Where="({}?{}:{})", Max="fmax({},{})",
               Min="fmin({},{})", Clip="fmin(fmax({},{}),{})")
    # ORT 1.16 removes the 22 adjacent double -> float -> double pairs.
    # Keeping the intermediate rounding changes the recurrent action history.
    producers = {key: node for node in graph.node for key in node.output}
    skip = {n.input[0] for n in graph.node if n.op_type == "Cast"
            and producers[n.input[0]].op_type == "Cast"}
    lines = []
    for node in graph.node:
        args = [values[key] for key in node.input]
        op = node.op_type
        if op == "Constant":
            result = constants(node.attribute[0].t)
        elif op in ("Identity", "Squeeze", "Unsqueeze") or node.output[0] in skip:
            result = args[0]
        elif op == "Split":
            # Both splits are into individual columns of a single row.
            if len(args[0]) != len(node.output) or set(args[1]) != {"1"}:
                raise ValueError("F200 분할 오류")
            for key, value in zip(node.output, args[0]):
                values[key] = [value]
            continue
        elif op == "Gather":
            result = [args[0][int(args[1][0])]]
        elif op == "Concat":
            result = [x for arg in args for x in arg]
        else:
            if op == "Cast":
                template = {1: "float({})", 11: "double({})"}[node.attribute[0].i]
            else:
                template = ops[op]
            width = max(map(len, args))
            if any(len(a) not in (1, width) for a in args):
                raise ValueError("F200 브로드캐스트 오류")
            result = []
            for i in range(width):
                expr = template.format(*(a[0] if len(a) == 1 else a[i] for a in args))
                name = f"v{len(lines)}"
                lines.append(f"const auto {name} = {expr};")
                result.append(name)
        values[node.output[0]] = result
    if len(values["action"]) != 29:
        raise ValueError("F200 출력 크기 오류")
    lines.extend(f"action[{i}] = {x};" for i, x in enumerate(values["action"]))
    return "\n".join(lines)


def compile_graph(data):
    code = expression(data)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"expression.inc").write_text(code)
        (root/"kernel.cu").write_bytes(Path(__file__).with_name("feedback.cu").read_bytes())
        try:
            subprocess.run(["/usr/local/cuda-11.4/bin/nvcc", "-arch=sm_87", "--fmad=false",
                            "-O3", "--std=c++14", "--cudart=static", "-Xcompiler=-fPIC",
                            "--shared", "kernel.cu", "-o", "feedback.so"],
                           cwd=tmp, check=True, capture_output=True, timeout=15,
                           env=dict(os.environ, TMPDIR=tmp))
        except subprocess.SubprocessError as error:
            raise RuntimeError("F200 CUDA 컴파일 실패") from error
        return ct.CDLL(str(root/"feedback.so"))


class CudaFeedback:
    def __init__(self, data, reference):
        lib = self.lib = compile_graph(data)
        lib.allocate.argtypes = [ct.POINTER(ct.c_void_p)]
        lib.allocate.restype = ct.c_char_p
        lib.feedback.argtypes = [ct.c_void_p]*5
        lib.feedback.restype = ct.c_char_p
        lib.release.argtypes = [ct.c_void_p]
        lib.release.restype = None
        self.buf = ct.c_void_p()
        error = lib.allocate(ct.byref(self.buf))
        if error:
            raise RuntimeError(error.decode())
        weakref.finalize(self, lib.release, self.buf)
        rng = np.random.default_rng(927)
        for speed, initial in ((0., .5), (.5, .52), (.5, .8)):
            inputs = dict(mean=rng.normal(size=(1, 29)).astype(np.float32),
                          joint=rng.uniform(-1., 1., (1, 29)),
                          context=np.array([[.48, initial, speed, .2]]))
            actual = self.run(None, inputs)[0]
            if not np.isfinite(actual).all() or not np.array_equal(actual, reference.run(None, inputs)[0]):
                raise RuntimeError("F200 CUDA 융합 연산과 원본 결과 불일치")

    def run(self, _, inputs):
        arrays = [inputs[k] for k in ("mean", "joint", "context")]
        for a, size, dtype in zip(arrays, (29, 29, 4), (np.float32, np.float64, np.float64)):
            if a.dtype != dtype or a.shape != (1, size) or not a.flags.c_contiguous:
                raise ValueError("F200 입력 형식 오류")
        out = np.empty((1, 29), dtype=np.float32)
        error = self.lib.feedback(self.buf, *(a.ctypes.data for a in arrays), out.ctypes.data)
        if error:
            raise RuntimeError(error.decode())
        return [out]
