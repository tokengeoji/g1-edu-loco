"""Replay the material 285 and 286 evidence checks with a controlled checkpoint mutation."""
import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def snapshot(path):
    st = path.stat()
    return dict(device=st.st_dev, inode=st.st_ino, bytes=st.st_size, mtime_ns=st.st_mtime_ns,
                ctime_ns=st.st_ctime_ns, links=st.st_nlink)


def prepare(source, directory):
    training = directory / "training"
    scores = Path("curriculum-evaluations") / "random-speed-entry-v3"
    (training / scores).mkdir(parents=True)
    shutil.copyfile(source / "manifest.json", training / "manifest.json")
    # Use the incident's session so 286 is expected in both scenarios.
    session = json.loads((source.parent / "health-incidents/fc94e58331181302d569/attempt-1.json").read_bytes())["session"]
    (training / "session.json").write_text(json.dumps(session))
    index = {}
    for update in (285, 286):
        original_score, = (source / scores).glob(f"{update:08d}-*.json")
        panel = json.loads(original_score.read_bytes())
        checkpoint_digest = panel["checkpoint_sha256"]
        raw = panel["raw"]
        source_receipt = source / "partial-traces" / raw["receipt_path"]
        assert digest(source_receipt) == raw["receipt_sha256"]
        record = json.loads(source_receipt.read_bytes())
        src_ckpt = Path(record["checkpoint_path"])
        dst_ckpt = training / "trace-checkpoints" / (checkpoint_digest + ".pt")
        dst_ckpt.parent.mkdir(exist_ok=True)
        shutil.copyfile(src_ckpt, dst_ckpt)
        assert not dst_ckpt.samefile(src_ckpt) and digest(dst_ckpt) == checkpoint_digest
        record["checkpoint_path"] = str(dst_ckpt)
        payload = json.dumps(record, separators=(",", ":")).encode()
        receipt_digest = sha256(payload).hexdigest()
        relative = Path("all-rollouts") / receipt_digest / "receipt.json"
        receipt = training / "partial-traces" / relative
        receipt.parent.mkdir(parents=True)
        receipt.write_bytes(payload)
        data = record["dataset"]["path"]
        shutil.copyfile(source_receipt.parent / data, receipt.parent / data)
        assert not (receipt.parent / data).samefile(source_receipt.parent / data)
        assert digest(receipt.parent / data) == raw["dataset_sha256"]
        raw.update(receipt_path=str(relative), receipt_sha256=receipt_digest)
        dest = training / scores / original_score.name
        dest.write_text(json.dumps(panel, separators=(",", ":")))
        index[update] = dict(original_score=str(original_score), original_receipt=str(source_receipt),
                             original_score_sha256=digest(original_score), original_receipt_sha256=digest(source_receipt),
                             checkpoint_sha256=checkpoint_digest, dataset_sha256=raw["dataset_sha256"],
                             copy_score=str(dest), copy_receipt_sha256=receipt_digest, copy_checkpoint=str(dst_ckpt))
    return training, session, index


def exercise(module_path, training, session, entry, change):
    spec = importlib.util.spec_from_file_location("curriculum_replay", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checkpoint = Path(entry["copy_checkpoint"])
    assert digest(checkpoint) == entry["checkpoint_sha256"]
    initial = snapshot(checkpoint)
    traced = {}
    original_open = Path.open

    def flip_byte():
        with original_open(checkpoint, "r+b") as stream:
            stream.seek(1024)
            value = stream.read(1)[0]
            stream.seek(1024)
            stream.write(bytes([value ^ 1]))
            stream.flush()
            os.fsync(stream.fileno())
        os.utime(checkpoint, ns=(checkpoint.stat().st_atime_ns, initial["mtime_ns"]))

    @contextmanager
    def instrumented_reader(stream):
        with stream:
            yield stream
            finished = stream.tell() == initial["bytes"]
        if not finished or traced:
            return
        traced["before"] = snapshot(checkpoint)
        if change == "link_unlink":
            link = checkpoint.with_suffix(".test-link")
            link.hardlink_to(checkpoint)
            traced["linked"] = snapshot(checkpoint)
            link.unlink()
        else:
            flip_byte()
        traced["after"] = snapshot(checkpoint)

    def open_file(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        if path == checkpoint and stream.mode == "rb" and not traced:
            return instrumented_reader(stream)
        return stream

    def summarize(state):
        result = {k: state[k] for k in ("status", "update", "expected_update", "score") if k in state}
        if "error" in state:
            result["error"] = state["error"].replace(str(training), "<private-copy>")
        return result

    with patch.object(Path, "open", open_file):
        first, alert = module.curriculum_progress(training, session, {})
    assert traced and not alert
    after = digest(checkpoint)
    assert traced["before"]["ctime_ns"] != traced["after"]["ctime_ns"]
    assert all(traced["before"][k] == traced["after"][k] for k in ("device","inode","bytes","mtime_ns","links"))
    assert (after == entry["checkpoint_sha256"]) == (change == "link_unlink")
    second, alert = module.curriculum_progress(training, session, first)
    assert not alert
    if change == "flip_byte_restore_mtime":
        flip_byte()
        assert digest(checkpoint) == entry["checkpoint_sha256"]
    return dict(action=change, checkpoint_before_sha256=entry["checkpoint_sha256"], checkpoint_after_sha256=after,
                stat=traced, first_poll=summarize(first), next_poll=summarize(second))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_training", type=Path)
    parser.add_argument("new_directory", type=Path)
    parser.add_argument("module", type=Path)
    parser.add_argument("version", choices=("before","after"))
    args = parser.parse_args()
    args.new_directory.mkdir(parents=True, exist_ok=False)
    training, session, index = prepare(args.source_training.resolve(), args.new_directory.resolve())
    late = Path(index[286]["copy_score"])
    pending = late.with_suffix(".unpublished")
    late.rename(pending)
    results = []
    for update, expected in ((285, "awaiting_panel"), (286, "verified")):
        if update == 286:
            pending.rename(late)
        for mode in ("link_unlink", "flip_byte_restore_mtime"):
            result = exercise(args.module, training, session, index[update], mode)
            result["update_examined"] = update
            result["published_panels"] = [285] if update == 285 else [285,286]
            status = result["first_poll"]["status"]
            if mode == "link_unlink":
                assert status == ("invalid_evaluation_evidence" if args.version == "before" else expected), result
                assert result["next_poll"]["status"] == expected
            else:
                assert status == result["next_poll"]["status"] == "invalid_evaluation_evidence", result
            results.append(result)
    report = dict(verifier=str(args.module.resolve()), verifier_sha256=digest(args.module),
                  version=args.version, source=str(args.source_training.resolve()), cases=results, panels=index)
    (args.new_directory / "results.json").write_text(json.dumps(report, indent=2)+"\n")
    for case in results:
        print(case["update_examined"], case["action"], case["first_poll"], case["next_poll"])


if __name__ == "__main__":
    os.environ.update(G1_STAIR_SAFE_FINISH="1", G1_STAIR_COMMAND_PROTOCOL="operator-clock-v1",
                      G1_STAIR_MATERIAL_PHASE="1", G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2")
    main()
