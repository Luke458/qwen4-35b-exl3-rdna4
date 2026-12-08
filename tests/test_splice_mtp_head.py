"""vllm_plugin/tools/splice_mtp_head.py on tiny synthetic checkpoints (CPU, no torch)."""
import json
import os
import struct
import subprocess
import sys

TOOL = os.path.join(os.path.dirname(__file__), "..", "vllm_plugin", "tools", "splice_mtp_head.py")


def write_st(path, tensors):
    """tensors: {name: bytes}; stored as U8 vectors."""
    hdr, off = {}, 0
    for k, v in tensors.items():
        hdr[k] = {"dtype": "U8", "shape": [len(v)], "data_offsets": [off, off + len(v)]}
        off += len(v)
    hb = json.dumps(hdr).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + b"".join(tensors.values()))


def read_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        data = f.read()
    h.pop("__metadata__", None)
    return {k: data[v["data_offsets"][0]:v["data_offsets"][1]] for k, v in h.items()}


def test_splice(tmp_path):
    src, out = tmp_path / "model", tmp_path / "out"
    src.mkdir()
    a = {"model.layers.0.w": b"\x01" * 7, "mtp.fc.trellis": b"\x02" * 5}
    b = {"mtp.layers.0.mlp.w": b"\x03" * 3, "lm_head.w": b"\x04" * 9, "mtp.norm": b"\x05" * 2}
    c = {"model.layers.1.w": b"\x06" * 4}
    for name, t in (("s1.safetensors", a), ("s2.safetensors", b), ("s3.safetensors", c)):
        write_st(src / name, t)
    wm = {k: n for n, t in (("s1.safetensors", a), ("s2.safetensors", b), ("s3.safetensors", c)) for k in t}
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (src / "config.json").write_text("{}")
    head = {"mtp.fc.trellis": b"\x07" * 6, "mtp.fc.mul1": b"\x08" * 4, "mtp.norm": b"\x09" * 2}
    write_st(tmp_path / "head.safetensors", head)

    r = subprocess.run([sys.executable, TOOL, str(src), str(tmp_path / "head.safetensors"), str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert read_st(out / "s1.safetensors") == {"model.layers.0.w": a["model.layers.0.w"]}
    assert read_st(out / "s2.safetensors") == {"lm_head.w": b["lm_head.w"]}
    assert read_st(out / "s3.safetensors") == c
    assert read_st(out / "mtp-head.safetensors") == head
    wm2 = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert {k for k, v in wm2.items() if v == "mtp-head.safetensors"} == set(head)
    assert not any(k.startswith("mtp.") and v != "mtp-head.safetensors" for k, v in wm2.items())
    assert wm2["model.layers.1.w"] == "s3.safetensors"
    assert (out / "config.json").exists() and (out / "MTP_HEAD.txt").exists()


def test_rejects_non_mtp_head(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    write_st(src / "s1.safetensors", {"mtp.x": b"\x01"})
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"mtp.x": "s1.safetensors"}}))
    write_st(tmp_path / "bad.safetensors", {"model.layers.0.w": b"\x01"})
    r = subprocess.run([sys.executable, TOOL, str(src), str(tmp_path / "bad.safetensors"), str(tmp_path / "out")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "only mtp" in r.stderr
