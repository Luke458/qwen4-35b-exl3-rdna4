#!/usr/bin/env python3
"""Replace an EXL3 checkpoint's MTP head (every ``mtp.*`` tensor) with the one in another safetensors file.

    splice_mtp_head.py <model_dir> <mtp.safetensors> <out_dir>

Qwen updated Qwen4-35B-A3B's MTP module on 2026-12-07 (main weights unchanged). The Mia-AiLab 16 GB quant
carries the earlier head; turboderp's EXL3 repo ships the updated one as a separate file. This writes
<out_dir> with:
  - every file of <model_dir> that holds no MTP tensor, reflinked where the filesystem allows (else copied);
  - the shards that held MTP tensors, rewritten without them (other tensors byte-identical, checked);
  - the head file as mtp-head.safetensors, and model.safetensors.index.json pointing the mtp.* names at it;
  - MTP_HEAD.txt recording the sources (sha256).
Plain byte copies: no torch, no tensor is decoded. The exl3rocm plugin takes the codebook per module, so a
mul1 head loads into an mcg model.
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys

HEAD_NAME = "mtp-head.safetensors"


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return h, 8 + n


def sha256(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            d.update(chunk)
    return d.hexdigest()


def copy_file(src, dst):
    if subprocess.run(["cp", "--reflink=auto", src, dst]).returncode != 0:
        shutil.copy2(src, dst)


def rewrite_without_mtp(src, dst):
    """Copy safetensors `src` to `dst` minus the mtp.* tensors; returns (kept, dropped)."""
    h, start = header(src)
    meta = h.pop("__metadata__", None)
    keep = sorted((k for k in h if not k.startswith("mtp.")), key=lambda k: h[k]["data_offsets"][0])
    out, off = {}, 0
    for k in keep:
        a, b = h[k]["data_offsets"]
        out[k] = {"dtype": h[k]["dtype"], "shape": h[k]["shape"], "data_offsets": [off, off + b - a]}
        off += b - a
    if meta is not None:
        out["__metadata__"] = meta
    hb = json.dumps(out, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(struct.pack("<Q", len(hb)))
        fo.write(hb)
        for k in keep:
            a, b = h[k]["data_offsets"]
            fi.seek(start + a)
            n = b - a
            while n:
                chunk = fi.read(min(n, 1 << 26))
                fo.write(chunk)
                n -= len(chunk)
    # verify: every kept tensor byte-identical
    h2, start2 = header(dst)
    with open(src, "rb") as fa, open(dst, "rb") as fb:
        for k in keep:
            a, b = h[k]["data_offsets"]
            c, d = h2[k]["data_offsets"]
            fa.seek(start + a)
            fb.seek(start2 + c)
            assert fa.read(b - a) == fb.read(d - c), f"{dst}: {k} differs after rewrite"
    return len(keep), len(h) - len(keep)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    src, head, dst = sys.argv[1:]
    if os.path.exists(dst):
        sys.exit(f"{dst} exists")
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    mtp_shards = sorted({v for k, v in wm.items() if k.startswith("mtp.")})
    hh, _ = header(head)
    hh.pop("__metadata__", None)
    if not hh or not all(k.startswith("mtp.") for k in hh):
        sys.exit(f"{head}: expected only mtp.* tensors")
    os.makedirs(dst)
    subprocess.run(["chattr", "+m", dst], stderr=subprocess.DEVNULL)  # btrfs: no compression (load speed)
    for name in sorted(os.listdir(src)):
        s = os.path.join(src, name)
        if name.startswith(".") or name == "model.safetensors.index.json" or name in mtp_shards:
            continue
        if os.path.isdir(s):
            shutil.copytree(s, os.path.join(dst, name))
        else:
            copy_file(s, os.path.join(dst, name))
    for shard in mtp_shards:
        kept, dropped = rewrite_without_mtp(os.path.join(src, shard), os.path.join(dst, shard))
        print(f"{shard}: kept {kept}, dropped {dropped} mtp tensors")
    copy_file(head, os.path.join(dst, HEAD_NAME))
    wm = {k: v for k, v in wm.items() if not k.startswith("mtp.")}
    wm.update({k: HEAD_NAME for k in hh})
    idx["weight_map"] = dict(sorted(wm.items()))
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump(idx, f, indent=2)
    with open(os.path.join(dst, "MTP_HEAD.txt"), "w") as f:
        f.write(f"MTP head replaced by vllm_plugin/tools/splice_mtp_head.py\n"
                f"model: {os.path.abspath(src)}\n"
                f"head: {os.path.abspath(head)} sha256 {sha256(head)} ({len(hh)} tensors)\n")
    print(f"{dst}: {len(wm)} tensors, {len(hh)} from {HEAD_NAME}")


if __name__ == "__main__":
    main()
