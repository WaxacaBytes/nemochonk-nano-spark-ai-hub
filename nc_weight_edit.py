#!/usr/bin/env python3
"""Apply a published low-rank weight edit of NemoChonk Nano for nemochonk-engine.

usage: nc_weight_edit.py MODEL_DIR EDIT_FILE OUT_DIR

Refusal-direction edits of Mistral 5 Nano (OpenUncensored's
`abliteration_edit.safetensors`) change only the dense residual writers of
some decoder blocks: W' = W - B diag(s) B^T W, with an orthonormal basis
B (3072 x r) and strengths s (r) per block, stored as `B.<block>` and
`s.<block>`. Block b is the b-th `layers.N.attention.wo` of the checkpoint.
The experts are not touched, so the stock checkpoint plus that small file is
the edited model.

OUT_DIR gets a link to every file of MODEL_DIR plus `0-weight-edit.safetensors`
holding the edited writers (~1 GB). nemochonk-engine reads the *.safetensors of
its model folder in name order and keeps the first copy of each tensor name,
so the edited copies (sorted first) are the ones it loads. Point MODEL_DIR of
the engine at OUT_DIR.

Writers with an MXFP8 block scale (`qscale_weight`, one float per 32 inputs)
keep it, except where an edited value would pass the FP8 maximum: there the
scale is doubled instead of clipping, as the edit's authors did. The math is
the same as the Spark AI Hub's vLLM build (vllm-nemochonk-spark-ai-hub,
patches/weight_edit.diff), in float32.
"""

import json
import os
import re
import shutil
import struct
import sys
import time

import numpy as np

FP8_MAX = 448.0
OUT_NAME = "0-weight-edit.safetensors"
WRITER = re.compile(
    r"^layers\.(\d+)\.(attention\.wo|shared_experts\.w2|routed_expert_up_proj|ffn\.ffn\.w2)\.weight$"
)
DTYPES = {"BF16": np.uint16, "F32": np.float32}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read_tensor(path, header, start, name):
    info = header[name]
    a, b = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(start + a)
        buf = f.read(b - a)
    return np.frombuffer(buf, dtype=DTYPES[info["dtype"]]).reshape(info["shape"])


def bf16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    # round to nearest, ties to even (what torch's .to(torch.bfloat16) does)
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def write_safetensors(path, tensors):
    header, offset = {}, 0
    for name, (dtype, arr) in tensors.items():
        n = arr.nbytes
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for _, arr in tensors.values():
            f.write(np.ascontiguousarray(arr).tobytes())


def main(model_dir, edit_path, out_dir):
    t0 = time.time()
    with open(os.path.join(model_dir, "consolidated.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    attn = sorted(
        {int(k.split(".")[1]) for k in weight_map if re.fullmatch(r"layers\.\d+\.attention\.wo\.weight", k)}
    )
    eh, es = read_header(edit_path)
    blocks = sorted(int(k[2:]) for k in eh if k.startswith("B."))
    by_layer = {
        attn[b]: (
            read_tensor(edit_path, eh, es, f"B.{b}").astype(np.float32),
            read_tensor(edit_path, eh, es, f"s.{b}").astype(np.float32),
        )
        for b in blocks
    }
    headers = {}

    def load(name):
        shard = os.path.join(model_dir, weight_map[name])
        if shard not in headers:
            headers[shard] = read_header(shard)
        h, start = headers[shard]
        return read_tensor(shard, h, start, name)

    out, edited, doubled = {}, 0, 0
    for name in sorted(weight_map):
        m = WRITER.match(name)
        if not m or int(m.group(1)) not in by_layer:
            continue
        b, s = by_layer[int(m.group(1))]
        w = bf16_to_f32(load(name))
        we = w - b @ (s[:, None] * (b.T @ w))
        out[name] = ("BF16", f32_to_bf16(we))
        edited += 1
        qname = name[: -len(".weight")] + ".qscale_weight"
        if qname in weight_map:
            q0 = load(qname).astype(np.float32)
            q = q0.copy()
            peak = np.abs(we).reshape(we.shape[0], q.shape[1], -1).max(-1)
            for _ in range(8):
                over = peak > FP8_MAX * q
                if not over.any():
                    break
                q = np.where(over, q * 2, q)
            doubled += int((q != q0).sum())
            out[qname] = ("F32", q)

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    for entry in sorted(os.listdir(model_dir)):
        os.symlink(os.path.join(model_dir, entry), os.path.join(out_dir, entry))
    write_safetensors(os.path.join(out_dir, OUT_NAME), out)
    size = os.path.getsize(os.path.join(out_dir, OUT_NAME)) / 2**30
    print(
        f"[weight-edit] edited {edited} residual writers in {len(blocks)} blocks "
        f"({blocks[0]}-{blocks[-1]}) from {edit_path}; {doubled} FP8 block scales doubled; "
        f"{OUT_NAME} {size:.2f} GiB in {out_dir} ({time.time() - t0:.0f} s)",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
