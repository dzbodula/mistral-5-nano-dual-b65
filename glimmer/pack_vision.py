#!/usr/bin/env python3
"""Meta's own BF16 vision weights under the names B-Line's vision loader uses; every tensor is checked against the published 8-bit pack.

    python3 pack_vision.py model-00012-of-00012.safetensors VISION_Q8_FOLDER MODELS/vision-full

The first file is the shard of meta-models/Muse-Glimmer-1.5-30B that holds the vision tower (5.3 GB), the second the 8-bit vision pack that B-Line publishes.
"""
import json, struct, pathlib, sys, numpy as np
if len(sys.argv) != 4: sys.exit(__doc__)
src, small, out = map(pathlib.Path, sys.argv[1:]); ref = small / "muse_vision_q8g128.safetensors"; out.mkdir(parents=True, exist_ok=True)
def header(p):
    with open(p, "rb") as f: n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); h.pop("__metadata__", None); return h, 8 + n
hs, bs = header(src); hr, br = header(ref); ms = np.memmap(src, np.uint8, "r"); mr = np.memmap(ref, np.uint8, "r")
raw = lambda m, h, b, k: m[b + h[k]["data_offsets"][0]: b + h[k]["data_offsets"][1]]
f32 = lambda u16: (np.frombuffer(np.ascontiguousarray(u16).tobytes(), np.uint16).astype(np.uint32) << 16).view(np.float32)
P = "model.vision_tower."; T = {}
def src_of(name):
    if name.startswith("layers."):
        _, l, rest = name.split(".", 2); p = f"{P}layers.{l}."
        if rest.startswith("attn.qkv."): return [p + f"attn.{x}_proj." + rest.split(".")[-1] for x in "qkv"]
        return [p + rest]
    return {"patch_embedding.weight": [P + "patch_embedder.patch_embedding.weight"], "position_embedding_table.weight": [P + "patch_embedder.position_embedding_table.weight"],
            "adapter.fc1.weight": ["model.vision_adapter.fc1.weight"], "adapter.fc2.weight": ["model.vision_adapter.fc2.weight"], "projection.weight": ["model.vision_projection.weight"]}.get(name, [P + name])
head, blobs, off, worst, exact = {}, [], 0, 0.0, 0
for k, v in hr.items():
    if k.endswith(".scale"): continue
    ks = src_of(k); assert all(hs[x]["dtype"] == "BF16" for x in ks), (k, [hs[x]["dtype"] for x in ks]); u = b"".join(raw(ms, hs, bs, x).tobytes() for x in ks)
    if v["dtype"] == "I8":
        q = np.frombuffer(raw(mr, hr, br, k).tobytes(), np.int8).reshape(-1, 128).astype(np.float32) * np.frombuffer(raw(mr, hr, br, k[:-6] + "scale").tobytes(), np.float32).reshape(-1, 1)
        a = f32(np.frombuffer(u, np.uint16)).reshape(-1, 128); e = float(np.sqrt(((a - q) ** 2).sum() / (a ** 2).sum())); worst = max(worst, e); dt, data = "BF16", u
    else:
        data = f32(np.frombuffer(u, np.uint16)).tobytes() if v["dtype"] == "F32" else u; dt = v["dtype"]; assert data == raw(mr, hr, br, k).tobytes(), f"{k} differs from the published pack"; exact += 1
    head[k] = {"dtype": dt, "shape": v["shape"], "data_offsets": [off, off + len(data)]}; off += len(data); blobs.append(data)
j = json.dumps(head).encode(); j += b" " * (-len(j) % 8)
with open(out / "muse_vision_bf16.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(j)) + j)
    for b in blobs: f.write(b)
(out / "vision_config.json").write_bytes((small / "vision_config.json").read_bytes())
print(f"VISION PACK DONE: {len(head)} tensors, {off/1e9:.2f} GB; {exact} identical to the published pack, the 8-bit ones differ from the originals by at most {100*worst:.2f} %")
