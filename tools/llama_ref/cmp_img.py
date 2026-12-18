# Compare image embeddings: nemo_run NEMO_DUMP_IMG dump vs tools/llama_ref/mtmd_ref output.
# usage: python3 cmp_img.py OURS.bin REF.bin W_TOK H_TOK
import sys, struct, numpy as np
def load(p):
    b = open(p, 'rb').read(); n, d = struct.unpack('ii', b[:8])
    return np.frombuffer(b[8:], dtype=np.float32).reshape(n, d)
ours, ref = load(sys.argv[1]), load(sys.argv[2]); w, h = int(sys.argv[3]), int(sys.argv[4])
assert ours.shape[0] == w * h, ours.shape
if ref.shape[0] == h * (w + 1) - 1:
    idx = [r * (w + 1) + c for r in range(h) for c in range(w)]
    ref = ref[idx]
assert ref.shape == ours.shape, (ref.shape, ours.shape)
d = ours.astype(np.float64) - ref
rel = np.linalg.norm(d, axis=1) / np.linalg.norm(ref, axis=1)
cos = (ours * ref).sum(1) / np.linalg.norm(ours, axis=1) / np.linalg.norm(ref, axis=1)
print(f"tokens {w}x{h}: rel L2 overall {np.linalg.norm(d)/np.linalg.norm(ref):.3e}, per-token median {np.median(rel):.3e} max {rel.max():.3e}; cosine min {cos.min():.6f} mean {cos.mean():.6f}")
bad = rel > 0.15
grid = bad.reshape(h, w)
print("bad tokens:", int(bad.sum()))
for r in range(h):
    print(''.join('#' if grid[r, c] else '.' for c in range(w)), ' '.join(f"{x:.2f}" for x in rel.reshape(h, w)[r][:6]))
on = np.linalg.norm(ours, axis=1); rn = np.linalg.norm(ref, axis=1)
i = int(rel.argmax()); print("worst token", i, divmod(i, w), "norm ours", on[i], "ref", rn[i], "median norms", np.median(on), np.median(rn))
