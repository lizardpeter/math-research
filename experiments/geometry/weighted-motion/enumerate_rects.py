"""Enumerate all clipped 8x8 rectangle pairs, plus thresholds and bit planes."""
from itertools import product
import numpy as np

if not __debug__:
    raise ValueError("do not turn off assertions")

w = np.array([1, 2, 3, 4, 4, 3, 2, 1])
intervals = [(a, b) for a in range(9) for b in range(a, 9)]
rects = np.array([(a, b, c, d) for (a, b), (c, d) in product(intervals, repeat=2)])
x, y = np.meshgrid(np.arange(8), np.arange(8))
tap = np.outer(w, w).ravel()
def prefix(n):
    side = np.minimum(n, 8-n)
    t = (side*(side+1))//2
    return np.where(n <= 4, t, 20-t)
def counted(a,b,c,d):
    return np.maximum(0, prefix(b)-prefix(a))*np.maximum(0, prefix(d)-prefix(c))
a,b,c,d = rects.T
all_masks = ((x.ravel() >= a[:,None]) & (x.ravel() < b[:,None]) &
             (y.ravel() >= c[:,None]) & (y.ravel() < d[:,None])).astype(np.int32)
weights = counted(a,b,c,d)
assert np.array_equal(weights,all_masks @ tap)
for start in range(0,len(a),64):
    i,j,k,l = [z[start:start+64,None] for z in (a,b,c,d)]
    overlap = counted(np.maximum(a,i),np.minimum(b,j),np.maximum(c,k),np.minimum(d,l))
    mask = all_masks[start:start+64]
    independent = (mask*tap) @ all_masks.T
    assert np.array_equal(overlap,independent)
    deep = weights[None,:]
    shallow = weights[start:start+64,None]-overlap
    clear = 400-deep-shallow
    assert np.all(shallow >= 0) and np.all(clear >= 0)
    assert np.array_equal(clear, ((1-mask)*tap) @ (1-all_masks).T)
print(len(a), 'clipped half-open rectangles with empty intervals,',len(a)**2,'ordered pairs passed')

# Recover all five shader masks from per-tap weights.
planes = [(0x00a500a5, 0xa500a500), (0x00c3a566, 0x66a5c300), (0xa55a6618, 0x18665aa5),
          (0x663c1800, 0x00183c66), (0x18000000, 0x00000018)]
for bit, pair in enumerate(planes):
    for j in range(2):
        assert pair[j] == sum(((int(tap[j*32+k]) >> bit) & 1) << k for k in range(32))
for i, (left, right, top, bottom) in enumerate(rects.tolist()):
    column = ((1 << right)-(1 << left))*0x01010101
    def rows(y):
        return (0xffffffff << (8*min(max(y, 0), 4))) & 0xffffffff
    mask = [column & (rows(top-j) ^ rows(bottom-j)) for j in (0, 4)]
    assert (mask[0] | (mask[1] << 32)) == sum(int(v) << k for k, v in enumerate(all_masks[i]))
    got = sum((m & p).bit_count() << b for b, plane in enumerate(planes) for m, p in zip(mask, plane))
    assert got == weights[i]
for edge in range(-256, 257):
    assert min(8, max(0, (edge+3) >> 3)) == sum(x < edge for x in range(4, 64, 8))

# Nonempty classes with positive weights. Test every interval across the
# three discontinuities plus both neighbors, using exact endpoint counts.
for active in range(1, 8):
    weights = [w if active & (1 << i) else 0 for i, w in enumerate((43, 135, 222))]
    for low in range(-2, 339):
        for high in range(low, 339):
            if any(w and low < t <= high for w, t in zip(weights, (0, 168, 336))):
                continue
            assert sum(w for w, t in zip(weights, (0, 168, 336)) if low >= t) == sum(
                w for w, t in zip(weights, (0, 168, 336)) if high >= t)
print("All rectangle bitsets, tap planes, center ties and interval tests passed.")
