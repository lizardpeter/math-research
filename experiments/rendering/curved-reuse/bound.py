"""Independent double-precision tests for bilinear diffuse reuse on nonplanar surfaces."""
import numpy as np

AREA = .4
HALF = np.array([.5, .2, 0.])
LIGHTS = np.array([[-1.3, -.5, 3.8], [.9, .4, 4.2], [-.1, .6, 3.2], [.4, -.6, 4.5]])
RGB = np.array([[1., .2, .1], [.1, .75, 1.], [.25, 1., .4], [.8, .2, .7]])
SIGNS = np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])
CORNERS = [0, 3, 12, 15]


def field(points, normals):
    # Unsaturated vector sum. Only used when all corners of every light
    # are strictly above every evaluated normal's horizon.
    total = np.zeros((*points.shape[:-1], 3, 3))
    for light, color in zip(LIGHTS, RGB):
        r = (light + SIGNS*HALF) - points[..., None, :]
        if np.min((r * normals[..., None, :]).sum(axis=-1)) <= 0:
            raise ValueError("requires horizon clipping")
        prev = np.roll(r, 1, axis=-2)
        cross = np.cross(prev, r)
        length = np.linalg.norm(cross, axis=-1)
        theta = np.arctan2(length, (r*prev).sum(axis=-1))
        e = (.5*cross*(theta/length)[..., None]).sum(axis=-2)
        total += color[:, None]*e[..., None, :]
    return total


def check(kind, count=512):
    rng = np.random.default_rng(5512)
    y, x = np.indices((4, 4)).reshape(2, -1)/3
    weights = np.stack([(1-x)*(1-y), x*(1-y), (1-x)*y, x*y], axis=-1)
    weights /= weights.sum(axis=1, keepdims=True)
    pitch = 3/320
    px = rng.uniform(-2, 2, (count, 1))+x*pitch
    py = rng.uniform(-1, 1, (count, 1))+y*pitch
    z = .24+.22*np.sin(1.1*px-2.2*py)
    if kind == "slope":
        z = .6+.19*px+.1*py
    if kind == "ripples":
        z += .045*np.cos(30*px+16*py)
    if kind == "step":
        z += .65*(np.arange(16)%4 >= 2)
    if kind == "spike":
        z[:, 5] += .7
    p = np.stack((px, py, z), axis=-1)
    normals = rng.uniform(-.18, .18, p.shape)
    normals[..., 2] = 1
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    full = field(p, normals)
    estimate = np.einsum("ij,bjck->bick", weights, full[:, CORNERS])
    projected = np.einsum("bick,bik->bic", estimate-full, normals)
    delta = p[:, None, CORNERS, :]-p[:, :, None, :]
    r = np.linalg.norm(np.einsum("ij,bijk->bik", weights, delta), axis=-1)
    mean_square = np.einsum("ij,bij->bi", weights, (delta**2).sum(axis=-1))
    mean_length = np.einsum("ij,bij->bi", weights, np.linalg.norm(delta, axis=-1))
    d = LIGHTS[:, 2]-z.max(axis=1, keepdims=True)
    assert np.min(d) > 0
    linear = (2*AREA/d**3) @ RGB
    quadratic = (3*AREA/d**4) @ RGB
    correction = mean_square[..., None]*quadratic[:, None, :]
    bound = r[..., None]*linear[:, None, :] + correction
    loose = mean_length[..., None]*linear[:, None, :]
    assert np.all(np.abs(projected) <= np.minimum(bound, loose) + 1e-13)
    # What if the vertical interpolation residual is ignored?
    worst = lambda a: a.max(axis=(1, 2))
    err = worst(abs(projected))
    wrong = (abs(projected) > correction+1e-13).any(axis=(1, 2)).sum()
    if kind == "ripples":
        assert wrong > count//2
    print(kind, "tiles", count, "max error", err.max(), "tiles exceeding quadratic only", wrong)
    for tol in (1e-5, 5e-5, 1e-4):
        print("  budget", tol, "eligible loose / corrected / measured",
              *(int(np.count_nonzero(worst(a) <= tol)) for a in (loose, bound, abs(projected))))


if __name__ == "__main__":
    for k in ("slope", "curved", "ripples", "step", "spike"):
        check(k)
