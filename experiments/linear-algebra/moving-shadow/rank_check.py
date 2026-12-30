"""A moving edge can be full rank, sparse in Haar, and trivial when aligned."""
import numpy as np


def haar(signal):
    """Dyadic Haar analysis along the position axis, one column per frame."""
    bands = []
    while signal.shape[0] > 1:
        even, odd = signal[0::2], signal[1::2]
        bands.append((even - odd) / 2)
        signal = (even + odd) / 2
    return [signal] + bands[::-1]


def inverse(bands):
    signal = bands[0]
    for detail in bands[1:]:
        signal = np.stack((signal + detail, signal - detail), axis=1)
        signal = signal.reshape(-1, detail.shape[1])
    return signal


def experiment(n):
    assert n > 0 and not n & (n - 1)
    positions = np.arange(n)[:, None]
    edge = np.arange(n)[None, :]
    visibility = (positions >= edge).astype(np.float64)
    u, s, vh = np.linalg.svd(visibility, full_matrices=False)
    # Inverse of the lower triangular all-ones matrix is the first-difference
    # operator. Its Gram matrix is tridiagonal and gives these singular values.
    theta = (2 * np.arange(1, n + 1) - 1) * np.pi / (4*n + 2)
    np.testing.assert_allclose(s, 0.5 / np.sin(theta), rtol=1e-11)
    print(f"Positions {n}, frames {n}, rank {np.linalg.matrix_rank(visibility)}")
    print("Rank     relative Frobenius error     max absolute error")
    for rank in (1, 4, 8, 16, 32, 64, 128, n):
        approximation = (u[:, :rank] * s[:rank]) @ vh[:rank]
        error = visibility - approximation
        relative = np.linalg.norm(error) / np.linalg.norm(visibility)
        np.testing.assert_allclose(relative, np.linalg.norm(s[rank:])/np.linalg.norm(s), atol=1e-12)
        print(f"{rank:4d}        {relative:12.6%}              {np.max(np.abs(error)):.6f}")
    errors = np.sqrt(np.cumsum((s[::-1] / np.linalg.norm(s))**2)[::-1])
    print("Smallest rank with relative error <= 1%", int(np.count_nonzero(errors > 0.01)))

    bands = haar(visibility)
    np.testing.assert_array_equal(inverse(bands), visibility)
    counts = np.count_nonzero(np.concatenate(bands), axis=0)
    assert np.max(counts) <= n.bit_length()
    print(f"Exact Haar coefficients per column, mean {counts.mean():.3f}, max {counts.max()}")

    # Allow all relative offsets, including those outside the original image.
    # This avoids wrapping at the edge and avoids any need to infer padding.
    profile = (np.arange(1 - n, n) >= 0).astype(np.float64)
    restored = profile[positions - edge + n - 1]
    np.testing.assert_array_equal(restored, visibility)
    print(f"One aligned profile of length {profile.size}, plus {edge.size} known offsets, exact")
    print("The direct analytic threshold is exact too.")


if __name__ == "__main__":
    experiment(256)
