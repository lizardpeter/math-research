"""Integer model of the sampler. No GPU, timing or compiler required."""
from itertools import product


def require(ok, message):
    if not ok:
        raise ValueError(message)


def round_ratio(a, b):
    # Ties to even. All successful decodes are strictly inside the interval.
    q, r = divmod(a, b)
    return q + int(2*r > b or (2*r == b and q % 2))


def dot(bits, ax, ay):
    return sum(i*j*bit for bit, (j, i) in zip(bits, product(ay, ax), strict=True))


def quantize(w):
    # A 1/256 texel grid. Clamped sampling is equivalent to duplicated bits.
    z = round_ratio(w[1]*256, sum(w))
    return 256-z, z


def enumerate_pairs():
    # Sum k adjacent bilinear comparisons with one common fractional phase.
    for k, f in product((1, 3, 7), range(16)):
        coefficients = [16-f] + [16]*(k-1) + [f]
        for bits in product((0, 1), repeat=k+1):
            base = sum((16-f)*bits[i]+f*bits[i+1] for i in range(k))
            combined = sum(a*b for a, b in zip(coefficients, bits, strict=True))
            require(base == combined, "interior cancellation")
            if k > 1:
                half = sum(16*(bits[i]+bits[i+1]) for i in range(1, k-1, 2))
                require(base == half+(16-f)*bits[0]+f*bits[-1], "centered pairs")

    keys = set()
    margin = 0
    for pattern in range(16):
        bits = tuple((pattern >> i) & 1 for i in range(4))
        # All four values come from one comparison sample in the coded path.
        sample = dot(bits, (85, 171), (51, 205))
        error = abs(15*sample-65536*pattern)
        require(round_ratio(15*sample, 65536) == pattern, "four-bit recovery")
        margin = max(margin, error)
        keys.add(sample)
    require(len(keys) == 16 and margin < 32768, "ambiguous pattern")

    middle = (16,16)
    ends = [(16-f,16) for f in range(16)] + [(16,f) for f in range(16)]
    errors = count = worst = max_edge = 0
    for ax, ay, pattern in product([middle]+ends, [middle]+ends, range(16)):
        bits = tuple((pattern >> i) & 1 for i in range(4))
        gold = dot(bits, ax, ay)
        estimate = dot(bits, quantize(ax), quantize(ay))*sum(ax)*sum(ay)
        delta = abs(estimate-65536*gold)
        errors += int(delta != 0)
        count += 1
        worst = max(worst, delta)
        if ax == middle or ay == middle:
            max_edge = max(max_edge, delta)
            require(gold % 16 == 0 and delta < 8*65536, "single-edge separation")
            require(round_ratio(estimate, 16*65536)*16 == gold, "snapping")
    require(errors > 0, "no sensitivity to phase quantization")
    print("Coded patterns", len(keys), "maximum distance from integer", margin/65536)
    print("Paired trials", count, "changed before correction", errors, "max units", worst/65536)
    print("Maximum single-edge error before snapping", max_edge/65536, "threshold 8")


if __name__ == "__main__":
    enumerate_pairs()
