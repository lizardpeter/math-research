"""Saturate a finite polynomial grammar, then sample across expression costs."""
from collections import Counter
from functools import cache
from itertools import combinations


def splits(seq):
    for i in range(1, 2**len(seq)-1):
        yield tuple(tuple(x for j, x in enumerate(seq) if ((i >> j) & 1) == side)
                    for side in (0, 1))


def remove(word, sub):
    for c in sub:
        word = word.replace(c, "", 1)
    return word


@cache
def nodes(key):
    # A class represents a sum of sorted nonempty products. Alternatives are
    # leaves, binary e-nodes over smaller classes, or a reduction to a class.
    choices = set()
    if len(key) == 1:
        word, = key
        if len(word) == 1:
            choices.add((word,))
        for a, b in splits(word):
            choices.add(("*", ("".join(a),), ("".join(b),)))
    else:
        for a, b in splits(key):
            choices.add(("+", a, b))
        common = Counter(key[0])
        for w in key[1:]:
            common &= Counter(w)
        atoms = "".join(sorted(common.elements()))
        for i in range(1, len(atoms)+1):
            for sub in combinations(atoms, i):
                rest = tuple(sorted(remove(w, sub) for w in key))
                if all(rest):
                    factor = ("".join(sub),)
                    choices.update([("*", factor, rest), ("*", rest, factor)])
        # A*u + A*v = A for u+v=1, including the case A=1.
        for i, a in enumerate(key):
            for j, b in enumerate(key):
                if i != j and "u" in a and "v" in b and remove(a, "u") == remove(b, "v"):
                    rest = [w for k, w in enumerate(key) if k not in (i, j)]
                    choices.add(("=", tuple(sorted(rest+[remove(a, "u") or "i"]))))
    return sorted(choices)


ROOT = ("ksuuv", "ksuvv", "uuu")


@cache
def counts(key):
    # Saturate and count by binary operations without expanding products of
    # alternatives. Different derivations can print the same source.
    hist = Counter()
    for op, *children in nodes(key):
        if op == "=":
            hist.update(counts(children[0]))
        elif children:
            a, b = map(counts, children)
            for i, n in a.items():
                for j, m in b.items():
                    hist[1+i+j] += n*m
        else:
            hist[0] += 1
    return hist


def extract(key, cost, rank):
    for op, *children in nodes(key):
        if op == "=":
            n = counts(children[0])[cost]
            if rank < n:
                return extract(children[0], cost, rank)
            rank -= n
        elif children:
            a, b = children
            for i, na in sorted(counts(a).items()):
                j = cost-1-i
                nb = counts(b)[j]
                if rank < na*nb:
                    x = extract(a, i, rank//nb)
                    y = extract(b, j, rank % nb)
                    return f"({x}{op}{y})"
                rank -= na*nb
        else:
            return op
    raise ValueError("bad rank")


def candidates():
    direct = "(((u*u)*u)+((((k*u)*u)*v)*s)+((((k*u)*v)*v)*s))"
    hand = "(u*(u*u+k*v*s))"
    hist = counts(ROOT)
    costs = sorted(hist)
    expressions = [direct, hand]
    for i in range(12):
        c = costs[0] if i < 6 else costs[1+(i-6)*(len(costs)-2)//5]
        start = (2*(i % 6)+1)*hist[c]//12
        for step in range(hist[c]):
            expression = extract(ROOT, c, (start+step) % hist[c])
            if expression not in expressions:
                expressions.append(expression)
                break
        else:
            raise ValueError("too few candidates")
    if len(set(expressions)) != len(expressions):
        raise ValueError("duplicate")
    for expr in expressions:
        # All generated trees have degree <=3 in u and <=1 in s. Equality
        # at a 4 by 2 grid of distinct integers implies polynomial identity.
        for u in range(4):
            for s in range(2):
                values = dict(k=3, i=1, u=u, s=s, v=1-u)
                got = eval(expr, {"__builtins__": {}}, values)
                if got != u**3 + 3*u*(1-u)*s:
                    raise ValueError(expr)
    return expressions


def shader(expr):
    return """struct Config { uint count; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint> pairs;
[[vk::binding(3,0)]] RWStructuredBuffer<float> dest;

[shader("compute")] [numthreads(128,1,1)]
void applyCurve(uint3 id: SV_DispatchThreadID) {
    uint a = pairs[id.x];
    float start = (a & 65535) / 32768.0f;
    float s = (a >> 16) / 32768.0f;
    float u = start;
    float k = 3.0f, i = 1.0f;
    [loop] for (uint j=0; j<cfg.count; j++) {
        float v = 1.0f - u;
        float curve = EXPR;
        u = 0.75f * start + 0.25f * curve;
    }
    dest[id.x] = u;
}
""".replace("EXPR", expr)


if __name__ == "__main__":
    for index, expression in enumerate(candidates()):
        print(index, expression)
    print("classes", nodes.cache_info().currsize, "derivations by cost", sorted(counts(ROOT).items()))
