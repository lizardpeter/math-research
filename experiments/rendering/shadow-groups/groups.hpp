#pragma once
#include "../triangle-light/oracle.hpp"
#include <intrin.h>

// Seven small shadows are enough to distinguish a connected chain from a
// mutually intersecting set. All geometry comes from generated 3D faces.
const vector<string> cases{"scattered","overlap","mesh","crowd","texture","sliver",
                           "chain","islands","mixed","needles","outside","paint","dense"};
Scene makeScene(const string &id, int view) {
    if (find(scenes.begin(),scenes.end(),id) != scenes.end())
        return generate(id,view);
    Scene s{};
    double t = (view%8)*.7853981633974483;
    s.receiver = {.055*(view/8-1)+.023*cos(t),.05*sin(t)};
    s.textured = id == "paint";
    auto add = [&](V a,V b,V c,double f) {
        if (s.n == limit)
            throw runtime_error("face capacity");
        auto point = [=](V p){return Vertex{p*f,Z*f};};
        s.mesh[s.n++] = {point(a),point(b),point(c)};
    };
    auto shape = [&](V a, double r, int i) {
        a = a + V{.018*sin(t+i),.014*cos(t+2*i)};
        add(a+V{-r,-.55*r},a+V{.96*r,-.71*r},a+V{.16*r,r},.51+.032*i);
    };
    for (int i = 0; i < limit; i++) {
        if (id == "chain")
            shape({(i-3)*.245,.015*sin(t+i)},.202,i);
        else if (id == "needles") {
            double z = (i-3)*.113+.013*sin(t+i);
            add({-.86,-.53+z},{.86,.53+z},{-.33,-.155+z},.61);
        } else if (id == "islands") {
            double x = (i/2%2 ? .45 : -.62)+.15*(i%2);
            shape({x,i>=4 ? .48 : -.47},.234,i);
        } else if (id == "mixed" || id == "paint") {
            if (i < 4)
                shape({-.42+.065*cos(i*1.59+t),.026+.10*sin(i*1.59+t)},.384,i);
            else
                shape({.56+.11*sin(t+i),.61*(i-5)},.198,i);
        } else if (id == "outside")
            shape({.43*(i-3),i%2 ? .88 : -1.18},.23,i);
        else if (id == "dense")
            shape({.098*cos(i+t),.124*sin(i+t)},.48,i);
        else
            throw runtime_error("unknown scene");
    }
    return s;
}

using Mask = unsigned;
int firstBit(Mask v) {
    unsigned long k;
    _BitScanForward(&k,v);
    return int(k);
}
int take(Mask &v) {
    int i = firstBit(v);
    v &= v-1;
    return i;
}
struct Box {
    double l,b,r,t;
    explicit Box(const Tri &a) {
        l = r = a[0].x;
        b = t = a[0].y;
        for (int i = 1; i < 3; ++i) {
            l = min(l,a[i].x);
            r = max(r,a[i].x);
            b = min(b,a[i].y);
            t = max(t,a[i].y);
        }
    }
    Box() = default;
    bool near(const Box &a) const {
        return !(r < a.l || a.r < l || t < a.b || a.t < b);
    }
};
bool separates(const Tri &a, const Tri &b) {
    for (int j = 0; j < 3; j++) {
        V u = a[j], v = a[(j+1)%3];
        if (side(u,v,b[0]) < -1e-12 && side(u,v,b[1]) < -1e-12 && side(u,v,b[2]) < -1e-12)
            return true;
    }
    return false;
}
struct Graph {
    Mask neighbors[limit]{};
    Mask active = 0;
    Mask component[limit]{};
    int n = 0;

    template<bool tight> void connect(const Projection &p) {
        Box bounds[limit];
        for (int i = 0; i < p.n; i++) {
            Box a(p.tri[i]);
            if (a.l > 1 || a.b > 1 || a.r < -1 || a.t < -1)
                continue;
            bounds[i] = a;
            for (Mask m = active; m;) {
                int j = take(m);
                if (!a.near(bounds[j]))
                    continue;
                if constexpr(tight)
                    if (separates(p.tri[i],p.tri[j]) || separates(p.tri[j],p.tri[i]))
                        continue;
                neighbors[i] |= 1u<<j;
                neighbors[j] |= 1u<<i;
            }
            active |= 1u<<i;
        }
    }
    void partition() {
        Mask left = active;
        while (left) {
            Mask next = left & (0u-left), seen = next;
            while (next) {
                int i = take(next);
                Mask add = neighbors[i] & ~seen;
                next |= add;
                seen |= add;
            }
            component[n++] = seen;
            left &= ~seen;
        }
    }
    bool triangle(Mask part) const {
        while (part) {
            int i = take(part);
            Mask later = neighbors[i] & part;
            while (later) {
                int j = take(later);
                if (neighbors[j] & later)
                    return true;
            }
        }
        return false;
    }
};

bool inside(const Tri &a, Rect r) {
    for (auto x : a)
        if (x.x < r.l || x.x > r.r || x.y < r.b || x.y > r.t)
            return false;
    return true;
}

// Inclusion-exclusion. The remaining candidates must meet every previous
// triangle. A component with no 3-cycle can never enter level three.
template<bool root>
double terms(V v, const Projection &p, Rect cell, const Graph &g, Mask todo, const Poly &parent) {
    double sum = 0;
    while (todo) {
        int i = take(todo);
        const Tri &t = p.tri[i];
        Poly q;
        bool contained = false;
        if constexpr(root)
            contained = inside(t,cell);
        if (contained) {
            q.n = 3;
            copy(t.begin(),t.end(),q.p);
        } else {
            overlapPoly(parent,t,q);
            if (q.n < 3)
                continue;
        }
        sum += q.value(v);
        auto candidates = todo & g.neighbors[i];
        if (candidates)
            sum -= terms<false>(v,p,cell,g,candidates,q);
    }
    return sum;
}

enum Solver { Clipping, Boundary, Original, Inside, Prune, Parts, Tight, Cycle, Refine };
const vector<string> labels40{"clip","contour","subsets","inside","prune","parts","tight","cycle","refine"};

template<Solver mode>
double groups(const Scene &s, const Projection &p) {
    Graph g;
    if constexpr(mode == Inside) {
        g.active = (1u<<p.n)-1;
        for (int i = 0; i < p.n; i++)
            g.neighbors[i] = g.active;
    } else
        g.connect<mode == Tight || mode == Refine>(p);

    Mask small = g.active;
    Projection large[limit/3];
    int count = 0;
    if constexpr(mode >= Parts) {
        g.partition();
        for (int j = 0; j < g.n; j++) {
            Mask m = g.component[j];
            if (__popcnt(m) <= 2)
                continue;
            if constexpr(mode == Cycle || mode == Refine)
                if (!g.triangle(m))
                    continue;
            small &= ~m;
            auto &q = large[count++];
            q.n = 0;
            while (m) {
                int i = take(m);
                q.tri[q.n++] = p.tri[i];
            }
        }
        if (count == 1 && small == 0) {
            bool fallback = false;
            return contour(s,large[0],fallback);
        }
    }
    return integrateCells(s,[&](Rect cell) {
        auto box = rectangle(cell);
        double all = box.value(s.receiver);
        double visible = all - terms<true>(s.receiver,p,cell,g,small,box);
        for (int i = 0; i < count; i++) {
            bool fallback = false;
            visible -= all - perimeter(s,large[i],cell,fallback);
        }
        return visible;
    });
}

__declspec(noinline) double solve(const Scene &s, Solver mode) {
    auto p = project(s);
    bool fallback = false;
    switch (mode) {
    case Clipping: return clip(s,p);
    case Boundary: return contour(s,p,fallback);
    case Original: return integrateCells(s,[&](Rect r){return subsets(s.receiver,p,rectangle(r),0);});
    case Inside: return groups<Inside>(s,p);
    case Prune: return groups<Prune>(s,p);
    case Parts: return groups<Parts>(s,p);
    case Tight: return groups<Tight>(s,p);
    case Cycle: return groups<Cycle>(s,p);
    case Refine: return groups<Refine>(s,p);
    }
    throw runtime_error("method");
}
