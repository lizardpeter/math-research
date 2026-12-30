#pragma once
#include "../../hardware/depth-textures/atlas.hpp"
#include <numeric>

// Independent integer image reference. The light looks down the depth axis.
// Moving caster footprints have different elevation and motion from the camera.
constexpr int Z = 2048, S = 1024;
constexpr U maxV = 49 * 256;
const vector<string> paths{"court", "near", "grating", "turn", "zoom", "mesh", "lift", "drums"};

#ifdef TERRACES
const vector<vector<int>> levels{
    {0,256,512}, {0,20,40}, {0,256,512,768,1024,1280}, {0,20,40,60,80,100},
    {0,256,512}, {0,256,512,768,1024,1280}, {0,40,80,120,160,200}, {0,12,60,85,500,2000}};
int elevation(int x,int y,int scene) {
    const auto &table=levels[scene];
    return table[(x/64+2*(y/64))%table.size()];
}
#else
int elevation(int,int,int) {return 0;}
#endif
int floorDepth(int x, int y) { return 24576 + 3 * x + 2 * y; }
int mapDepth(int x, int y, int scene, int t) {
    int i = x + 11 * t + 37 * scene, j = y - 7 * t + 13 * scene;
    int h = 0;
    switch (scene) {
    case 2:
    case 5: {
        int span = scene == 2 ? 32 : 8;
        int k = i + (j >= 0 ? j / 4 : (j - 3) / 4);
        if ((k & (span - 1)) < span / 2)
            h = 768;
        break;
    }
    case 1:
    case 6:
        if ((i & 127) < 102 && (j & 127) < 110)
            h = scene == 1 ? 60 + ((i ^ j) & 7) : 40 + 8 * t;
        break;
    case 7: {
        int a = (i & 63) - 32, b = (j & 63) - 32;
        if (a * a + b * b <= 529)
            h = 2048;
        break;
    }
    default:
        int a = (i & 255) - 188, b = (j & 255) - 174;
        if (((i & 255) < 104 && (j & 255) < 198) || a * a + b * b < 2704)
            h = 1536;
    }
    return floorDepth(x, y) - h - elevation(x,y,scene);
}
struct Projection {
    int u, v, level;
    Projection(int x, int y, int scene, int t) {
        int magnify = 15 + scene, skew = 3 - scene;
        switch (scene) {
        case 3:
            skew = 2 * t - 7;
            break;
        case 4:
            magnify = 19 - 2 * t;
            break;
        case 5:
            magnify = 23;
            skew = t - 4;
            break;
        case 6:
            magnify = 10 + 2 * t;
            skew = 4 - t;
            break;
        case 7:
            magnify = 21;
            break;
        }
        u = S * 16 + (2 * t - 7) * (41 + 7 * scene) + 53 * scene - 121 + (x - 512) * magnify +
            (y - 512) * skew;
        v = S * 16 + (2 * t - 7) * (11 * scene - 37) + 199 - 67 * scene - (x - 512) * skew +
            (y - 512) * magnify;
        level=elevation(u/16,v/16,scene);
    }
    int threshold() const { return (24576 * 16 + 3 * u + 2 * v) / 16 - 64 - level; }
    U color(int numerator) const {
        int s = ((u + v) / 64) % 16;
        bool alt = ((u / 512) ^ (v / 512)) % 2 != 0;
        int intensity = 32 + (223 * numerator + int(maxV / 2)) / int(maxV);
        auto lit = [&](int material) { return U((material * intensity + 127) / 255); };
        U r = lit(alt ? 212 : 83), g = lit(s + (alt ? 147 : 135)), b = lit(alt ? 92 : 184);
        U a = (255 * numerator + maxV / 2) / maxV;
        return r + 256 * g + 65536 * b + (a << 24);
    }
};
struct Span {
    int lo = 65536, hi = 0;
    void add(int d) {
        lo = min(lo, d);
        hi = max(hi, d);
    }
    void add(Span a) {
        add(a.lo);
        add(a.hi);
    }
    U route(int z) const { return z <= lo ? 1 : z > hi ? 0 : 2; }
};
struct Reference {
    vector<int> depth;
    vector<U> rgba, visible;
    vector<Span> cells, expanded;
    vector<U> routes[3];
    U solved[3]{}, partial = 0, centerError = 0, ties = 0;
    unsigned long long total = 0;
    U changed = 0;
    Reference(int scene, int t, const vector<U> &previous)
        : depth(Z * Z), rgba(S * S), visible(S * S), cells(256 * 256), expanded(256 * 256) {
        for (int x : {0, S - 1})
            for (int y : {0, S - 1}) {
                Projection r(x, y, scene, t);
                test(min(r.u, r.v) / 16 >= 3 && max(r.u, r.v) / 16 <= Z - 5, "affine footprint");
            }
        for (auto &r : routes)
            r.resize(S * S);
#pragma omp parallel for num_threads(4)
        for (int y = 0; y < Z; y++)
            for (int x = 0; x < Z; x++)
                depth[x + y * Z] = mapDepth(x, y, scene, t);
        for (int y = 0; y < Z; y++)
            for (int x = 0; x < Z; x++)
                cells[(y / 8) * 256 + x / 8].add(depth[x + y * Z]);
        for (int y = 0; y < 256; y++)
            for (int x = 0; x < 256; x++)
                for (int j = y; j <= min(255, y + 1); j++)
                    for (int i = x; i <= min(255, x + 1); i++)
                        expanded[x + 256 * y].add(cells[i + 256 * j]);
        int bad = 0;
#pragma omp parallel for num_threads(4) reduction(+ : bad)
        for (int q = 0; q < S * S; q++) {
            Projection r(q % S, q / S, scene, t);
            int ax = r.u / 16 - 3, ay = r.v / 16 - 3, fx = r.u % 16, fy = r.v % 16,
                z = r.threshold();
            U value = 0;
            // Literal 49 bilinear samples including repeated comparisons.
            for (int j = 0; j < 7; j++)
                for (int i = 0; i < 7; i++) {
                    const int *p = &depth[ax + i + (ay + j) * Z];
                    int top = (16 - fx) * (p[0] >= z) + fx * (p[1] >= z);
                    int bottom = (16 - fx) * (p[Z] >= z) + fx * (p[Z + 1] >= z);
                    value += (16 - fy) * top + fy * bottom;
                }
            visible[q] = value;
            rgba[q] = r.color(value);
            Span box;
            for (int j = ay / 8; j <= (ay + 7) / 8; j++)
                for (int i = ax / 8; i <= (ax + 7) / 8; i++)
                    box.add(cells[i + 256 * j]);
            routes[0][q] = 2;
            routes[1][q] = box.route(z);
            routes[2][q] = expanded[ax / 8 + 256 * (ay / 8)].route(z);
            for (int i = 1; i <= 2; i++)
                bad += routes[i][q] != 2 && routes[i][q] * maxV != value;
        }
        test(!bad, "invalid range proof");
        for (int q = 0; q < S * S; q++) {
            Projection r(q % S, q / S, scene, t);
            int x = r.u / 16, y = r.v / 16, z = r.threshold();
            U one = cells[x / 8 + 256 * (y / 8)].route(z);
            centerError += one != 2 && one * maxV != visible[q];
            ties += depth[x + Z * y] == z;
            partial += visible[q] > 0 && visible[q] < maxV;
            for (int i = 1; i <= 2; i++)
                solved[i] += routes[i][q] != 2;
            total += visible[q];
            if (!previous.empty())
                changed += rgba[q] != previous[q];
        }
    }
};
