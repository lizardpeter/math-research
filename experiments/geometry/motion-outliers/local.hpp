#pragma once
#include "trajectories.hpp"

struct Bins {
    vector<int> heads;
    array<int, N> next, prev, cell;
    int side, extent;
    void start(int length, int range) {
        extent = length;
        side = (2 * extent + range - 1) / range + 2;
        heads.assign(side * side * side, -1);
    }
    void remove(int i) {
        int a = prev[i], b = next[i];
        if (a < 0)
            heads[cell[i]] = b;
        else
            next[a] = b;
        if (b >= 0)
            prev[b] = a;
    }
    template <class Add>
    void insert(int i, int x, int y, int z, int range, bool moved, Add add, Counts &c) {
        int dest = 1 + (x + extent) / range +
                   side * (1 + (y + extent) / range + side * (1 + (z + extent) / range));
        if (moved)
            c.crossings += dest != cell[i];
        for (int dz = -1; dz <= 1; dz++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                    for (int j = heads[dest + dx + side * (dy + side * dz)]; j >= 0; j = next[j])
                        add(j);
        prev[i] = -1;
        next[i] = heads[dest];
        cell[i] = dest;
        if (next[i] >= 0)
            prev[next[i]] = i;
        heads[dest] = i;
    }
    void validate() const {
        array<bool, N> used{};
        for (int k = 0; k < int(heads.size()); k++) {
            int a = -1;
            for (int i = heads[k]; i >= 0; i = next[i]) {
                if (used[i] || cell[i] != k || prev[i] != a)
                    throw runtime_error("bad bin link");
                used[i] = true;
                a = i;
            }
        }
        if (count(used.begin(), used.end(), true) != N)
            throw runtime_error("missing grid object");
    }
};

struct Box {
    int x0, y0, z0, x1, y1, z1;
    Box join(const Box &b) const {
        return {min(x0, b.x0), min(y0, b.y0), min(z0, b.z0),
                max(x1, b.x1), max(y1, b.y1), max(z1, b.z1)};
    }
    int area() const {
        int a = x1 - x0 + width, b = y1 - y0 + width, c = z1 - z0 + width;
        return a * b + b * c + c * a;
    }
    bool operator==(const Box &b) const {
        return x0 == b.x0 && y0 == b.y0 && z0 == b.z0 && x1 == b.x1 && y1 == b.y1 && z1 == b.z1;
    }
};

// Leaves are points at the stored centers. Interior intervals enclose their descendants.
// Insert by smallest increase of surface area, then refit and rotate by height.
struct Tree {
    struct Node {
        Box box;
        int parent, left, right, height;
    };
    array<Node, 2 * N> nodes;
    int root, next, spare;
    void start(int, int) {
        root = spare = -1;
        next = N;
    }
    void replace(int item, int substitute) {
        int parent = nodes[item].parent;
        if (parent == -1)
            root = substitute;
        else if (nodes[parent].left == item)
            nodes[parent].left = substitute;
        else
            nodes[parent].right = substitute;
        nodes[substitute].parent = parent;
    }
    void refit(int k) {
        auto &a = nodes[k];
        auto &l = nodes[a.left];
        auto &r = nodes[a.right];
        a.box = l.box.join(r.box);
        a.height = 1 + max(l.height, r.height);
    }
    void repair(int k) {
        while (k != -1) {
            auto &a = nodes[k];
            int d = nodes[a.right].height - nodes[a.left].height;
            if (abs(d) > 1) {
                int &heavy = d > 0 ? a.right : a.left;
                int parent = heavy;
                auto &b = nodes[parent];
                int &shorter = nodes[b.left].height < nodes[b.right].height ? b.left : b.right;
                replace(k, parent);
                heavy = shorter;
                nodes[heavy].parent = k;
                shorter = k;
                a.parent = parent;
                refit(k);
                k = parent;
            }
            refit(k);
            k = nodes[k].parent;
        }
    }
    void remove(int i) {
        int parent = nodes[i].parent;
        int sibling = nodes[parent].left == i ? nodes[parent].right : nodes[parent].left;
        replace(parent, sibling);
        repair(nodes[sibling].parent);
        spare = parent;
    }
    template <class Add> void insert(int i, int x, int y, int z, int range, bool, Add add, Counts &c) {
        Box box = {x, y, z, x, y, z};
        nodes[i] = {box, -1, -1, -1, 0};
        if (root < 0) {
            root = i;
            return;
        }
        int stack[N], count = 0;
        stack[count++] = root;
        while (count) {
            int k = stack[--count];
            const auto &a = nodes[k];
            c.nodeChecks++;
            auto &b = a.box;
            if (x - range > b.x1 || x + range < b.x0 || y - range > b.y1 || y + range < b.y0 ||
                z - range > b.z1 || z + range < b.z0)
                continue;
            if (k < N)
                add(k);
            else {
                stack[count++] = a.left;
                stack[count++] = a.right;
            }
        }
        int target = root;
        while (target >= N) {
            auto &p = nodes[target];
            auto cost = [&](int a) {
                auto &b = nodes[a].box;
                return b.join(box).area() - b.area();
            };
            target = cost(p.left) <= cost(p.right) ? p.left : p.right;
        }
        int k = spare < 0 ? next++ : spare;
        spare = -1;
        replace(target, k);
        nodes[k].left = target;
        nodes[k].right = i;
        nodes[target].parent = nodes[i].parent = k;
        repair(k);
    }
    void validate() const {
        array<bool, 2 * N> used{};
        auto walk = [&](auto &visit, int i, int p) -> void {
            if (i < 0 || i >= 2 * N - 1 || used[i] || nodes[i].parent != p)
                throw runtime_error("bad tree link");
            used[i] = true;
            auto &a = nodes[i];
            if (i < N) {
                if (a.height || a.left != -1 || a.right != -1)
                    throw runtime_error("bad leaf");
                return;
            }
            visit(visit, a.left, i);
            visit(visit, a.right, i);
            auto &l = nodes[a.left];
            auto &r = nodes[a.right];
            if (!(a.box == l.box.join(r.box)) || a.height != 1 + max(l.height, r.height))
                throw runtime_error("bad tree refit");
        };
        walk(walk, root, -1);
        if (count(used.begin(), used.end(), true) != 2 * N - 1)
            throw runtime_error("missing tree object");
    }
};

struct Local {
    array<vector<int>, N> adj;
    Frame anchors;
    int pairs = 0;
    template <class Index>
    void tick(Index &index, Pairs &output, const Frame &f, Scenario scene, int t, int h, int period,
              Counts &c) {
        int cx = mean(f.x), cy = mean(f.y), cz = mean(f.z);
        int range = width + 2 * h;
        if (!t) {
            index.start(scene.side, range);
            pairs = 0;
            for (auto &a : adj)
                a.clear();
        }
        int updated = 0;
        for (int i = 0; i < N; i++) {
            int x = f.x[i] - cx, y = f.y[i] - cy, z = f.z[i] - cz;
            if (t) {
                int gap = max({abs(x - anchors.x[i]), abs(y - anchors.y[i]), abs(z - anchors.z[i])});
                bool early = period && ((t + i) % period == 0);
                if (gap <= h && !early)
                    continue;
                index.remove(i);
                for (int j : adj[i]) {
                    auto &a = adj[j];
                    auto it = find(a.begin(), a.end(), i);
                    if (it == a.end())
                        throw runtime_error("missing reverse");
                    *it = a.back();
                    a.pop_back();
                    pairs--;
                }
                adj[i].clear();
            }
            updated++;
            anchors.x[i] = x;
            anchors.y[i] = y;
            anchors.z[i] = z;
            auto add = [&](int j) {
                c.tests++;
                if (distanceMax(anchors, i, j) <= range) {
                    adj[i].push_back(j);
                    adj[j].push_back(i);
                    pairs++;
                }
            };
            index.insert(i, x, y, z, range, t != 0, add, c);
        }
        c.reinsert += updated;
        if (t)
            c.peakReinsert = max(c.peakReinsert, updated);
        c.maxPending = max(c.maxPending, size_t(pairs));
        for (int i = 0; i < N; i++)
            for (int j : adj[i])
                if (i > j) {
                    c.tests++;
                    if (distanceMax(f, i, j) <= width)
                        output.push_back(key(i, j));
                }
    }
};
