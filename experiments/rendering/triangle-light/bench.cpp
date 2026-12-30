#include "oracle.hpp"
constexpr int blocks = 20, repeats = 12, batch = views * repeats;
using Clock = chrono::steady_clock;

vector<Method> menu() {
    vector<Method> a = {{Clip, 0}, {Contour, 0}, {Subsets, 0}};
    for (int n : {1, 2, 3, 4, 6, 8, 12, 16, 24})
        a.push_back({Grid, n});
    for (auto mode : {Unblocked, One, Additive, Local})
        for (int n : {1, 2, 4, 8, 16})
            a.push_back({mode, n});
    return a;
}

int main(int argc, char **argv) {
    if (argc < 2)
        return 1;
    bool check = string(argv[1]) == "check";
    mt19937 order(check ? 0 : stoul(argv[1])), audit(40772);
    auto names = scenes;
    if (!check)
        shuffle(names.begin(), names.end(), order);
    cout << setprecision(16);
    if (check)
        cout << "scene,view,faces,full,visible,clip_error,contour_error,fallback,support_fraction,"
                "subsets_error,terms\n";
    else
        cout << "scene,method,side,block,batch_ns,mse,bias,peak\n";
    for (const auto &name : names) {
        vector<Scene> input;
        vector<Reference> ref;
        for (int j = 0; j < views; j++) {
            input.push_back(generate(name, j));
            auto &s = input.back();
            ref.push_back(verify(s, audit));
            auto r = ref.back();
            if (check) {
                auto p = project(s);
                auto a = support(p);
                int terms = 0;
                double exact = integrateCells(s, [&](Rect cell) {
                    return subsets<true>(s.receiver, p, rectangle(cell), 0, &terms);
                });
                if (!(abs(exact - r.truth) < 1e-9))
                    throw runtime_error("subsets");
                double share = max(0., a.r - a.l) * max(0., a.t - a.b) * .25;
                if (name == "mesh" && !r.fallback)
                    throw runtime_error("shared edge");
                for (int i = 0; i < p.n; i++) {
                    Scene u = s;
                    u.n = 1;
                    u.mesh[0] = s.mesh[i];
                    auto single = verify(u, audit);
                    Random stream{2321};
                    if (abs(estimate(u, {Additive, 2}, stream) - single.truth) > 1e-9)
                        throw runtime_error("individual triangle integral");
                }
                for (int k = 0; k < 2048; k++) {
                    V v{(double(audit()) + .5) / 2147483648. - 1,
                        (double(audit()) + .5) / 2147483648. - 1};
                    int hits = 0;
                    for (int i = 0; i < p.n; i++)
                        hits += hit(s, i, v);
                    if (hits > 1 && (v.x < a.l || v.x > a.r || v.y < a.b || v.y > a.t))
                        throw runtime_error("support");
                }
                cout << name << "," << j << "," << s.n << "," << r.full << "," << r.truth << ","
                     << r.clipError << "," << r.contourError << "," << r.fallback << "," << share << ","
                     << abs(exact - r.truth) << "," << terms << "\n";
            }
        }
        if (check)
            continue;
        auto methods = menu();
        mt19937 samples(557701);
        for (int block = -2; block < blocks; block++) {
            array<int, batch> indices;
            for (int j = 0; j < batch; j++)
                indices[j] = j % views;
            shuffle(indices.begin(), indices.end(), samples);
            uint32_t seed = samples();
            if (!seed)
                throw runtime_error("zero seed");
            shuffle(methods.begin(), methods.end(), order);
            for (auto m : methods) {
                Random rng{seed};
                array<double, batch> results;
                auto start = Clock::now();
                for (int j = 0; j < batch; j++)
                    results[j] = estimate(input[indices[j]], m, rng);
                auto stop = Clock::now();
                double mse = 0, bias = 0, peak = 0;
                for (int j = 0; j < batch; j++) {
                    auto r = ref[indices[j]];
                    double e = (results[j] - r.truth) / r.full;
                    mse += e * e;
                    bias += e;
                    peak = max(peak, abs(e));
                }
                bool exact = m.mode == Clip || m.mode == Contour || m.mode == Subsets ||
                             (m.mode == One && input[0].n == 1) ||
                             ((m.mode == Additive || m.mode == Local) &&
                              (input[0].n == 1 || name == "scattered" || name == "mesh")) ||
                             (name == "dark" && m.mode == Grid);
                if (!isfinite(mse + bias) || (exact && peak > 1e-9))
                    throw runtime_error("wrong estimate");
                if (block < 0)
                    continue;
                auto ns = chrono::duration_cast<chrono::nanoseconds>(stop - start).count();
                cout << name << "," << labels[m.mode] << "," << m.n << "," << block << "," << ns << ","
                     << mse / batch << "," << bias / batch << "," << peak << "\n";
            }
        }
    }
}
