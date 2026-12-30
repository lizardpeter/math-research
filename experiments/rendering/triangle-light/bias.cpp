#include "oracle.hpp"

// Larger, independent streams for the small-overlap and many-overlap tests.
// The geometric reference and the implementation under test are unchanged.
int main() {
    cout << "scene,method,block,mse,bias,peak\n" << setprecision(16);
    mt19937 audit(2820001), seeds(70159);
    for (string name : {"sliver", "crowd"}) {
        vector<Scene> frames;
        vector<Reference> refs;
        for (int j = 0; j < views; j++) {
            frames.push_back(generate(name, j));
            refs.push_back(verify(frames.back(), audit));
        }
        for (int block = 0; block < 128; block++) {
            uint32_t seed = seeds();
            if (seed == 0)
                return 1;
            for (auto mode : {Additive, Local}) {
                Random stream{seed};
                double bias = 0, mse = 0, peak = 0;
                constexpr int count = views * 24;
                for (int j = 0; j < count; j++) {
                    auto r = refs[j % views];
                    double x = estimate(frames[j % views], {mode, 4}, stream);
                    double e = (x - r.truth) / r.full;
                    bias += e;
                    mse += e * e;
                    peak = max(peak, abs(e));
                }
                if (!isfinite(mse + bias))
                    return 1;
                cout << name << "," << labels[mode] << "," << block << "," << mse / count << ","
                     << bias / count << "," << peak << "\n";
            }
        }
    }
}
