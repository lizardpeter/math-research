#include "../sequence.hpp"
using namespace lighting;
const vector<string> scenes{"smooth8",  "smooth16", "smooth24", "smooth32", "smooth48",
                            "smooth64", "block",    "one",      "two",      "four",
                            "eight",    "nine",     "all",      "random",   "repeat"};
const vector<string> methods{"direct", "packed", "assist"};

struct Sequence : FrameData {
    explicit Sequence(string s) : FrameData(s, s.find("smooth") == 0 ? stoul(s.substr(6)) : 64) {
        mt19937 gen(17144), maskgen(s == "repeat" ? 2327 : 8411);
        U count = s == "one"     ? 1
                  : s == "two"   ? 2
                  : s == "four"  ? 4
                  : s == "eight" ? 8
                  : s == "nine"  ? 9
                  : s == "all"   ? 32
                                 : 0;
        for (U t = 0; t < F; t++) {
            for (U k = 0; k < L; k++)
                lights[t * L + k] = !t ? lamp(gen) : lights[k];
            for (U i = 0; i < P; i++) {
                // Only the correspondence flag changes across the 64-light cases.
                bool invalid = ((i + t * 7) & 31) < count;
                if (s == "block")
                    invalid = ((i / 128 + t) % 8) == 0;
                if (s == "random" || s == "repeat")
                    invalid = (maskgen() & 7) == 0;
                int x = int(i % 256) * 32 - 4096 + int(t) * (i & 1 ? 2 : -2);
                int y = int(i / 256) * 32 - 4096 + int(t) * (i & 2 ? 2 : -2);
                input[t * P + i] = {pack(x, y), detail(i, t, 15, t != 0 && invalid)};
            }
        }
    }
    bool exact(const string &m) const { return m == "direct"; }
    bool identical(const string &m) const { return m == "direct"; }
    vector<U> expected(const string &m) const {
        vector<U> flags(M, 15);
        if (m != "direct")
            for (U j = P; j < M; j++)
                if (!(input[j].material >> 31))
                    flags[j] = 0; // cumulative motion < 20 grid units
        return flags;
    }
    void dispatch(Device &g, const string &m, bool report) const {
        string kernel = m + to_string(L);
        for (U t = 0; t < F; t++) {
            if (t)
                g.sync();
            g.bind(0, 1 + t + 256 * report);
            launch(g, kernel, P / 128);
        }
    }
};
int main(int argc, char **argv) {
    vector<string> keys;
    for (auto m : methods)
        for (int n : {8, 16, 24, 32, 48, 64})
            keys.push_back(m + to_string(n));
    return run<Sequence>(argc, argv, scenes, methods, keys);
}
