#include "../relative.hpp"
const vector<string> fixtures{"first", "middle", "last", "outside", "split",
                              "ride",  "cut",    "mask", "chaos"};
const vector<string> variants{"direct", "local", "parts", "head16", "head32", "head48", "adaptive"};

struct Prefix : Sequence {
    explicit Prefix(string s)
        : Sequence((s == "first" || s == "middle" || s == "last") ? "one" : s) {
        U k = s == "first" ? 3 : s == "middle" ? 35 : 51;
        if (name == "one")
            for (U t = 0; t < F; t++)
                swap(lights[t * L + 19], lights[t * L + k]);
    }
    vector<U> expected(const string &m) const {
        if (m == "direct" || m == "local" || m == "parts")
            return Sequence::expected(m);
        // Independent replay of the group invariants. A refresh of one
        // group also invalidates every longer prefix containing it.
        vector<U> flags = Sequence::expected("parts");
        U initial = m == "adaptive" ? 4 : stoul(m.substr(4)) / 16;
        for (U i = 0; i < P; i++) {
            U saved = initial;
            for (U t = 1; t < F; t++) {
                U j = t * P + i, bad = flags[j];
                U length = 0;
                while (length < 4 && !(bad & (1u << length)))
                    length++;
                // A replacement starts with the whole field, just as frame zero does.
                bool reset = (input[j].material >> 31) != 0;
                U next = m == "adaptive" && !reset ? length : initial;
                flags[j] = next == saved && length >= saved ? (15u & (15u << saved)) : 15;
                saved = next;
            }
        }
        return flags;
    }
};
int main(int argc, char **argv) {
    auto kernels = variants;
    kernels.push_back("detect");
    return run<Prefix>(argc, argv, fixtures, variants, kernels);
}
