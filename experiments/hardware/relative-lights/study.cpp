#include "relative.hpp"
const vector<string> cases{"still", "ride",    "reverse", "drift", "one", "pulse", "outside",
                           "split", "coupled", "spin",    "mask",  "cut", "chaos"};
const vector<string> methods{"loop",    "direct", "world",  "local",
                             "predict", "parts",  "hybrid", "quarter"};
int main(int argc, char **argv) {
    auto shaders = methods;
    shaders.push_back("detect");
    return run<Sequence>(argc, argv, cases, methods, shaders);
}
