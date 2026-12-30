#pragma once
// Extra fixtures for the same scheduling harness. Leave sampling, shader
// constants, dispatch sizes and timing procedures unchanged.
const vector<string> stressPaths = {"boxMix", "lineMix", "fineDust", "boundary",
                                    "cover1", "shift1",  "cover4",   "shift4"};

vector<Input> stressFrame(string name, int p) {
    auto in = generate(name == "lineMix" ? "rotate" : "smooth", p);
    mt19937 random(4199 + p);
    if (name == "fineDust") {
        for (auto &q : in)
            if (random() % 1024 < U(6 + p))
                q.h += 27000;
        return in;
    }
    auto crossed = generate("cross", p);
    for (int r = 0; r < 64; r++) {
        U z = U(8 * r + p + 1) * 2654435761u;
        int first = int((z ^ (z >> 16)) % 64);
        for (int t = 0; t < 64; t++) {
            int sx = r % 8 * 4 + t % 4, sy = r / 8 * 16 + t / 4;
            bool hard = false;
            if (name == "boxMix" || name == "lineMix") {
                U cutoff = (name == "boxMix" ? 34u : 19u) + 4 * p;
                hard = random() % 100 < cutoff;
            } else if (name == "boundary") {
                hard = (sx + 3 * p) % 32 < 11 + int(p);
            } else {
                int count = name.back() == '1' ? 1 : 4;
                int offset = name[0] == 's' ? 7 : 0;
                hard = true;
                for (int i = 0; i < count; i++)
                    if (t == (first + 17 * i + offset) % 64)
                        hard = false;
            }
            if (hard) {
                for (int j = 0; j < 4; j++) {
                    int k = (4 * sy + j) * W + 32 * sx;
                    copy_n(crossed.begin() + k, 32, in.begin() + k);
                }
            }
        }
    }
    return in;
}
