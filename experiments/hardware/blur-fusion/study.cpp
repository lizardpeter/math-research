#include "../shadow-reuse/device.hpp"

const vector<string> names{"horizontal", "vertical", "finish", "combine", "reload", "sharedRows"};
const vector<string> routes{"three", "two", "reload", "shared"};
const vector<vector<U>> passes{{0, 1, 2}, {0, 3}, {4}, {5}};
const vector<string> cases{"r1", "r2", "r4", "r4b", "border"};

vector<U> expected(const vector<U> &in, int radius) {
    vector<U> answer(N);
    for (int i = 0; i < int(N); i++) {
        int count = 0;
        uint64_t sum = 0;
        for (int y = i / 512 - radius; y <= i / 512 + radius; y++) {
            for (int x = i % 512 - radius; x <= i % 512 + radius; x++) {
                sum += in[max(0, min(y, 255)) * 512 + max(0, min(x, 511))];
                count++;
            }
        }
        int avg = int(sum / count), a = int(in[i]);
        int b = abs(avg - a) <= 128 ? a : clamp(a * 2 - avg, 0, 65535);
        answer[i] = U(avg) + (U(b) << 16);
    }
    return answer;
}

int main(int argc, char **argv) try {
    string cmd = argv[1];
    bool check = cmd == "check", stats = cmd == "stats";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(1, names, 1, stats);
    if (stats)
        return 0;
    cout << setprecision(12)
         << (check ? "case,method,pixels,changed,different\n" : "case,round,method,us\n");
    mt19937 rng(1817 + (check ? 0 : stoul(argv[2])));
    vector<int> jobs{0, 1, 2, 3};
    auto scenes = cases;
    shuffle(scenes.begin(), scenes.end(), rng);
    for (auto s : scenes) {
        int radius = s == "r1" ? 1 : s == "r2" ? 2 : 4;
        mt19937 gen(s == "r4b" ? 4621 : 29173);
        vector<U> in(N);
        for (U j = 0; j < N; j++) {
            in[j] = gen() & 65535;
            if (s == "border") {
                bool edge = j % 512 == 0 || j % 512 == 511 || j < 512 || j >= N - 512;
                in[j] = edge ? 65535 : ((j / 128) & 1 ? 0 : 128);
            }
        }
        auto ref = expected(in, radius);
        int changed = 0;
        for (U i = 0; i < N; i++)
            changed += ((ref[i] >> 16) != in[i]);
        g.start();
        g.upload(0, 0, in.data(), N);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
        for (int r = check ? 0 : -2; r < (check ? 1 : 5); r++) {
            shuffle(jobs.begin(), jobs.end(), rng);
            for (auto m : jobs) {
                g.start();
                g.bind(0, radius + 1);
                // Poison all intermediates outside the measured interval.
                if (check)
                    for (int k = 1; k <= 3; k++)
                        vkCmdFillBuffer(g.cb, g.bufs[k].id, 0, g.bytes, 0xfacefeedu);
                if (check)
                    g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                g.beginTime();
                for (size_t k = 0; k < passes[m].size(); k++) {
                    if (k)
                        g.sync();
                    g.dispatch(names[passes[m][k]]);
                }
                g.endTime();
                g.readback(3, g.bytes);
                g.submit();
                auto us = g.elapsed();
                test(!memcmp(ref.data(), g.ptr, g.bytes), "filter");
                if (check)
                    cout << s << "," << routes[m] << "," << N << "," << changed << ",0\n";
                else if (r >= 0)
                    cout << s << "," << r << "," << routes[m] << "," << us << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
