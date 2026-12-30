// Included after a study defines its methods, fixtures, sizes and Reference.
#pragma once
int main(int argc, char **argv) try {
    test(argc >= 2, "check, stats or run <seed>");
    string action = argv[1];
    bool check = action == "check", stats = action == "stats";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    constexpr VkDeviceSize bytes = 4 * K;
    constexpr VkDeviceSize inputs = 4ull * inputWords;
    Device g(1, methods, 1, stats, {}, false, {inputs, 16, 16, bytes, max(bytes, inputs), 16});
    if (stats)
        return 0;
    test(check || (argc == 3 && action == "run"), "arguments");
    cout << setprecision(12);
    if (check)
        cout << checkColumns << "\n";
    else
        cout << "case,round,method,us\n";
    mt19937 gen(check ? 0 : 1138 + stoul(argv[2]));
    vector<int> order;
    for (int i = 0; i < int(labels.size()); ++i)
        order.push_back(i);
    if (!check)
        shuffle(order.begin(), order.end(), gen);
    for (int sc : order) {
        auto input = generate(sc);
        test(input.size() * sizeof(input[0]) == inputs, "input length");
        g.start();
        g.upload(0, 0, input.data(), inputWords);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
        auto issue = [&](string m, bool heat) {
            if (heat) {
                g.start();
                g.bind();
                for (int w = 0; w < 12; w++) {
                    g.dispatch(methods.front());
                    g.sync();
                }
                g.submit();
            }
            g.start();
            g.bind();
            g.beginTime();
            g.dispatch(m);
            g.endTime();
            g.readback(3, bytes);
            g.submit();
            return g.elapsed();
        };
        auto jobs = methods;
        if (check) {
            Reference exact(input);
            for (auto m : jobs) {
                issue(m, false);
                exact.check(sc, m, (float *)g.ptr);
            }
        } else {
            map<string, vector<float>> cached;
            for (auto m : jobs) {
                issue(m, false);
                float *v = (float *)g.ptr;
                cached[m].assign(v, v + K);
            }
            for (int r = -2; r < 5; r++) {
                shuffle(jobs.begin(), jobs.end(), gen);
                for (auto m : jobs) {
                    double us = issue(m, true);
                    test(memcmp(cached[m].data(), g.ptr, bytes) == 0, "unstable GPU results");
                    if (r >= 0)
                        cout << labels[sc] << "," << r << "," << m << "," << us << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
