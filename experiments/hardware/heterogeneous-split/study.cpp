#include "../shadow-reuse/device.hpp"
#include <numeric>

const vector<string> scenes{"short", "grid", "shuffle", "repeat", "dense", "cheapTail", "hardTail"};
const vector<string> methods{"cpu", "gpu", "p1", "p2", "p4", "p8", "p16", "serial"};
// CPU share in units of 1/64. The rest is a contiguous GPU prefix.
const vector<U> shares{64, 0, 1, 2, 4, 8, 16, 4};

U reference(U packed, U limit) {
    int64_t a = int(packed & 65535) - 8192, b = int(packed >> 16) - 6144;
    int64_t x = 0, y = 0;
    auto down = [](int64_t k) { return k >= 0 ? k / 4096 : -((-k + 4095) / 4096); };
    for (U j = 0; j < limit; j++) {
        if (x * x + y * y >= 67108864)
            return j;
        auto tx = a + down(x * x - y * y);
        y = b + down(2 * x * y);
        x = tx;
    }
    return limit;
}
void avx(const U *p, U *out, U start, U limit) {
    auto i32 = [](int k) { return _mm256_set1_epi32(k); };
    auto zero = i32(0);
    for (U j = start; j < N; j += 8) {
        auto v = _mm256_loadu_si256((const __m256i *)(p + j));
        auto a = _mm256_sub_epi32(_mm256_and_si256(v, i32(65535)), i32(8192));
        auto b = _mm256_sub_epi32(_mm256_srli_epi32(v, 16), i32(6144));
        auto x = zero, y = zero, count = zero, live = i32(-1);
        for (U k = 0; k < limit; k++) {
            auto xx = _mm256_mullo_epi32(x, x), yy = _mm256_mullo_epi32(y, y);
            live =
                _mm256_and_si256(live, _mm256_cmpgt_epi32(i32(67108864), _mm256_add_epi32(xx, yy)));
            if (_mm256_testz_si256(live, live))
                break;
            count = _mm256_sub_epi32(count, live);
            y = _mm256_add_epi32(b, _mm256_srai_epi32(_mm256_mullo_epi32(x, y), 11));
            x = _mm256_add_epi32(a, _mm256_srai_epi32(_mm256_sub_epi32(xx, yy), 12));
        }
        _mm256_storeu_si256((__m256i *)(out + j), count);
    }
}
void launch(Device &g, const U *p, U n, U limit) {
    g.start();
    // Upload from the second half of the mapped region. Read back to the first.
    g.upload(0, N, p, n);
    g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    g.bind(0, limit + 1);
    vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at("escape"));
    vkCmdDispatch(g.cb, n / 128, 1, 1);
    g.readback(3, n * sizeof(U));
    ok(vkEndCommandBuffer(g.cb));
    VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    info.commandBufferCount = 1;
    info.pCommandBuffers = &g.cb;
    ok(vkQueueSubmit(g.queue, 1, &info, {}));
}
int main(int argc, char **argv) try {
    string cmd = argv[1];
    bool check = cmd == "check", stats = cmd == "stats";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(1, {"escape"}, 1, stats);
    if (stats)
        return 0;
    cout << setprecision(12)
         << (check ? "case,method,cpu_points,cpu_iters,all_iters,errors\n"
                   : "case,round,method,us\n");
    mt19937 rng(81123 + (check ? 0 : stoul(argv[2])));
    auto cases = scenes;
    vector<int> jobs(methods.size());
    iota(jobs.begin(), jobs.end(), 0);
    shuffle(cases.begin(), cases.end(), rng);
    for (auto s : cases) {
        U limit = s == "short" ? 4 : 96;
        vector<U> p(N), out(N), ref(N);
        mt19937 gen(s == "repeat" ? 94017 : 12485);
        for (U i = 0; i < N; i++)
            p[i] = ((i % 512) * 24) | (((i / 512) * 48) << 16);
        if (s != "grid")
            shuffle(p.begin(), p.end(), gen);
        for (U i = 0; i < N; i++) {
            if (s == "dense" || (s == "hardTail" && i >= 7 * N / 8))
                p[i] = (7936 + gen() % 512) | ((5888 + gen() % 512) << 16);
            if (s == "cheapTail" && i >= 7 * N / 8)
                p[i] = (gen() % 512) | ((gen() % 512) << 16);
            ref[i] = reference(p[i], limit);
        }
        for (int r = check ? 0 : -2; r < (check ? 1 : 5); r++) {
            shuffle(jobs.begin(), jobs.end(), rng);
            for (auto m : jobs) {
                fill(out.begin(), out.end(), ~0u);
                U n = N - shares[m] * (N / 64);
                auto t = chrono::steady_clock::now();
                if (n)
                    launch(g, p.data(), n, limit);
                if (n && methods[m] == "serial")
                    ok(vkQueueWaitIdle(g.queue));
                if (n < N)
                    avx(p.data(), out.data(), n, limit);
                if (n) {
                    if (methods[m] != "serial")
                        ok(vkQueueWaitIdle(g.queue));
                    memcpy(out.data(), g.ptr, n * sizeof(U));
                }
                double us =
                    chrono::duration<double, micro>(chrono::steady_clock::now() - t).count();
                test(out == ref, "incorrect escape counts");
                if (check)
                    cout << s << "," << methods[m] << "," << N - n << ","
                         << accumulate(ref.begin() + n, ref.end(), 0u) << ","
                         << accumulate(ref.begin(), ref.end(), 0u) << ",0\n";
                else if (r >= 0)
                    cout << s << "," << r << "," << methods[m] << "," << us << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
