#include "gpu.hpp"
using Clock = chrono::steady_clock;
using Plans = array<Batch, frames + 1>;
static volatile uint64_t guard79;
void build(const Route &route, U m, Plans &p) {
    for (U t = 0; t <= frames; ++t)
        p[t].prepare(route, t, m);
}
void check(Atlas79 &gpu) {
    cout << "case,method,frames,pixels,rects,wrong,peak\n";
    for (auto &f : tests79) {
#ifdef HOLDOUT
        Route route(f, 100);
#else
        Route route(f, 0);
#endif
        Plans reference;
        build(route, Full, reference);
#ifdef HOLDOUT
        for (U m : {Full, Previous, Split, Cost, Current, SkipReset}) {
            if (m >= Current && m != Cost && f.label != "handoff")
                continue;
#else
        for (U m = 0; m <= SkipReset; m++) {
            if (m == SkipReset && f.label != "reassign")
                continue;
            if (m == Current && f.label != "depart" && f.label != "rush")
                continue;
#endif
            Plans p;
            build(route, m, p);
            uint64_t wrong = 0, pixels = 0, rects = 0;
            U peak = 0;
            gpu.start();
            gpu.init(gpu.reference);
            gpu.init(gpu.result);
            gpu.record(gpu.reference, route, 0, reference[0]);
            gpu.record(gpu.result, route, 0, p[0]);
            gpu.submit();
            for (U t = 1; t <= frames; t++) {
                gpu.start();
                gpu.record(gpu.reference, route, t, reference[t]);
                gpu.record(gpu.result, route, t, p[t]);
                U missed = gpu.mismatches();
                peak = max(peak, missed);
                wrong += missed;
                rects += p[t].copies.size();
                pixels += p[t].pixels;
            }
            cout << f.label << ',' << methods[m] << ',' << frames << ',' << pixels << ',' << rects
                 << ',' << wrong << ',' << peak << endl;
            test((m == Current || m == SkipReset) ? wrong > 0 : wrong == 0, "depth check");
        }
    }
}
void run(Atlas79 &gpu, U launch) {
    mt19937 gen(3841 + launch);
    vector<U> inputs(tests79.size()), order = {Full, Both, Previous, Split, Aligned};
#ifdef HOLDOUT
    order = {Full, Previous, Split, Cost};
    launch += 100;
#endif
    iota(inputs.begin(), inputs.end(), 0);
    shuffle(inputs.begin(), inputs.end(), gen);
    cout << "case,round,method,us,plan_us,record_us,pixels,rects\n";
    for (U id : inputs) {
        Route route(tests79[id], launch + 1);
        gpu.start();
        gpu.init(gpu.result);
        gpu.submit();
        Plans p;
        for (auto &q : p)
            q.copies.reserve(route.f.faces * maxParts);
        for (int k = -2; k < 9; k++) {
            shuffle(order.begin(), order.end(), gen);
            for (U method : order) {
                build(route, method, p);
                auto a = Clock::now();
                constexpr U repeats = 32;
                for (U j = 0; j < repeats; ++j)
                    for (U t = 1; t <= frames; ++t) {
                        p[t].prepare(route, t, method);
                        guard79 = p[t].pixels + p[t].copies.size();
                    }
                double plan =
                    chrono::duration<double, micro>(Clock::now() - a).count() / (repeats * frames);
                gpu.start();
                gpu.record(gpu.result, route, 0, p[0]);
                gpu.submit();
#ifdef HOLDOUT
                double rec = 0, us = 0;
                for (U t = 1; t <= frames; t++) {
                    gpu.start();
                    gpu.beginTime();
                    auto b = Clock::now();
                    gpu.record(gpu.result, route, t, p[t]);
                    rec += chrono::duration<double, micro>(Clock::now() - b).count() / frames;
                    gpu.endTime();
                    gpu.submit();
                    us += gpu.elapsed() / frames;
                }
#else
                gpu.start();
                gpu.beginTime();
                auto b = Clock::now();
                for (U t = 1; t <= frames; ++t)
                    gpu.record(gpu.result, route, t, p[t]);
                double rec = chrono::duration<double, micro>(Clock::now() - b).count() / frames;
                gpu.endTime();
                gpu.submit();
                double us = gpu.elapsed() / frames;
#endif
                if (k >= 0) {
                    uint64_t pixels = 0, rects = 0;
                    for (U t = 1; t <= frames; t++) {
                        pixels += p[t].pixels;
                        rects += p[t].copies.size();
                    }
                    cout << route.f.label << ',' << k << ',' << methods[method] << ',' << us << ','
                         << plan << ',' << rec << ',' << pixels << ',' << rects << '\n';
                }
            }
        }
    }
}
int main(int argc, char **argv) try {
    test(argc >= 2, "check or run SEED");
    cout << setprecision(12);
    Atlas79 gpu;
    if (string(argv[1]) == "check")
        check(gpu);
    else if (string(argv[1]) == "run" && argc == 3)
        run(gpu, U(stoul(argv[2])));
    else
        throw runtime_error("check or run SEED");
    return 0;
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
}
