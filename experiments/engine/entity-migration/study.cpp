#include "../cpu.hpp"
#include <condition_variable>
#include <thread>
#include <mutex>
constexpr int N = 65536, T = 16;
struct alignas(64) Item {
    int x, y, z, a, b, c, on;
    int cold[9];
};
struct Experiment {
    vector<Item> objects = vector<Item>(N), ref, initial;
    array<vector<int>, 6> fields;
    vector<int> ids, index, permutation;
    vector<pair<int, int>> commands;
    vector<int> reads, output, expected;
    int active, pairs, samples, method;
    mutex gate;
    condition_variable wake;
    bool stop = false, pending = false;
    thread worker;
    explicit Experiment(string s) {
        initial.resize(N);
        active = s == "sparse" ? N / 64 : s == "dense" ? N * 7 / 8 : N / 2;
        pairs = s == "churn" ? active / 2 : s == "steady" ? 0 : min(128, active / 8);
        samples = s == "reads" ? N / 2 : 256;
        mt19937 rng(s == "repeat" ? 51773 : 18033);
        permutation.resize(N);
        iota(permutation.begin(), permutation.end(), 0);
        shuffle(permutation.begin(), permutation.end(), rng);
        for (int i = 0; i < N; i++) {
            auto &e = initial[permutation[i]];
            e.x = rng() % 8192;
            e.y = rng() % 8192;
            e.z = rng() % 8192;
            e.a = int(rng() % 61) - 30;
            e.b = int(rng() % 61) - 30;
            e.c = int(rng() % 61) - 30;
            e.on = i < active;
        }
        auto order = permutation;
        ref = initial;
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < pairs; j++) {
                auto &left = order[rng() % active], &right = order[active + rng() % (N - active)];
                commands.emplace_back(left, right);
                ref[left].on = 0;
                ref[right].on = 1;
                swap(left, right);
            }
            for (auto &e : ref)
                if (e.on) {
                    e.x += e.a;
                    e.y += e.b;
                    e.z += e.c;
                }
            for (int i = 0; i < samples; i++) {
                int id = int(rng() % N);
                reads.push_back(id);
                expected.push_back(ref[id].x);
            }
        }
        for (auto &v : fields)
            v.resize(N);
        index.resize(N);
        ids.resize(N);
        output.resize(reads.size());
        worker = thread([this] {
            unique_lock<mutex> lk(gate);
            while (true) {
                wake.wait(lk, [&] { return pending || stop; });
                if (stop)
                    return;
                lk.unlock();
                advancePacked(active / 2, active);
                lk.lock();
                pending = false;
                wake.notify_one();
            }
        });
    }
    ~Experiment() {
        {
            lock_guard<mutex> lk(gate);
            stop = true;
        }
        wake.notify_one();
        worker.join();
    }
    void reset() {
        objects = initial;
        ids = permutation;
        for (int i = 0; i < N; i++)
            index[ids[i]] = i;
        load(true);
        fill(output.begin(), output.end(), INT_MIN);
    }
    void load(bool packed) {
        for (int i = 0; i < N; i++) {
            auto &e = initial[packed ? ids[i] : i];
            fields[0][i] = e.x;
            fields[1][i] = e.y;
            fields[2][i] = e.z;
            fields[3][i] = e.a;
            fields[4][i] = e.b;
            fields[5][i] = e.c;
        }
    }
    void advancePacked(int a, int end) {
        for (int f = 0; f < 3; f++) {
            auto p = fields[f].data(), v = fields[f + 3].data();
            int i = a;
            for (; i + 7 < end; i += 8) {
                auto x = _mm256_loadu_si256((__m256i *)(p + i)),
                     y = _mm256_loadu_si256((__m256i *)(v + i));
                _mm256_storeu_si256((__m256i *)(p + i), _mm256_add_epi32(x, y));
            }
            for (; i < end; i++)
                p[i] += v[i];
        }
    }
    void run(int m) {
        method = m;
        if (m == 4)
            load(true);
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < pairs; j++) {
                auto [u, v] = commands[t * pairs + j];
                if (m == 0) {
                    objects[u].on = 0;
                    objects[v].on = 1;
                    continue;
                }
                int a = index[u], b = index[v];
                if (m >= 2)
                    for (auto &column : fields)
                        swap(column[a], column[b]);
                swap(ids[a], ids[b]);
                swap(index[u], index[v]);
            }
            if (m <= 1) {
                int n = m ? active : N;
                for (int i = 0; i < n; i++) {
                    auto &e = objects[m ? ids[i] : i];
                    if (m || e.on) {
                        e.x += e.a;
                        e.y += e.b;
                        e.z += e.c;
                    }
                }
            } else if (m == 3) {
                {
                    lock_guard<mutex> lk(gate);
                    pending = true;
                }
                wake.notify_one();
                advancePacked(0, active / 2);
                unique_lock<mutex> lk(gate);
                wake.wait(lk, [&] { return !pending; });
            } else
                advancePacked(0, active);
            for (int i = t * samples; i < (t + 1) * samples; i++) {
                int id = reads[i];
                output[i] = m >= 2 ? fields[0][index[id]] : objects[id].x;
            }
        }
    }
    pair<int, double> verify() const {
        insist(output == expected, "sparse lookup");
        for (int id = 0; id < N; id++) {
            int a = index[id];
            const auto &e = ref[id];
            insist(ids[a] == id && (method ? int(a < active) : objects[id].on) == e.on, "mapping");
            if (method >= 2) {
                insist(fields[0][a] == e.x && fields[1][a] == e.y && fields[2][a] == e.z &&
                           fields[3][a] == e.a && fields[4][a] == e.b && fields[5][a] == e.c,
                       "components");
            } else
                insist(objects[id].x == e.x && objects[id].y == e.y && objects[id].z == e.z,
                       "positions");
        }
        return {N + int(output.size()), 0};
    }
};
int main(int argc, char **argv) {
    return runSuite<Experiment>(argc, argv,
                                {"steady", "normal", "repeat", "dense", "sparse", "churn", "reads"},
                                {"records", "list", "packed", "two", "convert"});
}
