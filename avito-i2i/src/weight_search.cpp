// Exact binary NDCG@10 for the calibration grid, with stable tie breaking.
#include <thread>
#include <atomic>
#include <cmath>
#include <vector>
#include <cassert>
#include <fstream>
using namespace std;
constexpr int P = 148, L = 132;
int main(int argc, char **argv) {
    assert(argc == 7);
    int n = stoi(argv[1]), m = stoi(argv[2]), threads = stoi(argv[3]);
    vector<double> data(n * (1 + P * 7)), pol(m * 6), out(m);
    ifstream a(argv[4], ios::binary), b(argv[5], ios::binary);
    a.read((char *)data.data(), data.size() * 8);
    b.read((char *)pol.data(), pol.size() * 8);
    assert(a && b);
    double discount[10];
    for (int i = 0; i < 10; i++)
        discount[i] = 1 / log2(2 + i);
    atomic<int> cursor(0);
    auto worker = [&]() {
        while (true) {
            int k = cursor++;
            if (k >= m)
                break;
            auto w = pol.data() + 6 * k;
            double sum = 0, score[P];
            int last = w[2] ? P : L;
            for (int r = 0; r < n; r++) {
                auto base = data.data() + r * (1 + 7 * P) + 1;
                const auto R = base + P, S = R + P, F = S + P, N = F + P, T = N + P, y = T + P;
                for (int j = 0; j < L; j++)
                    score[j] = base[j] + w[0] * R[j] + w[1] * S[j] + w[2] * F[j] + w[3] * N[j] +
                               w[4] * T[j];
                for (int j = L; j < last; j++)
                    score[j] = base[j] + F[j] + w[5];
                for (int j = 0; j < last; j++)
                    if (y[j] > 0) {
                        int rank = 0;
                        for (int t = 0; t < last && rank < 10; ++t)
                            rank += (score[t] > score[j] || (score[t] == score[j] && t < j));
                        if (rank < 10)
                            sum += discount[rank] * base[-1];
                    }
            }
            out[k] = sum;
        }
    };
    vector<thread> pool;
    for (int i = 0; i < threads; i++)
        pool.emplace_back(worker);
    for (auto &t : pool)
        t.join();
    ofstream f(argv[6], ios::binary);
    f.write((char *)out.data(), out.size() * 8);
    assert(f);
}
