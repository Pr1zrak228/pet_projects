// Exact DCG. Only tuning dates enter this file, and all rows have nonzero IDCG.
#include <vector>
#include <cmath>
#include <thread>
#include <iostream>
#include <fstream>
#include <atomic>
#include <cassert>
#include <algorithm>
#include <array>
using namespace std;
const int P = 132;
int main(int argc, char **argv) {
    assert(argc == 8);
    int n = stoi(argv[1]), gates = stoi(argv[2]), npol = stoi(argv[3]), threads = stoi(argv[4]);
    size_t width = 2 + gates + P * 7;
    vector<double> data(n * width), pol(npol * 5), ans(npol);
    ifstream f(argv[5], ios::binary), fp(argv[6], ios::binary);
    f.read((char *)data.data(), data.size() * 8);
    fp.read((char *)pol.data(), pol.size() * 8);
    assert(f && fp);
    double discount[10];
    for (int i = 0; i < 10; i++)
        discount[i] = 1 / log2(i + 2.);
    atomic<int> cursor(0);
    auto worker = [&]() {
        while (true) {
            int i = cursor++;
            if (i >= npol)
                break;
            auto p = &pol[i * 5];
            int gate = int(p[0]);
            double r = p[1], d = p[2], m = p[3], cost = p[4], alpha = 1 - r - d - m;
            double scores[P], sum = 0.;
            for (int k = 0; k < n; k++) {
                auto a = &data[width * k];
                int cnt = int(a[1]);
                auto b = a + 2 + gates;
                auto cross = b + P, tower = cross + P, tr = tower + P, din = tr + P, mt = din + P,
                     y = mt + P;
                double c = a[2 + gate];
                for (int j = 0; j < cnt; j++) {
                    double x = b[j] + (c - .75) * cross[j];
                    if (c == 0)
                        x -= .15 * tower[j];
                    double z = alpha * x;
                    if (r)
                        z += r * tr[j];
                    if (d)
                        z += d * din[j];
                    if (m)
                        z += m * mt[j];
                    scores[j] = z;
                }
                if (c == 0)
                    scores[0] = 1e15;
                if (r > 0 && cnt == 100) {
                    cnt = P;
                    for (int j = 100; j < P; ++j) {
                        double val = (1 - d - m) * tr[j] - cost;
                        if (d)
                            val += d * din[j];
                        if (m)
                            val += m * mt[j];
                        scores[j] = val;
                    }
                }
                double hit = 0.;
                for (int j = 0; j < cnt; j++)
                    if (y[j] > 0 && scores[j] > -1.e7) {
                        int rank = 0;
                        for (int l = 0; l < cnt && rank < 10; l++)
                            rank += scores[l] > scores[j] || (scores[l] == scores[j] && l < j);
                        if (rank < 10)
                            hit += discount[rank];
                    }
                sum += hit * a[0];
            }
            ans[i] = sum;
        }
    };
    vector<thread> w;
    for (int i = 0; i < threads; i++)
        w.emplace_back(worker);
    for (auto &th : w)
        th.join();
    ofstream out(argv[7], ios::binary);
    out.write((char *)ans.data(), ans.size() * 8);
}
