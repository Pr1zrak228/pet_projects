// Labels are a separate pass with read-only access to already generated lists.
#define ONLY_LABEL
#include "paths.cpp"
#undef main
struct Label {
    unsigned char hit[P][4];
};
int main(int argc, char **argv) {
    assert(argc == 6);
    string raw = argv[1], src = argv[2], out = argv[3];
    int older = stoi(argv[4]), newer = stoi(argv[5]);
    assert(newer >= 1);
    for (int d = older; d >= newer; --d) {
        int t = -d * D;
        auto qs = read<Q>(src + "/q" + to_string(d) + ".bin");
        auto rows = read<Row>(out + "/path" + to_string(d) + ".bin");
        assert(rows.size() == qs.size());
        vector<Label> labels(qs.size());
        unordered_map<int, unordered_map<U, int>> by;
        for (int i = 0; i < int(qs.size()); ++i) {
            auto &q = qs[i];
            assert(by[q.c].emplace(key(q.u, q.r), i).second);
        }
        for (auto &g : by) {
            auto es = read<E>(raw + "/events" + to_string(g.first) + ".dat");
            vector<int> next(qs.size(), 0);
            for (auto &e : es) {
                if (e.t < t || e.t >= t + D)
                    continue;
                auto it = g.second.find(key(e.u, e.r));
                if (it == g.second.end())
                    continue;
                int b = it->second;
                auto &r = rows[b];
                bool first = e.k == 0 && next[b]++ == 0;
                int j = find(r.id, r.id + r.n, e.i) - r.id;
                if (j == r.n)
                    continue;
                auto &lab = labels[b].hit[j];
                if (e.k == 2)
                    lab[0] = 1;
                if (e.k == 1)
                    lab[1] = 1;
                if (e.k == 0) {
                    lab[2] = min(2, int(lab[2]) + 1);
                    if (first)
                        lab[3] = 1;
                }
            }
        }
        for (int i = 0; i < int(rows.size()); i++)
            for (int j = 0; j < rows[i].n; j++) {
                auto &v = labels[i].hit[j][2];
                v = v > 1 || (v > 0 && rows[i].x[j][20] > 0);
            }
        ofstream f(out + "/labels" + to_string(d) + ".bin", ios::binary);
        f.write((char *)labels.data(), sizeof(Label) * labels.size());
        assert(f);
        cerr << "labels " << d << " " << labels.size() << endl;
    }
}
