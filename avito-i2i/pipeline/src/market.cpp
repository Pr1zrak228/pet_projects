// Index all eligible market items. Metadata use on earlier dates is restricted to the event prefix.
#define main unused_snapshot_entry
#include "base/ct/bridge.cpp"
#undef main
#include <tuple>
struct Live {
    int c, r, i, loc;
};
struct Record {
    int r, i, loc;
    uint16_t f[24];
};
static_assert(sizeof(Record) == 60);
struct Touch {
    int q, id, n, f, age, first;
};
struct Target {
    int q, id;
};
template <class T> void storeRows(string path, const vector<T> &v) {
    ofstream f(path, ios::binary);
    assert(f);
    if (v.size())
        f.write((char *)v.data(), v.size() * sizeof(T));
    assert(f);
}
struct Group : Snapshot {
    vector<int> id;
    vector<Record> all;
    vector<Touch> history;
    Group(vector<E> const &e, int cutoff) : Snapshot(e, cutoff) {
        id.resize(it.size());
        for (auto p : ix)
            id[p.second] = int(uint32_t(p.first));
    }
    void emit(int r, int i, int j, int loc) {
        Item none{};
        auto &x = j < 0 ? none : it[j];
        Record row{r, i, loc, {}};
        int limit = min(600, x.users);
        float volume = 0, weak = 0, fresh = 0, recent = 0, action = 0, durable = 0, latency = 0,
              repeat = 0;
        for (int k = x.off; k < x.off + limit; k++) {
            auto &v = links[inv[k]];
            int count = users[v.u].n;
            volume += log1pf(count);
            weak += count <= 10;
            fresh += v.first >= t - D / 4;
            recent += v.first >= t - D;
            action += (v.last >= t - D / 4) && (v.msg != NONE || v.fav != NONE);
            durable += v.last - v.first >= 3600;
            latency += v.msg != NONE && v.msg - v.first >= 120;
            repeat += v.n > 1 && v.last >= t - D;
        }
        const int times[] = {x.users, x.views, x.f,     x.m,      x.rep, x.n1, x.n6, x.n24,
                             x.m24,   x.f24,   x.delay, x.travel, x.tm,  x.tf, x.ts, x.tm24};
        for (int k = 0; k < 16; k++)
            row.f[k] = min(65535, times[k]);
        row.f[16] = x.users ? min(65534, (t - x.first) / 60) : 65535;
        row.f[17] = x.users ? min(65534, (t - x.last) / 60) : 65535;
        row.f[18] = x.m ? min(65534, (t - x.lastM) / 60) : 65535;
        row.f[19] = int(1000 * volume / max(1, limit));
        row.f[20] = int(weak);
        row.f[21] = int(action);
        row.f[22] = int(durable);
        row.f[23] = int(repeat);
        all.push_back(row);
    }
    void build(const vector<Q> &qs, const vector<int> &rows, const vector<Live> &live, int cat) {
        unordered_set<int> regions;
        for (int k : rows) {
            auto &q = qs[k];
            regions.insert(q.r);
            if (!who.count(q.u))
                continue;
            auto range = users[who.at(q.u)];
            for (int j = range.start; j < range.start + range.n; ++j) {
                auto &v = links[j];
                auto &x = it[v.i];
                if (x.reg != q.r)
                    continue;
                history.push_back({k, id[v.i], v.n, int(v.fav != NONE), t - v.last, t - v.first});
            }
        }
        if (t < 0) {
            for (int j = 0; j < int(it.size()); ++j) {
                auto &x = it[j];
                if (regions.count(x.reg))
                    emit(x.reg, id[j], j, x.loc);
            }
        } else {
            auto start = lower_bound(live.begin(), live.end(), cat,
                                     [](Live a, int cat) { return a.c < cat; });
            for (; start != live.end() && start->c == cat; ++start)
                if (regions.count(start->r))
                    emit(start->r, start->i, lookup(start->r, start->i), start->loc);
        }
        sort(all.begin(), all.end(),
             [](const Record &a, const Record &b) { return tie(a.r, a.i) < tie(b.r, b.i); });
    }
};
int main(int argc, char **argv) {
    assert(argc == 9);
    string raw = argv[1], src = argv[2], dir = argv[3], out = argv[4], mode = argv[8];
    bool audit = mode == "audit", labels = mode == "targets";
    int nth = stoi(argv[5]);
    for (int d = stoi(argv[6]); d >= stoi(argv[7]); --d) {
        const int t = -d * D;
        assert(!labels || t < 0);
        const auto qs = read<Q>(src + "/q" + to_string(d) + ".bin");
        vector<Live> live;
        if (!d)
            live = read<Live>(dir + "/catalog.bin");
        unordered_map<int, vector<int>> jobs;
        for (int j = 0; j < int(qs.size()); ++j)
            jobs[qs[j].c].push_back(j);
        vector<pair<size_t, int>> cats;
        for (auto &g : jobs)
            cats.emplace_back(filesystem::file_size(raw + "/events" + to_string(g.first) + ".dat"),
                              g.first);
        sort(cats.rbegin(), cats.rend());
        auto root = out + "/" + (audit ? "verify" : "snapshot") + to_string(d) + "/";
        filesystem::create_directories(root);
        atomic<int> cursor(0), n(0);
        auto worker = [&]() {
            while (true) {
                int j = cursor++;
                if (j >= int(cats.size()))
                    break;
                int cat = cats[j].second;
                string suffix = to_string(cat) + ".bin";
                auto e = read<E>(raw + "/events" + to_string(cat) + ".dat");
                auto &rows = jobs.at(cat);
                if (labels) {
                    unordered_map<U, int> rev;
                    for (int k : rows)
                        rev.emplace(key(qs[k].u, qs[k].r), k);
                    vector<Target> targets;
                    for (auto &v : e)
                        if (v.k == 2 && v.t >= t && v.t < t + D) {
                            auto p = rev.find(key(v.u, v.r));
                            if (p != rev.end() && qs[p->second].a != v.i)
                                targets.push_back({p->second, v.i});
                        }
                    storeRows(root + "goals" + suffix, targets);
                    n += int(targets.size());
                } else {
                    if (audit)
                        e.erase(remove_if(e.begin(), e.end(), [&](const E &v) { return v.t >= t; }),
                                e.end());
                    Group g(e, t);
                    g.build(qs, rows, live, cat);
                    storeRows(root + "items" + suffix, g.all);
                    storeRows(root + "touch" + suffix, g.history);
                    n += int(g.all.size());
                }
            }
        };
        vector<thread> pool;
        for (int j = 0; j < nth; ++j)
            pool.emplace_back(worker);
        for (auto &x : pool)
            x.join();
        cerr << mode << " day " << d << " rows " << n << endl;
    }
}
