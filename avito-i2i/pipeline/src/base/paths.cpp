// Reuse the tested prefix index. Query rows contain only market, buyer, anchor and graph IDs.
#define main unused_bridge_entry
#include "ct/bridge.cpp"
#undef main
#include <cstring>
#include <tuple>
constexpr int S = 40, P = 132, A = 18, B = 44;
struct Row {
    int n, id[P];
    float h[S][A], x[P][B];
    unsigned char aff[P][S][2];
};
static_assert(sizeof(Row) == (1 + P + S * A + P * B) * 4 + 2 * P * S);
struct Msg {
    int u, i;
};
struct Live {
    int c, r, i;
};
struct Neigh {
    int stamp = -1;
    U mask = 0;
    float weight = 0, out = 0, m = 0, near = 0, strong = 0;
    int latest = NONE, n = 0;
};
struct Active {
    int d;
    unordered_set<U> old;
    vector<Live> live;
    explicit Active(string dir, int day) : d(day) {
        auto a = read<Msg>(dir + "/contact" + to_string(d) + ".bin");
        old.reserve(a.size());
        for (auto v : a)
            old.emplace(key(v.u, v.i));
        if (!d)
            live = read<Live>(dir + "/live0.bin");
    }
    bool ok(const Q &q, int id) const {
        if (q.a == id || old.count(key(q.u, id)))
            return false;
        if (d)
            return true;
        Live v{q.c, q.r, id};
        return binary_search(live.begin(), live.end(), v, [](Live a, Live b) {
            return tie(a.c, a.r, a.i) < tie(b.c, b.r, b.i);
        });
    }
};
template <size_t n> void setf(float (&dest)[n], initializer_list<float> values) {
    assert(values.size() == n);
    copy(values.begin(), values.end(), dest);
}
float age(int t, int s) { return s == NONE ? 10000000.f : float(max(0, t - s)); }
float rec(int t, int s, float scale) { return s == NONE ? 0.f : 1.f / (1 + abs(t - s) / scale); }
struct Search : Snapshot {
    vector<int> ids, grouped;
    vector<Neigh> neigh;
    vector<float> coarse;
    const Active &active;
    Search(vector<E> const &e, int t, const Active &a) : Snapshot(e, t), active(a) {
        ids.resize(it.size());
        coarse.assign(it.size(), 0);
        for (auto &kv : ix)
            ids[kv.second] = int(uint32_t(kv.first));
        neigh.resize(users.size());
        grouped.resize(links.size());
        iota(grouped.begin(), grouped.end(), 0);
        for (auto r : users)
            if (r.n > 64) {
                sort(grouped.begin() + r.start, grouped.begin() + r.start + r.n, [&](int a, int b) {
                    const Link &x = links[a], &y = links[b];
                    int i = it[x.i].reg, j = it[y.i].reg;
                    return i != j ? i < j : (x.last != y.last ? x.last > y.last : a < b);
                });
            }
    }
    void build(const Q &q, int stamp, int fd) {
        Row row{};
        row.n = q.n;
        copy(q.id, q.id + q.n, row.id);
        int u = who.count(q.u) ? who.at(q.u) : -1;
        int anchor = lookup(q.r, q.a);
        unordered_map<int, int> local;
        vector<int> seq;
        if (u >= 0) {
            auto r = users[u];
            for (int j = r.start; j < r.start + r.n; ++j) {
                auto &v = links[j];
                seq.push_back(j);
                if (it[v.i].reg == q.r)
                    local.emplace(v.i, j);
            }
        }
        auto bytime = [&](int a, int b) {
            return links[a].last == links[b].last ? a < b : links[a].last > links[b].last;
        };
        partial_sort(seq.begin(), seq.begin() + min<int>(S, seq.size()), seq.end(), bytime);
        if (seq.size() > S)
            seq.resize(S);
        vector<int> peer;
        float weight[S] = {};
        for (int j = 0; j < int(seq.size()); j++) {
            auto &v = links[seq[j]];
            auto &x = it[v.i];
            float r = rec(t, v.last, D / 4.f);
            bool away = x.reg != q.r;
            setf(row.h[j],
                 {1.f, float(away), float(v.i == anchor), float(v.n), float(v.fav != NONE),
                  float(v.msg != NONE), age(t, v.last), age(t, v.first), float(v.last - v.first),
                  float(x.users), float(x.f), float(x.m), (x.m + .5f) / (x.users + 12.f),
                  (x.f + .5f) / (x.users + 10.f), age(t, x.first), float(x.n24),
                  float(j ? links[seq[j - 1]].last - v.last : t - v.last),
                  float(j && it[links[seq[j - 1]].i].reg != x.reg)});
            weight[j] = v.intent() * (.2f + .8f * r) / sqrtf(2.f + x.users);
            for (int k = x.off; k < x.off + min(500, x.users); k++) {
                const Link &b = links[inv[k]];
                if (b.u == u)
                    continue;
                auto &p = neigh[b.u];
                if (p.stamp != stamp) {
                    p = Neigh{};
                    p.stamp = stamp;
                    peer.push_back(b.u);
                }
                p.mask |= U(1) << j;
                float z = weight[j] * b.intent() * (.3f + .7f * rec(t, b.last, 3.f * D)) /
                          sqrtf(5.f + users[b.u].n);
                p.weight += z;
                p.strong = max(p.strong, z);
                p.out += z * away;
                p.m += z * (v.msg != NONE);
                p.latest = max(p.latest, b.last);
                p.near += z * rec(v.last, b.last, 3600);
                p.n++;
            }
        }
        auto priority = [&](int j) {
            auto &p = neigh[j];
            return p.weight * (1 + .3f * p.n) + p.out * .6f;
        };
        if (peer.size() > 200) {
            partial_sort(peer.begin(), peer.begin() + 200, peer.end(), [&](int a, int b) {
                float x = priority(a), y = priority(b);
                return x == y ? a < b : x > y;
            });
            peer.resize(200);
        }
        vector<int> touched;
        for (int j : peer) {
            auto r = users[j];
            auto &p = neigh[j];
            int start = r.start, end = start + r.n;
            if (r.n > 64) {
                start = lower_bound(grouped.begin() + start, grouped.begin() + end, q.r,
                                    [&](int k, int reg) { return it[links[k].i].reg < reg; }) -
                        grouped.begin();
                end = min(end, start + 80);
            }
            float w = priority(j);
            for (int b = start; b < end; ++b) {
                auto &v = links[grouped[b]];
                auto &x = it[v.i];
                if (x.reg != q.r) {
                    if (r.n > 64)
                        break;
                    continue;
                }
                float &s = coarse[v.i];
                if (!s)
                    touched.push_back(v.i);
                s += w * v.intent() * (.25f + rec(v.last, p.latest, D / 8.f)) *
                     (.4f + rec(t, v.last, 2 * D));
            }
        }
        unordered_set<int> in(row.id, row.id + row.n);
        vector<pair<float, int>> pool;
        pool.reserve(touched.size());
        for (int i : touched) {
            auto &x = it[i];
            int id = ids[i];
            float z = coarse[i];
            coarse[i] = 0;
            if (id == q.a || in.count(id))
                continue;
            float score = z * (1.f + 8.f * (x.m + .25f) / (x.users + 12.f)) / sqrtf(x.users + 5.f);
            pool.emplace_back(-score, id);
        }
        int takeN = min(96, int(pool.size()));
        partial_sort(pool.begin(), pool.begin() + takeN, pool.end());
        for (int j = 0; j < takeN && row.n < P && row.n >= 100; ++j) {
            int id = pool[j].second;
            if (active.ok(q, id))
                row.id[row.n++] = id;
        }
        for (int c = 0; c < row.n; c++) {
            int i = lookup(q.r, row.id[c]);
            Item blank{};
            auto &x = i < 0 ? blank : it[i];
            bool own = local.count(i);
            Link empty{-1, -1, NONE, NONE};
            auto &me = own ? links[local.at(i)] : empty;
            float sums[S] = {}, msg[S] = {};
            float co = 0, peak = 0, n2 = 0, step = 0, num = 0, outs = 0, msgs = 0, fav = 0,
                  similar = 0;
            float next = 0, hot = 0, mseed = 0, close = 0, peakout = 0, maxcnt = 0, first = 0,
                  common = 0;
            for (int j = x.off; j < x.off + min(500, x.users); j++) {
                auto &v = links[inv[j]];
                auto &p = neigh[v.u];
                if (p.stamp != stamp)
                    continue;
                U mask = p.mask;
                // Do not count a previously visited candidate as its own neighbour.
                for (int k = 0; k < int(seq.size()); k++)
                    if (links[seq[k]].i == i) {
                        mask &= ~(U(1) << k);
                        break;
                    }
                if (!mask)
                    continue;
                float z = p.weight * v.intent(), m = (v.msg != NONE);
                float lag = rec(v.first, p.latest, 3600);
                co += z;
                peak = max(peak, z);
                num++;
                maxcnt = max(maxcnt, float(p.n));
                similar += z * p.n;
                outs += p.out * v.intent();
                msgs += m * p.weight;
                fav += (v.fav != NONE) * p.weight;
                peakout = max(peakout, p.out * v.intent());
                mseed += p.m * v.intent();
                next += z * (v.first >= p.latest) * lag;
                close += lag * z;
                hot += rec(t, v.last, D) * z;
                first += z * rec(v.first, p.latest, 120);
                common += p.near * v.intent();
                n2 += p.n > 1;
                step += z * (v.msg != NONE && v.msg >= p.latest) * rec(v.msg, p.latest, 6 * 3600);
                while (mask) {
                    int k = __builtin_ctzll(mask);
                    mask &= mask - 1;
                    float a = v.intent() / sqrtf(3.f + users[v.u].n);
                    sums[k] += a;
                    msg[k] += a * m;
                }
            }
            float adj = x.users + 1.f;
            setf(row.x[c], {float(x.users),
                            float(x.views),
                            float(x.f),
                            float(x.m),
                            float(x.n1),
                            float(x.n6),
                            float(x.n24),
                            float(x.m24),
                            float(x.f24),
                            age(t, x.first),
                            age(t, x.last),
                            age(t, x.lastM),
                            float(x.rep),
                            float(x.delay),
                            (x.m + .5f) / (adj + 12),
                            (x.f + .5f) / (adj + 10),
                            float(x.travel),
                            float(x.tm),
                            float(x.tf),
                            float(own),
                            float(me.n),
                            float(me.fav != NONE),
                            age(t, me.last),
                            age(t, me.first),
                            age(t, me.fav),
                            float(i >= 0 && anchor >= 0 && x.loc == it[anchor].loc),
                            num,
                            n2,
                            maxcnt,
                            co,
                            peak,
                            similar,
                            outs,
                            msgs,
                            fav,
                            hot,
                            next,
                            close,
                            first,
                            step,
                            common,
                            mseed,
                            peakout,
                            co / sqrtf(adj)});
            for (int k = 0; k < int(seq.size()); ++k) {
                auto &v = links[seq[k]];
                auto &seed = it[v.i];
                float scale = 1.f / sqrtf(adj * (seed.users + 1));
                row.aff[c][k][0] = int(min(255.f, roundf(32 * log1pf(1000 * sums[k] * scale))));
                row.aff[c][k][1] = int(min(63.f, roundf(12 * log1pf(1000 * msg[k] * scale)))) +
                                   64 * (v.i == i) +
                                   128 * (i >= 0 && x.reg == seed.reg && x.loc == seed.loc);
            }
        }
        assert(pwrite(fd, &row, sizeof(row), off_t(stamp) * sizeof(row)) == ssize_t(sizeof(row)));
    }
};
#ifndef ONLY_LABEL
int main(int argc, char **argv) {
    assert(argc >= 8);
    string raw = argv[1], src = argv[2], dir = argv[3], out = argv[4];
    int threads = stoi(argv[5]), hi = stoi(argv[6]), lo = stoi(argv[7]);
    bool audit = argc > 8;
    for (int d = hi; d >= lo; --d) {
        int t = -d * D;
        auto qs = read<Q>(src + "/q" + to_string(d) + ".bin");
        Active a(dir, d);
        unordered_map<int, vector<int>> byCat;
        for (int j = 0; j < int(qs.size()); ++j)
            byCat[qs[j].c].push_back(j);
        vector<pair<size_t, int>> jobs;
        for (auto &g : byCat)
            jobs.emplace_back(filesystem::file_size(raw + "/events" + to_string(g.first) + ".dat"),
                              g.first);
        sort(jobs.rbegin(), jobs.rend());
        string file = out + (audit ? "/audit" : "/path") + to_string(d) + ".bin";
        int fd = open(file.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        assert(fd >= 0);
        atomic<int> pos(0), count(0);
        auto work = [&]() {
            while (true) {
                int j = pos++;
                if (j >= int(jobs.size()))
                    break;
                int cat = jobs[j].second;
                auto e = read<E>(raw + "/events" + to_string(cat) + ".dat");
                if (audit)
                    e.erase(remove_if(e.begin(), e.end(), [&](const E &x) { return x.t >= t; }),
                            e.end());
                Search g(e, t, a);
                for (auto k : byCat.at(cat)) {
                    g.build(qs[k], k, fd);
                    ++count;
                }
            }
        };
        vector<thread> pool;
        for (int j = 0; j < threads; j++)
            pool.emplace_back(work);
        for (auto &x : pool)
            x.join();
        close(fd);
        assert(count == int(qs.size()));
        cerr << "day " << d << " rows " << count << " bytes each " << sizeof(Row) << endl;
    }
}

#endif
