// Temporal features. Process one microcategory and cutoff at a time.
// Query input is (microcat,region,buyer,anchor,n,100 ids). No label interface.
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
using namespace std;
using U = uint64_t;
constexpr int D = 86400, NONE = -10000000, K = 100;
U key(int r, int i) { return (U(uint32_t(r)) << 32) | uint32_t(i); }
struct E {
    int u, i, t, r, loc, k;
};
struct Q {
    int c, r, u, a, n, id[K];
};
template <class T> vector<T> read(const string &file) {
    ifstream f(file, ios::binary | ios::ate);
    assert(f);
    size_t n = f.tellg();
    assert(n % sizeof(T) == 0);
    f.seekg(0);
    vector<T> a(n / sizeof(T));
    if (n)
        f.read((char *)a.data(), n);
    assert(f);
    return a;
}
struct Item {
    int reg = 0, loc = 0, first = 0, last = NONE, users = 0, f = 0, m = 0, views = 0, rep = 0;
    int n1 = 0, n6 = 0, n24 = 0, m24 = 0, f24 = 0, lastM = NONE, delay = 0;
    int travel = 0, tf = 0, tm = 0, ts = 0, tm24 = 0, lastLink = -1, off = 0;
};
struct Link {
    int u, i, first, last, view = NONE, fav = NONE, msg = NONE, n = 0;
    float intent() const {
        return 1.f + .7f * (fav != NONE) + 1.3f * (msg != NONE) + .14f * min(4, n);
    }
};
struct Range {
    int start, n;
};
struct Peer {
    int stamp = -1, num = 0, recent = NONE, earliest = 0;
    float w = 0, m = 0, f = 0, hot = 0, peak = 0;
};
struct Pref {
    int n = 0, m = 0, f = 0, n6 = 0, n24 = 0, last = NONE, lm = NONE, lf = NONE, rep = 0, first = 0;
    float vol = 0, conv = 0, fav = 0, age = 0, mvol = 0, mconv = 0;
    void add(const Link &a, const Item &x, int t) {
        ++n;
        m += a.msg != NONE;
        f += a.fav != NONE;
        rep += a.n >= 2;
        last = max(last, a.last);
        lm = max(lm, a.msg);
        lf = max(lf, a.fav);
        first = min(first, a.first);
        n6 += a.last >= t - D / 4;
        n24 += a.last >= t - D;
        float v = log1pf(x.users), c = (x.m + .5f) / (x.users + 15.f);
        vol += v;
        conv += c;
        fav += (x.f + .5f) / (x.users + 10.f);
        age += log1pf(float(t - x.first) / 3600);
        if (a.msg != NONE) {
            mvol += v;
            mconv += c;
        }
    }
};
const string fields =
    "n f m repeated n6 n24 age last lm lf vol conv fr listing_age contact_vol contact_cr "
    "an af am a_age a_users a_msgs a_favs a_first "
    "outside of om orep o6 o24 oage olast olm olf ovol oconv ofr olisting_age ocontact_vol "
    "ocontact_cr "
    "nregions switches other_recent other_message_recent other_favorite_recent lead_region "
    "outside_share recent_share prior_moves";
const string items =
    "iu iv ifav im irep i1 i6 i24 im24 if24 ifirst ilast ilm idelayed icr ifr irepeat iavg irecent "
    "seen views fav since_seen since_first since_fav span same_loc "
    "trav travel_fav travel_msg travel_sessions travel_m24 travel_share travel_conversion "
    "travel_favrate mobile_contact "
    "co_count co_sum co_max co_norm co_msg co_fav co_ourmsg co_ourfav co_recent co_close co_next "
    "co_prev co_after_msg co_delay co_cos co_rate co_peak co_share "
    "later later_fav later_msg in_between next_time prev_time before_switch after_switch "
    "last_other_gap "
    "vol_dist cr_dist fav_dist age_dist msg_vol_dist msg_cr_dist";
int width(const string &s) { return int(count(s.begin(), s.end(), ' ')) + 1; }
const int W = width(fields), L = width(items);
void emit(vector<float> &z, const Pref &p, int t) {
    int n = max(1, p.n);
    z.insert(z.end(),
             {float(p.n), float(p.f), float(p.m), float(p.rep), float(p.n6), float(p.n24),
              float(t - p.first), float(t - p.last), float(t - p.lm), float(t - p.lf), p.vol / n,
              p.conv / n, p.fav / n, p.age / n, (p.mvol + 2 * p.vol / n) / (2 + p.m),
              (p.mconv + 2 * p.conv / n) / (2 + p.m)});
}
struct Snapshot {
    int t;
    vector<Item> it;
    vector<Link> links;
    vector<Range> users;
    vector<int> inv;
    unordered_map<int, int> who;
    unordered_map<U, int> ix;
    vector<Peer> peers;
    Snapshot(const vector<E> &events, int cutoff) : t(cutoff) {
        ix.reserve(events.size() / 5);
        links.reserve(events.size() * 2 / 3);
        it.reserve(events.size() / 6);
        for (size_t a = 0, b; a < events.size(); a = b) {
            int uid = events[a].u;
            b = a + 1;
            while (b < events.size() && events[b].u == uid)
                ++b;
            if (events[a].t >= t)
                continue;
            int u = users.size(), s = links.size();
            int lo = events[a].r;
            bool mobile = false;
            for (size_t j = a; j < b && events[j].t < t; ++j) {
                const E &e = events[j];
                auto result = ix.emplace(key(e.r, e.i), int(it.size()));
                if (result.second) {
                    it.emplace_back();
                    it.back().reg = e.r;
                }
                int i = result.first->second;
                auto &x = it[i];
                if (e.t >= x.last) {
                    x.loc = e.loc;
                    x.last = e.t;
                }
                x.first = min(x.first, e.t);
                mobile |= lo != e.r;
                if (x.lastLink < s) {
                    x.lastLink = links.size();
                    links.push_back({u, i, e.t, e.t});
                }
                Link &v = links[x.lastLink];
                v.last = e.t;
                if (e.k == 0) {
                    v.view = e.t;
                    ++v.n;
                } else if (e.k == 1)
                    v.fav = e.t;
                else
                    v.msg = e.t;
            }
            int end = links.size();
            who[uid] = u;
            users.push_back({s, end - s});
            for (int j = s; j < end; ++j) {
                const auto &v = links[j];
                auto &x = it[v.i];
                x.users++;
                x.m += v.msg != NONE;
                x.f += v.fav != NONE;
                x.views += v.n;
                x.rep += v.n >= 2;
                x.n1 += v.last >= t - 3600;
                x.n6 += v.last >= t - D / 4;
                x.n24 += v.last >= t - D;
                x.m24 += v.msg >= t - D;
                x.f24 += v.fav >= t - D;
                x.lastM = max(x.lastM, v.msg);
                x.delay += v.msg != NONE && v.msg - v.first >= 1800;
                if (mobile) {
                    x.travel++;
                    x.tm += v.msg != NONE;
                    x.tf += v.fav != NONE;
                    x.ts += v.n >= 2;
                    x.tm24 += v.msg >= t - D;
                }
            }
        }
        int off = 0;
        for (auto &x : it) {
            x.off = off;
            off += x.users;
        }
        inv.resize(off);
        for (int k = 0; k < int(links.size()); k++)
            inv[it[links[k].i].off++] = k;
        for (auto &x : it)
            x.off -= x.users;
        peers.resize(users.size());
        // Only very popular listings need a cap on the number of neighbors.
        for (auto &x : it)
            if (x.users > 600) {
                partial_sort(inv.begin() + x.off, inv.begin() + x.off + 600,
                             inv.begin() + x.off + x.users, [&](int a, int b) {
                                 return links[a].last == links[b].last
                                            ? a < b
                                            : links[a].last > links[b].last;
                             });
            }
    }
    int lookup(int r, int i) const {
        auto p = ix.find(key(r, i));
        return p == ix.end() ? -1 : p->second;
    }
    void query(const Q &q, int stamp, int fd) {
        vector<float> out;
        out.reserve(W + L * K);
        auto found = who.find(q.u);
        int u = found == who.end() ? -1 : found->second;
        vector<int> seeds, times, msgs, favs;
        unordered_map<int, int> local;
        unordered_set<int> reg;
        Pref here, other;
        if (u >= 0) {
            auto r = users[u];
            for (int j = r.start; j < r.start + r.n; j++) {
                auto &v = links[j];
                auto &x = it[v.i];
                if (x.reg == q.r) {
                    here.add(v, x, t);
                    local[v.i] = j;
                } else {
                    other.add(v, x, t);
                    reg.insert(x.reg);
                    seeds.push_back(j);
                    times.push_back(v.last);
                    if (v.msg != NONE)
                        msgs.push_back(v.msg);
                    if (v.fav != NONE)
                        favs.push_back(v.fav);
                }
            }
        }
        sort(times.begin(), times.end());
        sort(msgs.begin(), msgs.end());
        sort(favs.begin(), favs.end());
        auto above = [](const vector<int> &w, int p) {
            return int(w.end() - upper_bound(w.begin(), w.end(), p));
        };
        const Item empty{};
        const Link blank{-1, -1, NONE, NONE};
        int anchor = lookup(q.r, q.a);
        const auto &ax = anchor < 0 ? empty : it[anchor];
        const auto &al = local.count(anchor) ? links[local.at(anchor)] : blank;
        emit(out, here, t);
        out.insert(out.end(),
                   {float(al.n), float(al.fav != NONE), float(al.msg != NONE), float(t - al.last),
                    float(ax.users), float(ax.m), float(ax.f), float(t - ax.first)});
        emit(out, other, t);
        vector<pair<int, bool>> steps;
        for (auto j : seeds)
            steps.emplace_back(links[j].last, true);
        for (auto pair : local)
            steps.emplace_back(links[pair.second].last, false);
        sort(steps.begin(), steps.end());
        int switches = 0;
        for (size_t i = 1; i < steps.size(); i++)
            switches += steps[i - 1].second != steps[i].second;
        out.insert(
            out.end(),
            {float(reg.size()), float(switches), float(above(times, al.last)),
             float(above(msgs, al.last)), float(above(favs, al.last)),
             float(other.last > here.last), other.n / (.1f + here.n + other.n),
             other.n6 / (.1f + here.n6 + other.n6),
             float(other.last != NONE && al.last != NONE ? abs(other.last - al.last) : 10000000)});
        assert(out.size() == size_t(W));
        auto priority = [&](int j) {
            auto &v = links[j];
            return v.intent() / (1 + (t - v.last) / 86400.f);
        };
        if (seeds.size() > 64) {
            partial_sort(seeds.begin(), seeds.begin() + 64, seeds.end(), [&](int a, int b) {
                float x = priority(a), y = priority(b);
                return x == y ? a < b : x > y;
            });
            seeds.resize(64);
        }
        for (int j : seeds) {
            auto &h = links[j];
            auto &x = it[h.i];
            float z = priority(j) / sqrtf(x.users + 1.f);
            for (int k = x.off; k < x.off + min(600, x.users); k++) {
                auto &b = links[inv[k]];
                if (b.u == u)
                    continue;
                auto &p = peers[b.u];
                if (p.stamp != stamp) {
                    p = Peer{};
                    p.stamp = stamp;
                    p.earliest = b.first;
                }
                float value = z * b.intent() / sqrtf(users[b.u].n + 3.f);
                p.num++;
                p.w += value;
                p.m += value * (h.msg != NONE);
                p.f += value * (h.fav != NONE);
                p.hot += value / (1.f + (t - b.last) / 86400.f);
                p.peak = max(p.peak, value);
                p.recent = max(p.recent, b.last);
                p.earliest = min(p.earliest, b.first);
            }
        }
        for (int c = 0; c < q.n; c++) {
            int i = lookup(q.r, q.id[c]);
            const auto &x = i < 0 ? empty : it[i];
            bool seen = local.count(i);
            const auto &h = seen ? links[local[i]] : blank;
            int count = 0, co_max = 0;
            float sum = 0, best = 0, m = 0, f = 0, oursm = 0, oursf = 0, hot = 0, close = 0,
                  after = 0, before = 0, order = 0, delay = 0, peak = 0;
            if (!seeds.empty())
                for (int k = x.off; k < x.off + min(600, x.users); k++) {
                    auto &v = links[inv[k]];
                    auto &p = peers[v.u];
                    if (p.stamp != stamp)
                        continue;
                    count++;
                    float val = p.w * v.intent();
                    co_max = max(co_max, p.num);
                    sum += val;
                    best = max(best, val);
                    m += p.w * (v.msg != NONE);
                    f += p.w * (v.fav != NONE);
                    oursm += p.m;
                    oursf += p.f;
                    hot += p.hot;
                    int gap = v.last - p.recent;
                    close += val / (1.f + abs(gap) / 3600.f);
                    after += val * (gap >= 0);
                    before += val * (gap < 0);
                    order += val * (v.msg != NONE && v.msg >= p.earliest);
                    delay += val / (1.f + abs(t - v.last) / 86400.f);
                    peak = max(peak, p.peak);
                }
            int now = seen ? h.last : NONE;
            auto next = upper_bound(times.begin(), times.end(), now);
            float gap1 = seen && next != times.end() ? float(*next - now) : 1e7f;
            float gap2 = seen && next != times.begin() ? float(now - *(next - 1)) : 1e7f;
            float vol = log1pf(x.users), cr = (x.m + .5f) / (x.users + 15.f),
                  fr = (x.f + .5f) / (x.users + 10.f);
            int on = max(other.n, 1);
            float adj = x.users + 1.f;
            out.insert(out.end(),
                       {float(x.users),
                        float(x.views),
                        float(x.f),
                        float(x.m),
                        float(x.rep),
                        float(x.n1),
                        float(x.n6),
                        float(x.n24),
                        float(x.m24),
                        float(x.f24),
                        float(t - x.first),
                        float(t - x.last),
                        float(t - x.lastM),
                        float(x.delay),
                        cr,
                        fr,
                        x.rep / adj,
                        x.views / adj,
                        (x.n6 + .2f) / (x.n24 + 1.f),
                        float(seen),
                        float(h.n),
                        float(h.fav != NONE),
                        float(t - h.last),
                        float(t - h.first),
                        float(t - h.fav),
                        float(h.last - h.first),
                        float(i >= 0 && anchor >= 0 && x.loc == ax.loc),
                        float(x.travel),
                        float(x.tf),
                        float(x.tm),
                        float(x.ts),
                        float(x.tm24),
                        x.travel / adj,
                        (x.tm + .5f) / (x.travel + 15.f),
                        (x.tf + .5f) / (x.travel + 10.f),
                        (x.tm + .2f) / (x.m + 1.f),
                        float(count),
                        sum,
                        best,
                        sum / sqrtf(adj),
                        m,
                        f,
                        oursm,
                        oursf,
                        hot,
                        close,
                        after,
                        before,
                        order,
                        delay,
                        count / sqrtf(adj * (on + 1.f)),
                        (m + .001f) / (sum + .01f),
                        peak,
                        float(co_max),
                        float(seen ? above(times, now) : 0),
                        float(seen ? above(favs, now) : 0),
                        float(seen ? above(msgs, now) : 0),
                        float(seen ? above(times, h.first) - above(times, now) : 0),
                        gap1,
                        gap2,
                        float(gap1 < 120),
                        float(gap2 < 120),
                        float(seen && other.last != NONE ? abs(other.last - now) : 10000000),
                        fabsf(vol - other.vol / on),
                        fabsf(cr - other.conv / on),
                        fabsf(fr - other.fav / on),
                        fabsf(log1pf(float(t - x.first) / 3600.f) - other.age / on),
                        fabsf(vol - (other.mvol + 2 * other.vol / on) / (2 + other.m)),
                        fabsf(cr - (other.mconv + 2 * other.conv / on) / (2 + other.m))});
            assert(int(out.size()) == W + (c + 1) * L);
        }
        out.resize(W + K * L);
        size_t bytes = out.size() * sizeof(float);
        ssize_t wrote = pwrite(fd, out.data(), bytes, off_t(stamp) * bytes);
        assert(wrote == ssize_t(bytes));
    }
};
int main(int argc, char **argv) {
    if (argc < 6)
        return 2;
    string dir = argv[1], out = argv[2];
    int threads = stoi(argv[3]), oldest = stoi(argv[4]), newest = stoi(argv[5]);
    bool audit = argc > 6 && string(argv[6]) == "audit";
    ofstream(out + "/fields.txt") << fields << "\n" << items << "\n";
    for (int d = oldest; d >= newest; --d) {
        auto qs = read<Q>(out + "/q" + to_string(d) + ".bin");
        unordered_map<int, vector<int>> byCat;
        for (size_t j = 0; j < qs.size(); j++)
            byCat[qs[j].c].push_back(j);
        vector<pair<size_t, int>> jobs;
        for (auto &g : byCat)
            jobs.emplace_back(filesystem::file_size(dir + "/events" + to_string(g.first) + ".dat"),
                              g.first);
        sort(jobs.rbegin(), jobs.rend());
        atomic<int> pos(0), complete(0);
        string file = out + (audit ? "/check" : "/features") + to_string(d) + ".bin";
        int fd = open(file.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        assert(fd >= 0);
        auto worker = [&]() {
            for (;;) {
                int j = pos++;
                if (j >= int(jobs.size()))
                    break;
                int cat = jobs[j].second, t = -d * D;
                auto events = read<E>(dir + "/events" + to_string(cat) + ".dat");
                if (audit)
                    events.erase(remove_if(events.begin(), events.end(),
                                           [=](const E &v) { return v.t >= t; }),
                                 events.end());
                Snapshot snap(events, t);
                for (int i : byCat.at(cat)) {
                    snap.query(qs[i], i, fd);
                    complete++;
                }
            }
        };
        vector<thread> pool;
        for (int j = 0; j < threads; j++)
            pool.emplace_back(worker);
        for (auto &th : pool)
            th.join();
        close(fd);
        assert(complete == int(qs.size()));
        cerr << "Day " << d << " queries " << complete << " width " << W << "+" << L
             << " categories " << jobs.size() << endl;
        ofstream(file + ".done") << complete;
    }
    return 0;
}
