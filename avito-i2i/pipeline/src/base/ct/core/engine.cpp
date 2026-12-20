// C++17. Process one (microcategory,region) partition and cutoff at a time.
// Interactions are contiguous by user, sorted by (time, kind, item id).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
using Key = uint64_t;
constexpr int DAY = 86400, WEEK = 7 * DAY, NEVER = -10000000, K = 360, SEEDS = 28;
struct Event {
    int user, i, t, loc, kind, gap;
};
struct Active {
    int id, loc;
};
struct Contact {
    int user, id, t;
};
struct Query {
    int row, user, i, t;
};
struct Market {
    int gid, cat, reg;
};
static_assert(sizeof(Event) == 24 && sizeof(float) == 4);
string root;
bool trainHead = false;
template <class T> vector<T> readBin(const string &path) {
    ifstream f(path, ios::binary | ios::ate);
    if (!f)
        return {};
    size_t n = f.tellg();
    if (n % sizeof(T))
        throw runtime_error("Corrupt " + path);
    vector<T> v(n / sizeof(T));
    if (!f.seekg(0).read(reinterpret_cast<char *>(v.data()), n))
        throw runtime_error("Read error " + path);
    return v;
}
Key pairKey(int u, int i) { return (Key(uint32_t(u)) << 32) | uint32_t(i); }
unordered_map<Key, int> firstMsg;
bool contacted(int uid, int id, int cutoff) {
    auto f = firstMsg.find(pairKey(uid, id));
    return f != firstMsg.end() && f->second < cutoff;
}
struct Link {
    int i, u, first, last, view = NEVER, fav = NEVER, msg = NEVER;
    int n = 0, gap = -1, maxgap = -1, sessions = 1;
    int prev = NEVER, activeViews = 0, dwell = 0;
    float intent() const {
        return 1 + .65f * (fav != NEVER) + 1.15f * (msg != NEVER) + .18f * min(n - 1, 4);
    }
};
struct User {
    int uid, start, end;
};
struct Item {
    int id, loc = 0, first = 0, last = NEVER, lf = NEVER, lm = NEVER;
    int users = 0, views = 0, fav = 0, msg = 0, multi = 0;
    int u7 = 0, f7 = 0, m7 = 0, u1 = 0, f1 = 0, m1 = 0, u6h = 0, f6h = 0, m6h = 0, u1h = 0;
    int freshVisits = 0, newUsers = 0, new6 = 0, new1 = 0, user30 = 0, msg30 = 0;
    int msgDelayed = 0, favRecent = 0, posDwell = 0, totalDwell = 0;
    int longviews = 0, recent2 = NEVER, recent3 = NEVER, conv = 0, favToMsg = 0;
    float delayed = 0, normUsers = 0, shopper = 0;
    float demand = 0, pop = 0, trend = 0;
    int locN = 0;
    bool active = false;
    void add(const Link &v, int t, int profileSize, int messages) {
        if (v.last >= last) {
            recent3 = recent2;
            recent2 = last;
        } else if (v.last >= recent2) {
            recent3 = recent2;
            recent2 = v.last;
        } else
            recent3 = max(recent3, v.last);
        conv += v.msg != NEVER && v.msg > v.first + 1800;
        favToMsg += v.msg != NEVER && v.fav != NEVER && v.fav <= v.msg;
        delayed += v.sessions > 1;
        normUsers += 1 / sqrtf(1.f + profileSize);
        shopper += messages > 0;
        users++;
        views += v.n;
        fav += v.fav != NEVER;
        msg += v.msg != NEVER;
        first = min(first, v.first);
        last = max(last, v.last);
        lf = max(lf, v.fav);
        lm = max(lm, v.msg);
        multi += v.n >= 2;
        longviews += v.maxgap >= 30;
        u7 += v.last >= t - WEEK;
        f7 += v.fav >= t - WEEK;
        m7 += v.msg >= t - WEEK;
        u1 += v.last >= t - DAY;
        f1 += v.fav >= t - DAY;
        m1 += v.msg >= t - DAY;
        u6h += v.last >= t - DAY / 4;
        f6h += v.fav >= t - DAY / 4;
        m6h += v.msg >= t - DAY / 4;
        u1h += v.last >= t - 3600;
        freshVisits += v.first >= t - DAY;
        newUsers += v.first >= t - 3 * DAY;
        new6 += v.first >= t - DAY / 4;
        new1 += v.first >= t - 3600;
        user30 += v.last >= t - 1800;
        msg30 += v.msg >= t - 1800;
        msgDelayed += v.msg >= t - DAY && v.first < v.msg - 3600;
        favRecent += v.fav >= t - DAY && v.first < t - DAY;
        posDwell += v.activeViews > 0;
        totalDwell += min(300, v.dwell);
    }
    void score(int t) {
        if (!users)
            return;
        float activity = .10f * users + .22f * u7 + .6f * u1 + u6h + .7f * u1h;
        demand = .11f * msg + .35f * m7 + 1.1f * m1 + 1.15f * m6h + .024f * fav + .058f * f7 +
                 .14f * f1 + .25f * f6h + .028f * activity;
        float cr = (msg + 1.f + .15f * fav) / (users + 16.f);
        pop = (demand + .1f) * powf(cr, .38f) / powf(activity + 3, .22f) /
              (1.f + (t - last) / (DAY * 2.f));
        trend = (u1h * 1.5f + u6h + .35f * u1 + .12f * u7 + 1.5f * f6h + 6 * m6h + 2 * m1) /
                sqrtf(4 + users * .33f);
    }
};
struct Signal {
#ifdef SEQUENCE
    array<float, 16> bySource{};
#endif
    float anchor = 0, aweight = 0, aclose = 0, anext = 0, amsg = 0, afav = 0, acoboth = 0;
    float all = 0, sim = 0, best = 0, wmsg = 0, wfav = 0, wclose = 0, wnext = 0, wstrong = 0,
          recent = 0;
    float knn = 0, kmsg = 0, kfav = 0, maxknn = 0, overlap = 0, mindt = 1e7f;
    int idx = -1, poprank = 10000, localrank = 10000, trendrank = 10000;
    float score = 0, wunique = 0, wlong = 0, wfreq = 0, wrecent = 0, nBuyer = 0;
    float latest = NEVER, graph = 0, graphRank = 10000, fromMsg = 0, fromFav = 0, bothMsg = 0;
    int pos = 10000, favPos = 10000;
    int session = -1, sameSessionCount = 0, since = NEVER;
    float pairs = 0, pp = 0, pView = 0, recentPair = 0, adjacent = 0, direct = 0;
    float activeSim = 0, favSim = 0, replySim = 0, nearSim = 0, startSim = 0, lastSim = 0;
    float intersection = 0, jaccard = 0, jaccardMax = 0, viewPairs = 0;
    float contactGraph = 0, favGraph = 0, contactBoth = 0, contactNext = 0;
    float match = 0, rankMatch = 10000, hotRank = 10000, rankPair = 10000;
    int commonSources = 0;
    uint32_t reach = 0;
};
struct Shared {
    int idx;
    float w;
    int seed;
};
struct Neighbor {
    float sim = 0;
    int n = 0;
    array<Shared, SEEDS> shared;
};
struct Location {
    int n = 0, f = 0, m = 0, last = NEVER;
};
struct Profile {
    int repeats = 0, delay = 0, favToMsg = 0, gap = 0, first = 0;
    float pop = 0, rate = 0;
    int sessionSize = 0, sessionStart = 0, sessions = 0;
    float totalMatch = 0, totalGraph = 0;
};
struct Target {
    int row, uid, anchor, at, u, known = 0;
    vector<int> positives;
};
bool contains(const vector<int> &v, int i) { return find(v.begin(), v.end(), i) != v.end(); }
template <typename Compare> void top(vector<int> &a, size_t k, Compare cmp) {
    if (a.size() > k) {
        nth_element(a.begin(), a.begin() + k, a.end(), cmp);
        a.resize(k);
    }
    sort(a.begin(), a.end(), cmp);
}
struct Group {
    Market market;
    vector<Event> ev;
    vector<Active> catalog;
    vector<int> ids;
    vector<Query> queries;
    vector<pair<int, int>> ranges;
    Group(Market m, bool test, const vector<char> &select) : market(m) {
        string key = to_string(m.gid) + ".bin";
        if (test) {
            queries = readBin<Query>(root + "/q" + key);
            queries.erase(remove_if(queries.begin(), queries.end(),
                                    [&](Query q) { return !select.empty() && !select.at(q.row); }),
                          queries.end());
            if (queries.empty())
                return;
            catalog = readBin<Active>(root + "/c" + key);
        }
        ev = readBin<Event>(root + "/e" + key);
        unordered_map<int, int> index;
        index.reserve(ev.size() / 8 + catalog.size());
        auto encode = [&](int id) {
            auto r = index.emplace(id, (int)ids.size());
            if (r.second)
                ids.push_back(id);
            return r.first->second;
        };
        for (auto &e : ev)
            e.i = encode(e.i);
        for (auto &x : catalog)
            x.id = encode(x.id);
        for (auto &q : queries)
            q.i = index.at(q.i);
        for (int s = 0, end; s < int(ev.size()); s = end) {
            end = s + 1;
            while (end < int(ev.size()) && ev[end].user == ev[s].user)
                ++end;
            ranges.push_back({s, end});
        }
    }
};
struct Snapshot {
    Group &g;
    int t;
    vector<User> users;
    vector<Link> links;
    vector<Item> items;
    vector<int> starts, inverted, popular, trending;
    vector<vector<int>> buyerMessages, messagedBy;
    unordered_map<int, vector<int>> byLoc;
    vector<Target> qs;
    vector<int> stamps;
    vector<Signal> signals;
    vector<Neighbor> neighbors;
    int nactive = 0;
    Snapshot(Group &g, int cutoff) : g(g), t(cutoff), items(g.ids.size()) {
        for (size_t j = 0; j < items.size(); ++j)
            items[j].id = g.ids[j];
        for (auto a : g.catalog) {
            items[a.id].active = true;
            items[a.id].loc = a.loc;
        }
        vector<int> lastLink(items.size(), -1);
        unordered_map<int, int> userIx;
        if (!t)
            userIx.reserve(g.ranges.size());
        users.reserve(g.ranges.size());
        links.reserve(g.ev.size() * 3 / 4);
        for (auto [lo, hi] : g.ranges) {
            int uid = g.ev[lo].user, u = users.size(), begin = links.size(), a = -1, at = NEVER;
            int j = lo, messages = 0;
            for (; j < hi && g.ev[j].t < t; ++j) {
                const Event &e = g.ev[j];
                auto &item = items[e.i];
                if (t && e.t >= item.last) {
                    item.loc = e.loc;
                    item.active = true;
                }
                int &k = lastLink[e.i];
                if (k < begin) {
                    k = links.size();
                    links.push_back({e.i, u, e.t, e.t});
                }
                Link &v = links[k];
                v.sessions += e.t - v.last > 1800;
                v.last = e.t;
                if (e.kind == 0) {
                    v.prev = v.view;
                    v.view = e.t;
                    ++v.n;
                    // A later event is visible only when it precedes this cutoff.
                    v.gap = (e.t + e.gap < t ? e.gap : -1);
                    v.maxgap = max(v.maxgap, v.gap);
                    if (v.gap >= 0 && v.gap <= 600) {
                        v.dwell += min(180, v.gap);
                        v.activeViews += v.gap >= 12;
                    }
                    a = e.i;
                    at = e.t;
                } else if (e.kind == 1)
                    v.fav = e.t;
                else {
                    v.msg = e.t;
                    messages++;
                }
            }
            if (begin == int(links.size()))
                continue;
            users.push_back({uid, begin, (int)links.size()});
            for (int z = begin; z < int(links.size()); z++)
                items[links[z].i].add(links[z], t, int(links.size()) - begin, messages);
            if (!t) {
                userIx.emplace(uid, u);
                continue;
            }
            // Only labels and the offline evaluation cohort look into [t,t+DAY).
            if (at < t - DAY / 4)
                continue;
            Target q{uid, uid, a, at, u, 0, {}};
            for (; j < hi && g.ev[j].t < t + DAY; ++j) {
                const Event &e = g.ev[j];
                if (e.kind == 2 && e.i != a && !contacted(uid, items[e.i].id, t) &&
                    !contains(q.positives, e.i))
                    q.positives.push_back(e.i);
            }
            if (!q.positives.empty())
                qs.push_back(std::move(q));
        }
        for (const auto &q : g.queries) {
            int u = userIx.count(q.user) ? userIx.at(q.user) : -1;
            qs.push_back({q.row, q.user, q.i, q.t, u, 0, {}});
        }
        if (qs.empty())
            return;
        for (auto &q : qs)
            for (int i : q.positives)
                q.known += items[i].active;
        // CSR index of distinct buyers per item. Cap long lists by recency.
        starts.resize(items.size() + 1);
        for (size_t i = 0; i < items.size(); i++)
            starts[i + 1] = starts[i] + items[i].users;
        auto ptr = starts;
        inverted.resize(links.size());
        for (int k = 0; k < int(links.size()); k++)
            inverted[ptr[links[k].i]++] = k;
        // Independent contact index. Historical contacts are indexed only from
        // links already materialized in this prefix. No target data enter it.
        buyerMessages.resize(users.size());
        messagedBy.resize(items.size());
        for (int k = 0; k < int(links.size()); ++k)
            if (links[k].msg != NEVER) {
                buyerMessages[links[k].u].push_back(k);
                messagedBy[links[k].i].push_back(k);
            }
        auto recent = [&](int x, int y) {
            return links[x].last != links[y].last ? links[x].last > links[y].last : x < y;
        };
        for (int i = 0; i < int(items.size()); i++) {
            auto &x = items[i];
            if (x.users > 100) {
                auto a = inverted.begin() + starts[i], b = a + x.users;
                partial_sort(a, a + min(x.users, 350), b, recent);
            }
            if (!x.active)
                continue;
            ++nactive;
            x.score(t);
            popular.push_back(i);
            byLoc[x.loc].push_back(i);
        }
        auto pop = [&](int i, int j) {
            return items[i].pop == items[j].pop ? items[i].id < items[j].id
                                                : items[i].pop > items[j].pop;
        };
        trending = popular;
        top(popular, 400, pop);
        top(trending, 120, [&](int i, int j) {
            return items[i].trend == items[j].trend ? pop(i, j) : items[i].trend > items[j].trend;
        });
        for (auto &kv : byLoc) {
            for (int i : kv.second)
                items[i].locN = kv.second.size();
            top(kv.second, 120, pop);
        }
        stamps.assign(items.size(), -1);
        signals.resize(items.size());
        neighbors.resize(users.size());
    }
    // Query-local accumulators. No full-catalog scan per request.
    template <class Emit> void generate(int qi, Emit emit) {
        Target &q = qs[qi];
        int a = q.anchor;
        const auto &anchor = items[a];
        User user = q.u >= 0 ? users[q.u] : User{q.uid, 0, 0};
        vector<int> cand, similar, seeds;
        unordered_map<int, Location> geo;
        auto touch = [&](int i) -> Signal & {
            if (stamps[i] != qi) {
                signals[i] = Signal{};
                stamps[i] = qi;
                if (i != a && items[i].active)
                    cand.push_back(i);
            }
            return signals[i];
        };
        touch(a); // also reset the anchor when the supplied group has changed
        int fav = 0, msg = 0, nu6 = 0, nu1 = 0, lastMsg = NEVER, lastFav = NEVER;
        int locBest = anchor.loc;
        Profile pf;
        vector<int> history;
        for (int k = user.start; k < user.end; ++k) {
            const auto &l = links[k];
            touch(l.i).idx = k;
            history.push_back(k);
            pf.first = min(pf.first, l.first);
            pf.repeats += l.sessions > 1;
            pf.delay += l.msg - l.first > 1800;
            pf.favToMsg += l.msg != NEVER && l.fav != NEVER && l.fav <= l.msg;
            pf.gap += l.maxgap > 60;
            pf.pop += log1pf(items[l.i].users);
            pf.rate += (items[l.i].msg + .6f) / (items[l.i].users + 20.f);
            int loc = items[l.i].loc;
            auto &h = geo[loc];
            h.n++;
            h.f += l.fav != NEVER;
            h.m += l.msg != NEVER;
            h.last = max(h.last, l.last);
            if (h.n > geo[locBest].n)
                locBest = loc;
            fav += l.fav != NEVER;
            msg += l.msg != NEVER;
            lastMsg = max(lastMsg, l.msg);
            lastFav = max(lastFav, l.fav);
            nu6 += l.last >= t - DAY / 4;
            nu1 += l.last >= t - DAY;
            if (l.i == a || l.last >= t - 14 * DAY)
                seeds.push_back(k);
        }
        sort(history.begin(), history.end(), [&](int k, int j) {
            return links[k].last == links[j].last ? k < j : links[k].last > links[j].last;
        });
        int pos = 0, fp = 0, session = 0, prev = q.at;
        // Session of the last action on each listing, in descending time.
        // A gap of 30 minutes opens a previous session.
        vector<int> sessionSize(history.size() + 1);
        for (int k : history) {
            auto &s = signals[links[k].i];
            s.pos = pos++;
            int ts = links[k].last;
            session += prev - ts > 1800;
            s.session = session;
            s.since = prev - ts;
            prev = ts;
            sessionSize[session]++;
            if (session == 0)
                pf.sessionStart = ts;
            if (links[k].fav != NEVER)
                s.favPos = fp++;
        }
        pf.sessions = session + 1;
        pf.sessionSize = sessionSize[0];
        for (int k : history) {
            auto &s = signals[links[k].i];
            s.sameSessionCount = sessionSize[s.session];
        }
        // Second graph: related first messages, including products that would
        // be displaced by frequent view-only buyers in the broader index.
        int strong = 0;
        for (int k : history) {
            const auto &l = links[k];
            if (l.msg == NEVER && l.fav == NEVER)
                continue;
            if (strong++ == 30)
                break;
            const auto &audience = messagedBy[l.i];
            float source = 1.f / sqrtf((3.f + audience.size()) * (1 + (t - l.last) / (3.f * DAY)));
            int used = 0;
            for (int z : audience) {
                const auto &other = links[z];
                if (other.u == q.u)
                    continue;
                if (used++ == 150)
                    break;
                const auto &dest = buyerMessages[other.u];
                if (dest.size() > 90)
                    continue;
                float norm = source / sqrtf(2.f + dest.size());
                for (int p : dest) {
                    auto &v = links[p];
                    if (p == z || v.i == a || !items[v.i].active)
                        continue;
                    auto &s = touch(v.i);
                    int delta = v.msg - other.msg;
                    float w = norm / (1 + abs(delta) / float(DAY));
                    if (l.msg != NEVER) {
                        s.contactGraph += w;
                        s.contactBoth++;
                        s.contactNext += w * (delta > 0);
                    }
                    if (l.fav != NEVER)
                        s.favGraph += w;
                }
            }
        }
        auto priority = [&](int k) {
            const Link &l = links[k];
            return l.i == a ? 100.f : l.intent() / (1 + (t - l.last) / 43200.f);
        };
        top(seeds, SEEDS, [&](int k, int j) {
            float x = priority(k), y = priority(j);
            return x == y ? k < j : x > y;
        });
        auto addPop = [&](const vector<int> &v, bool local) {
            for (int r = 0; r < int(v.size()); r++) {
                auto &s = touch(v[r]);
                if (local)
                    s.localrank = r;
                else
                    s.poprank = r;
            }
        };
        addPop(popular, false);
        addPop(byLoc[anchor.loc], true);
        if (locBest != anchor.loc)
            addPop(byLoc[locBest], true);
        for (size_t r = 0; r < trending.size(); ++r)
            touch(trending[r]).trendrank = r;
        // Matching buyers are found by shared items. Normalize the contribution
        // of very popular seeds, retain the most similar buyers.
        for (int si = 0; si < int(seeds.size()); ++si) {
            int k = seeds[si];
            const auto &l = links[k];
            int i = l.i;
            float w = l.intent() / sqrtf(1 + (t - l.last) / 86400.f);
            if (i == a)
                w += .9f;
            w /= powf(items[i].users + 4.f, .38f);
            int end = starts[i] + min(items[i].users, i == a ? 350 : 100);
            for (int b = starts[i]; b < end; ++b) {
                int z = inverted[b];
                const auto &v = links[z];
                if (v.u == q.u)
                    continue;
                auto &h = neighbors[v.u];
                if (!h.n)
                    similar.push_back(v.u);
                float wt = w * v.intent() / sqrtf(1 + (t - v.last) / (10.f * DAY));
                h.shared[h.n++] = {z, wt, si};
                h.sim += wt;
            }
        }
        for (int u : similar) {
            auto &h = neighbors[u];
            auto &b = users[u];
            h.sim *= sqrtf(h.n / (4.f + b.end - b.start));
        }
        auto sels = similar;
        top(sels, 500, [&](int x, int y) {
            return neighbors[x].sim == neighbors[y].sim ? x < y
                                                        : neighbors[x].sim > neighbors[y].sim;
        });
        for (int u : sels) {
            const auto &b = users[u];
            const auto &h = neighbors[u];
            float norm = 1 / sqrtf(3.f + b.end - b.start);
            int start = b.start, end = b.end;
            if (end - start > 88) {
                int center = h.shared[0].idx;
                start = clamp(center - 42, b.start, b.end - 88);
                end = start + 88;
            }
            for (int k = start; k < end; ++k) {
                const auto &v = links[k];
                if (!items[v.i].active || v.i == a)
                    continue;
                auto &s = touch(v.i);
                float best = 0;
                for (int j = 0; j < h.n; j++) {
                    int z = h.shared[j].idx;
                    if (z == k)
                        continue;
                    const auto &src = links[z];
                    int d = v.last - src.last, ad = abs(d);
                    float close = 1 / (1 + ad / 600.f);
                    float w = h.shared[j].w * norm * (.16f + .84f * close);
                    if (src.i == a) {
                        s.anchor++;
                        s.aweight += norm;
                        s.aclose += close;
                        s.anext += d > 0 && d < 3600;
                        s.amsg += v.msg != NEVER;
                        s.afav += v.fav != NEVER;
                        s.acoboth += v.msg != NEVER && src.msg != NEVER;
                    }
                    s.all++;
                    s.sim += w;
                    s.best = max(s.best, w);
                    s.wmsg += w * (v.msg != NEVER);
                    s.wfav += w * (v.fav != NEVER);
                    s.wclose += w * close;
                    s.wnext += w * (d > 0 && d < 3600);
                    s.wstrong += w * (src.fav != NEVER || src.msg != NEVER);
                    s.recent += w * (v.last >= t - DAY);
                    s.mindt = min(s.mindt, float(ad));
                    best = max(best, w);
                    auto &own = links[signals[src.i].idx];
                    // Co-visitation by first encounter. k and z are also
                    // first-encounter positions in this buyer's history.
                    int diff = v.first - src.first;
                    float pair = 1.f / (1 + abs(diff) / 180.f);
                    float sequential = 1.f / (1 + abs(k - z));
                    auto &srcStats = signals[src.i];
#ifdef SEQUENCE
                    if (srcStats.pos < 16)
                        s.bySource[srcStats.pos] += w * (1.f + float(v.msg != NEVER));
#endif
                    float active = srcStats.session == 0 ? 1.f : .22f;
                    float path = norm * (.1f + pair + sequential) * active;
                    s.reach |= uint32_t(1) << h.shared[j].seed;
                    s.pairs += pair;
                    s.pp += path;
                    s.pView += path * (v.msg != NEVER);
                    s.recentPair += path * (v.first >= t - DAY);
                    s.adjacent += abs(k - z) == 1;
                    s.direct += k == z + 1;
                    s.activeSim += w * active;
                    s.favSim += w * (src.fav != NEVER && own.fav != NEVER);
                    s.replySim += w * (src.msg != NEVER && own.msg != NEVER);
                    s.nearSim += w * sequential;
                    s.startSim += w * pair;
                    if (srcStats.pos < 3)
                        s.lastSim += w;
                    if (own.msg != NEVER) {
                        s.fromMsg += w;
                        s.bothMsg += w * (v.msg != NEVER);
                    }
                    if (own.fav != NEVER)
                        s.fromFav += w;
                }
                if (best > 0) {
                    float weight = h.sim * h.sim;
                    float jacc = h.n / float(2 + int(seeds.size()) + b.end - b.start - h.n);
                    s.intersection += h.n;
                    s.jaccard += jacc * jacc;
                    s.jaccardMax = max(s.jaccardMax, jacc);
                    s.viewPairs += best * h.n;
                    s.nBuyer++;
                    s.wunique += best;
                    s.wlong += best * (v.maxgap >= 30);
                    s.wfreq += best * (v.n >= 2);
                    s.wrecent += best / (1 + (t - v.last) / 43200.f);
                    s.latest = max(s.latest, float(v.last));
                    s.knn += weight;
                    s.kmsg += weight * (v.msg != NEVER);
                    s.kfav += weight * (v.fav != NEVER);
                    s.maxknn = max(s.maxknn, h.sim);
                    s.overlap = max(s.overlap, float(h.n));
                }
            }
        }
        for (int u : similar) {
            neighbors[u].n = 0;
            neighbors[u].sim = 0;
        }
        auto geoAt = [&](int loc) {
            auto it = geo.find(loc);
            return it == geo.end() ? Location{} : it->second;
        };
        int n = user.end - user.start;
        // A rare heavy buyer may have contacted much of a small market.
        auto removeSent = [&]() {
            cand.erase(remove_if(cand.begin(), cand.end(),
                                 [&](int i) { return contacted(q.uid, items[i].id, t); }),
                       cand.end());
        };
        removeSent();
        if (cand.size() < K && popular.size() < size_t(nactive)) {
            // Dense indices may depend on first occurrence in the raw file.
            // Never use their order to choose the fallback at a past cutoff.
            vector<int> rest;
            for (int i = 0; i < int(items.size()); ++i)
                if (items[i].active && stamps[i] != qi && i != a &&
                    !contacted(q.uid, items[i].id, t))
                    rest.push_back(i);
            top(rest, K - cand.size(), [&](int x, int y) { return items[x].id < items[y].id; });
            for (int i : rest)
                touch(i);
        }
        for (int i : cand) {
            auto &s = signals[i];
            const auto &x = items[i];
            auto loc = geoAt(x.loc);
            float geoBoost = 1 + .7f * (x.loc == anchor.loc) + .6f * loc.n / max(n, 1);
            float own = 0;
            if (s.idx >= 0) {
                auto &l = links[s.idx];
                own = (.62f + 1.75f * (l.fav != NEVER) + .32f * min(l.n, 6) +
                       .15f * (l.maxgap >= 30)) /
                      powf(1 + (t - l.last) / 14500.f, .77f);
            }
            float co = (s.sim + 2 * s.wmsg + .5f * s.wfav + .25f * s.knn + .4f * s.kmsg) /
                       powf(x.users + 6.f, .34f);
            float rate = (x.msg + .13f * x.fav + 1) / (x.users + 15.f);
            float pr =
                1.f / (s.poprank + 5.f) + .5f / (s.localrank + 8.f) + .3f / (s.trendrank + 10.f);
            float fresh = (1 + .2f * min(x.u6h, 4) + .35f * min(x.m1, 3) + .5f * min(x.u1h, 2)) /
                          sqrtf(1 + (t - x.last) / 86400.f);
            float graph = co + .17f * s.nBuyer / (x.users + 6.f) + .08f * s.wrecent;
            float quality = (.48f + 6.f * rate) * sqrtf(fresh);
            s.graph = graph * quality;
            s.commonSources = __builtin_popcount(s.reach);
            s.match = (s.pp + .7f * s.pView + 1.2f * s.recentPair + 1.4f * s.viewPairs) /
                      sqrtf(x.users + 5.f);
            float contact = 2.5f * s.contactGraph + .85f * s.favGraph;
            s.score = own + geoBoost * (s.graph + .09f * s.match * quality + contact + .12f * pr +
                                        .0018f * min(x.pop, 15.f));
        }
        top(cand, K, [&](int i, int j) {
            float a = signals[i].score, b = signals[j].score;
            return a != b ? a > b : items[i].id < items[j].id;
        });
        auto ordered = cand;
        sort(ordered.begin(), ordered.end(), [&](int i, int j) {
            return signals[i].graph == signals[j].graph ? items[i].id < items[j].id
                                                        : signals[i].graph > signals[j].graph;
        });
        for (size_t r = 0; r < ordered.size(); r++)
            if (signals[ordered[r]].graph > 0)
                signals[ordered[r]].graphRank = r;
        auto ranks = [&](auto metric, float Signal::*member) {
            sort(ordered.begin(), ordered.end(), [&](int i, int j) {
                float x = metric(i), y = metric(j);
                return x == y ? items[i].id < items[j].id : x > y;
            });
            for (size_t r = 0; r < ordered.size(); r++)
                if (metric(ordered[r]) > 0)
                    signals[ordered[r]].*member = float(r);
        };
        ranks([&](int i) { return signals[i].match; }, &Signal::rankMatch);
        ranks([&](int i) { return items[i].trend; }, &Signal::hotRank);
        ranks([&](int i) { return signals[i].commonSources; }, &Signal::rankPair);
        for (int i : cand) {
            pf.totalMatch += signals[i].match;
            pf.totalGraph += signals[i].graph;
        }
        emit(q, cand, geoAt, n, fav, msg, lastMsg, lastFav, nu6, nu1, locBest, pf);
    }
    // Feature list is also written to features.txt for the Python ranker.
    template <class Geo>
    vector<float> features(const Target &q, int i, int rank, Geo geo, int n, int nf, int nm, int lm,
                           int lf, int n6, int n1, int bestLoc, const Profile &pf,
                           vector<string> *names) {
        auto &s = signals[i];
        auto &x = items[i];
        auto &a = items[q.anchor];
        auto z = geo(x.loc);
        const Link blank{-1, -1, NEVER, NEVER};
        const Link &v = s.idx >= 0 ? links[s.idx] : blank;
        int ka = signals[q.anchor].idx;
        const Link &anchor = ka >= 0 ? links[ka] : blank;
        vector<float> f;
        f.reserve(230);
#define F(name, value)                                                                             \
    do {                                                                                           \
        f.push_back(float(value));                                                                 \
        if (names)                                                                                 \
            names->push_back(#name);                                                               \
    } while (0)
        F(own, s.idx >= 0);
        F(own_n, v.n);
        F(own_fav, v.fav != NEVER);
        F(own_age, t - v.last);
        F(own_view_age, t - v.view);
        F(own_fav_age, t - v.fav);
        F(own_first, t - v.first);
        F(own_span, v.last - v.first);
        F(own_sessions, v.sessions);
        F(own_gap, v.gap);
        F(own_maxgap, v.maxgap);
        F(own_to_anchor, q.at - v.last);
        F(own_to_fav, lf - v.last);
        F(own_to_msg, lm - v.last);
        F(own_v_to_f, v.fav - v.view);
        F(own_count_share, v.n / (x.views + 1.f));
        F(own_inactive, t - v.last > DAY);
        F(same_loc, x.loc == a.loc);
        F(top_loc, x.loc == bestLoc);
        F(loc_usershare, z.n / (n + .1f));
        F(loc_seen, z.n);
        F(loc_msg, z.m);
        F(loc_fav, z.f);
        F(loc_age, t - z.last);
        F(loc_size, x.locN);
        F(loc_share, x.locN / (nactive + .1f));
        F(users, x.users);
        F(views, x.views);
        F(favorites, x.fav);
        F(messages, x.msg);
        F(repeated, x.multi);
        F(long_views, x.longviews);
        F(long_ratio, x.longviews / (x.users + 1.f));
        F(multi_rate, x.multi / (x.users + 1.f));
        F(intensity, x.views / (x.users + 1.f));
        F(first_age, t - x.first);
        F(last_age, t - x.last);
        F(last_msg, t - x.lm);
        F(last_fav, t - x.lf);
        F(lifetime, x.last - x.first);
        F(u7, x.u7);
        F(f7, x.f7);
        F(m7, x.m7);
        F(u1, x.u1);
        F(f1, x.f1);
        F(m1, x.m1);
        F(u6h, x.u6h);
        F(f6h, x.f6h);
        F(m6h, x.m6h);
        F(u1h, x.u1h);
        F(u1_per_7, x.u1 / (x.u7 + 2.f));
        F(u6_per_1, x.u6h / (x.u1 + 2.f));
        F(u7_share, x.u7 / (x.users + 1.f));
        F(cr, (x.msg + .6f) / (x.users + 20.f));
        F(cr7, (x.m7 + .5f) / (x.u7 + 15.f));
        F(cr1, (x.m1 + .4f) / (x.u1 + 10.f));
        F(fr, (x.fav + 1.f) / (x.users + 14.f));
        F(fr1, (x.f1 + .7f) / (x.u1 + 9.f));
        F(popularity, x.pop);
        F(demand, x.demand);
        F(trend, x.trend);
        F(pop_rank, s.poprank);
        F(local_rank, s.localrank);
        F(trend_rank, s.trendrank);
        F(co_anchor, s.anchor);
        F(norm_anchor, s.aweight);
        F(a_time, s.aclose);
        F(a_next, s.anext);
        F(a_msg, s.amsg);
        F(a_fav, s.afav);
        F(a_both, s.acoboth);
        F(a_conf, s.anchor / (x.users + 2.f));
        F(a_cos, s.anchor / sqrtf((x.users + 2.f) * (a.users + 2.f)));
        F(co_all, s.all);
        F(sim, s.sim);
        F(best, s.best);
        F(co_msg, s.wmsg);
        F(co_fav, s.wfav);
        F(co_close, s.wclose);
        F(co_next, s.wnext);
        F(co_strong, s.wstrong);
        F(co_recent, s.recent);
        F(knn, s.knn);
        F(knn_msg, s.kmsg);
        F(knn_fav, s.kfav);
        F(knn_max, s.maxknn);
        F(overlap, s.overlap);
        F(min_gap, s.mindt);
        F(sim_adj, s.sim / sqrtf(4 + x.users));
        F(knn_adj, s.knn / sqrtf(4 + x.users));
        F(sim_share, s.sim / (x.users + 4.f));
        F(close_ratio, s.wclose / (s.sim + .01f));
        F(msg_share, s.wmsg / (s.sim + .03f));
        F(co_share, s.all / (x.users + 4.f));
        F(sim_to_best, s.sim / (s.best + .01f));
        F(retrieval_score, s.score);
        F(retrieval_rank, rank);
        F(anchor_age, t - q.at);
        F(anchor_users, a.users);
        F(anchor_views, anchor.n);
        F(anchor_msg, anchor.msg != NEVER);
        F(anchor_fav, anchor.fav != NEVER);
        F(anchor_gap, anchor.gap);
        F(user_items, n);
        F(user_favs, nf);
        F(user_msgs, nm);
        F(user_lastmsg, t - lm);
        F(user_lastfav, t - lf);
        F(user6, n6);
        F(user1, n1);
        F(market_size, nactive);
        F(category, g.market.cat);
        F(own_rank, s.pos);
        F(own_fav_rank, s.favPos);
        F(own_rank_frac, s.pos / (n + .1f));
        F(own_fav_share, (v.fav != NEVER) / (nf + .1f));
        F(user_fav_frac, nf / (n + .1f));
        F(user_rep, pf.repeats / (n + .1f));
        F(user_delayed, pf.delay / (nm + .25f));
        F(user_fav_msg, pf.favToMsg / (nm + .25f));
        F(user_long, pf.gap / (n + .1f));
        F(user_first, t - pf.first);
        F(pop_delta, log1pf(x.users) - pf.pop / (n + .1f));
        F(cr_delta, (x.msg + .6f) / (x.users + 20.f) - pf.rate / (n + .1f));
        F(other_last, t - ((s.idx >= 0 && v.last == x.last) ? x.recent2 : x.last));
        F(second_last, t - x.recent2);
        F(third_last, t - x.recent3);
        F(other_recurrence, x.delayed / (x.users + .1f));
        F(delayed_msg, x.conv);
        F(delayed_cr, (x.conv + .4f) / (x.users + 15.f));
        F(fav_msg, x.favToMsg);
        F(fav_cr, (x.favToMsg + .3f) / (x.fav + 6.f));
        F(avg_buyer_weight, x.normUsers / (x.users + .1f));
        F(buyer_cr, (x.shopper + 1) / (x.users + 6.f));
        F(buyer_msg_rate, (x.msg + .5f) / (x.shopper + 5.f));
        F(co_buyers, s.nBuyer);
        F(co_frac, s.nBuyer / (x.users + 3.f));
        F(co_per_buyer, s.all / (s.nBuyer + .1f));
        F(wunique, s.wunique);
        F(wlong, s.wlong);
        F(wfreq, s.wfreq);
        F(wrecent, s.wrecent);
        F(latest, t - s.latest);
        F(from_msg, s.fromMsg);
        F(from_fav, s.fromFav);
        F(both_msg, s.bothMsg);
        F(graph, s.graph);
        F(graph_rank, s.graphRank);
        F(own_prev, t - v.prev);
        F(own_interval, v.view - v.prev);
        F(own_attentive, v.activeViews);
        F(own_dwell, v.dwell);
        F(dwell_per_view, v.dwell / (v.n + .1f));
        F(which_session, s.session);
        F(session_size, s.sameSessionCount);
        F(session_gap, s.since);
        F(latest_session_size, pf.sessionSize);
        F(latest_session_age, t - pf.sessionStart);
        F(total_sessions, pf.sessions);
        F(new24, x.freshVisits);
        F(new3d, x.newUsers);
        F(new6, x.new6);
        F(new1, x.new1);
        F(half_hour, x.user30);
        F(msg_half_hour, x.msg30);
        F(old_msg_24, x.msgDelayed);
        F(old_fav_24, x.favRecent);
        F(dwell_count, x.posDwell);
        F(avg_dwell, x.totalDwell / (x.users + 1.f));
        F(new_ratio, x.freshVisits / (x.u1 + 1.f));
        F(new_growth, x.new6 / (x.newUsers + 2.f));
        F(hours_since_expected, (t - x.last) * (x.u7 + 1.f) / (WEEK + 0.f));
        F(silence_ratio,
          x.users ? (t - x.last) / (3600.f + (x.last - x.first) / (x.users + 1.f)) : 10000.f);
        F(second_gap, x.last - x.recent2);
        F(rel_change, (x.u6h + 1) / (x.u7 + 6.f));
        F(near_pairs, s.pairs);
        F(session_path, s.pp);
        F(session_msg, s.pView);
        F(session_recent, s.recentPair);
        F(adjacent, s.adjacent);
        F(direct, s.direct);
        F(active_match, s.activeSim);
        F(active_ratio, s.activeSim / (.01f + s.sim));
        F(shared_fav, s.favSim);
        F(shared_msg, s.replySim);
        F(sequence_sim, s.nearSim);
        F(first_sim, s.startSim);
        F(last_three, s.lastSim);
        F(weighted_overlap, s.viewPairs);
        F(intersection, s.intersection);
        F(jaccard, s.jaccard);
        F(max_jaccard, s.jaccardMax);
        F(contact_graph, s.contactGraph);
        F(fav_graph, s.favGraph);
        F(contact_both, s.contactBoth);
        F(contact_next, s.contactNext);
        F(common_sources, s.commonSources);
        F(rel_sources, s.commonSources / (n + .5f));
        F(match_score, s.match);
        F(match_rank, s.rankMatch);
        F(hot_rank, s.hotRank);
        F(source_rank, s.rankPair);
        F(match_share, s.match / (pf.totalMatch + .01f));
        F(graph_share, s.graph / (pf.totalGraph + .01f));
        F(relative_viewers, x.users / (1.f + a.users));
#undef F
        return f;
    }
};
mutex outputLock;
atomic<long long> countQueries(0), countRows(0), countHits(0);
bool saved = false;
string out;
struct Sink {
    vector<char> buf;
    template <class T> void push(const T &x) {
        auto p = reinterpret_cast<const char *>(&x);
        buf.insert(buf.end(), p, p + sizeof(x));
    }
    void flush() {
        if (buf.empty())
            return;
        lock_guard<mutex> guard(outputLock);
        if (fwrite(buf.data(), 1, buf.size(), stdout) != buf.size())
            throw runtime_error("Write error");
        buf.clear();
    }
    ~Sink() { flush(); }
};
// Draw uniform negatives only on training days. Keep all held-out candidates.
uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
#ifdef SEQUENCE
#include "item2vec.hpp"
#ifdef GRAPH
#include "graphs.hpp"
#endif
#endif
#ifdef FOCUS
#include "focus.hpp"
#endif
#ifdef MINE
#include "miner.hpp"
#endif
void process(Snapshot &snap, Sink &sink, int full) {
#ifdef SEQUENCE
    if (snap.qs.empty())
        return;
    Item2Vec model(snap);
#ifdef GRAPH
    Graphs graphs(snap, model);
#endif
#endif
    long long rows = 0, hits = 0;
    for (int qi = 0; qi < int(snap.qs.size()); qi++) {
        snap.generate(qi, [&](const Target &q, vector<int> &cand, auto geo, auto... context) {
            bool train = snap.t < -full * DAY;
            // The second objective uses a dense sample of the heuristic head,
            // independent of the model learning the shortlist.
            if (train && trainHead && cand.size() > 64)
                cand.resize(64);
#ifdef GRAPH
            graphs.expand(q, qi, cand);
#endif
            int hit = 0;
            for (int i : cand)
                hit += contains(q.positives, i);
            hits += hit;
            if (train && !hit) {
#ifdef GRAPH
                graphs.clear(cand);
#endif
                return;
            }
            // 8 int32 per query, then item id, target and float32 features per row.
#ifdef MINE
            // The teacher was fit on [-14d,-10d). Freeze its full top 100
            // before using any labels to identify mistakes in those lists.
            vector<double> score(cand.size());
            for (int r = 0; r < int(cand.size()); r++)
                score[r] =
                    ApplyCatboostModel(snap.features(q, cand[r], r, geo, context..., nullptr));
            vector<int> order(cand.size());
            iota(order.begin(), order.end(), 0);
            top(order, 100,
                [&](int a, int b) { return score[a] == score[b] ? a < b : score[a] > score[b]; });
            auto original = cand;
            cand.clear();
            for (int r : order)
                cand.push_back(original[r]);
            if (none_of(cand.begin(), cand.end(), [&](int i) { return contains(q.positives, i); }))
                return;
#endif
#ifdef FOCUS
            Focus attention(snap, q);
#endif
            int n = 0;
#ifdef SEQUENCE
            Context hist(snap, q, model);
            const auto sample = [&](int r) {
#ifdef GRAPH
                return true;
#endif
                int i = cand[r];
                uint32_t h = mix(uint32_t(snap.items[i].id) ^ mix(q.uid) ^ mix(snap.t));
                return !train || contains(q.positives, i) || r < 6 || h % (r < 64 ? 8 : 36) == 0;
            };
            for (int r = 0; r < int(cand.size()); r++)
                n += sample(r);
#else
            auto sampled=[&](int i){
#ifdef MINE
                return true;
#endif
                return !train || contains(q.positives,i) || mix(uint32_t(snap.items[i].id)^mix(q.uid)^mix(snap.t))%(trainHead?4:24)==0;
            };
            for(int i:cand) n+=sampled(i);
#endif
            int header[] = {-snap.t / DAY,           snap.g.market.gid,       q.row,   q.uid,
                            snap.items[q.anchor].id, int(q.positives.size()), q.known, n};
            sink.push(header);
#ifdef SEQUENCE
            sink.push(hist.tokens);
#endif
            rows += n;
            for (int r = 0; r < int(cand.size()); ++r) {
                int i = cand[r];
#ifdef SEQUENCE
                if (!sample(r))
                    continue;
#else
                if(!sampled(i))continue;
#endif
                vector<string> names;
                static thread_local bool first = true;
                int originalRank = min(K, r);
#ifdef MINE
                originalRank = order[r];
#endif
                auto f =
                    snap.features(q, i, originalRank, geo, context..., first ? &names : nullptr);
                if (first) {
                    lock_guard<mutex> guard(outputLock);
                    if (!saved) {
                        ofstream file(out + "/features.txt");
                        for (auto &name : names)
                            file << name << "\n";
                        saved = true;
                    }
                    first = false;
                }
                sink.push(snap.items[i].id);
                sink.push(int(contains(q.positives, i)));
                auto p = reinterpret_cast<const char *>(f.data());
                sink.buf.insert(sink.buf.end(), p, p + f.size() * sizeof(float));
#ifdef SEQUENCE
                sink.push(hist.candidate(i, snap, model));
#ifdef GRAPH
                sink.push(graphs.features(i, q.u));
#endif
#endif
#ifdef FOCUS
                sink.push(attention.features(i));
#endif
#ifdef MINE
                sink.push(float(score[originalRank]));
#endif
            }
#ifdef GRAPH
            graphs.clear(cand);
#endif
            if (sink.buf.size() >= 1 << 20)
                sink.flush();
        });
    }
    countRows += rows;
    countHits += hits;
    countQueries += snap.qs.size();
}
int main(int argc, char **argv) {
    if (argc < 7) {
        cerr << "engine CACHE OUTPUT_DIR OLDEST NEWEST FULL_DAYS THREADS [mask.bin|head]\n";
        return 1;
    }
    root = argv[1];
    out = argv[2];
    int oldest = stoi(argv[3]), newest = stoi(argv[4]), full = stoi(argv[5]),
        threads = stoi(argv[6]);
    if (!filesystem::exists(root + "/ready") || (newest == 0 && oldest != 0))
        return 2;
    vector<char> mask;
    if (argc == 8) {
        trainHead = string(argv[7]) == "head";
        if (trainHead && newest <= full)
            return 5;
        if (!trainHead) {
            mask = readBin<char>(argv[7]);
            if (mask.empty())
                return 3;
        }
    }
    vector<Market> jobs;
    ifstream f(root + "/markets.tsv");
    Market m;
    while (f >> m.gid >> m.cat >> m.reg)
        jobs.push_back(m);
    if (jobs.empty())
        return 4;
    vector<uintmax_t> sizes(jobs.size());
    for (auto m : jobs) {
        error_code ec;
        auto n = filesystem::file_size(root + "/e" + to_string(m.gid) + ".bin", ec);
        sizes[m.gid] = ec ? 0 : n;
    }
    sort(jobs.begin(), jobs.end(), [&](Market x, Market y) { return sizes[x.gid] > sizes[y.gid]; });
    auto messages = readBin<Contact>(root + "/messages.bin");
    firstMsg.reserve(messages.size());
    for (auto v : messages) {
        auto r = firstMsg.emplace(pairKey(v.user, v.id), v.t);
        if (!r.second)
            r.first->second = min(v.t, r.first->second);
    }
    atomic<int> index(0);
    auto worker = [&]() {
        Sink sink;
        for (;;) {
            int j = index++;
            if (j >= int(jobs.size()))
                break;
            Group g(jobs[j], newest == 0, mask);
            if (!newest && g.queries.empty())
                continue;
            for (int day = oldest; day >= newest; --day) {
                Snapshot snap(g, -day * DAY);
                process(snap, sink, full);
            }
            if ((j + 1) % 400 == 0 || j == 24 || j == 99)
                cerr << j + 1 << " markets, " << countQueries.load() << " queries, "
                     << countRows.load() << " rows\n";
        }
    };
    vector<thread> pool;
    for (int i = 0; i < threads; i++)
        pool.emplace_back(worker);
    for (auto &th : pool)
        th.join();
    cerr << "Total " << countQueries << " queries, " << countRows << " rows, " << countHits
         << " relevant retrieved\n";
}
