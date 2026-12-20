// Included after item2vec.hpp. One binary graph per market and snapshot.
// Nodes are users, then items. D^{-1/2} A D^{-1/2} is symmetric so its
// two-layer polynomial applies both in forward and reverse mode.
struct LightGCN {
    const Snapshot &s;
    int nu;
    vector<Vec> z;
    vector<float> w;
    uint32_t rng = 7234921;
    int sample(int n) {
        rng = mix(rng + 793);
        return (uint64_t(rng) * n) >> 32;
    }
    void propagate(const vector<Vec> &x, vector<Vec> &y) const {
        fill(y.begin(), y.end(), Vec{});
        for (int k = 0; k < int(s.links.size()); ++k) {
            auto &l = s.links[k];
            int u = l.u, i = nu + l.i;
            for (int d = 0; d < DIM; ++d) {
                y[u][d] += w[k] * x[i][d];
                y[i][d] += w[k] * x[u][d];
            }
        }
    }
    // (I+S+S^2)/3. Reuse memory for the two hops.
    void avg(const vector<Vec> &x, vector<Vec> &y, vector<Vec> &tmp) const {
        propagate(x, tmp);
        propagate(tmp, y);
        for (size_t j = 0; j < x.size(); j++)
            for (int d = 0; d < DIM; ++d)
                y[j][d] = (y[j][d] + tmp[j][d] + x[j][d]) / 3.f;
    }
    LightGCN(const Snapshot &snap, const Item2Vec &init)
        : s(snap), nu(s.users.size()), z(nu + s.items.size()), w(s.links.size()) {
        if (s.links.empty())
            return;
        vector<Vec> e(z.size()), tmp(z.size()), grad(z.size());
        vector<int> seen(s.items.size(), -1);
        for (size_t k = 0; k < s.links.size(); ++k) {
            auto &l = s.links[k];
            auto &u = s.users[l.u];
            w[k] = 1.f / sqrtf(float(u.end - u.start) * s.items[l.i].users);
        }
        for (int j = 0; j < int(e.size()); ++j) {
            if (j >= nu && !s.items[j - nu].users)
                continue;
            uint32_t seed = j < nu ? mix(s.users[j].uid) : mix(s.items[j - nu].id ^ 6173);
            for (int d = 0; d < DIM; d++) {
                seed = mix(seed + 331);
                e[j][d] = (int(seed & 65535) - 32768) * .000003f;
                if (j >= nu)
                    e[j][d] += 1.5f * init.embeddings[j - nu][d];
            }
        }
        // Two sampled full-batch BPR steps, 1 or 2 positives per user,
        // popularity negatives excluding all items previously touched.
        for (int epoch = 0; epoch < 2; ++epoch) {
            avg(e, z, tmp);
            fill(grad.begin(), grad.end(), Vec{});
            for (int u = 0; u < nu; ++u) {
                auto &p = s.users[u];
                int n = p.end - p.start, stamp = epoch * nu + u;
                for (int k = p.start; k < p.end; ++k)
                    seen[s.links[k].i] = stamp;
                for (int b = 0; b < min(2, n); b++) {
                    int i = nu + s.links[p.start + sample(n)].i, j = -1;
                    for (int tries = 0; tries < 8; ++tries) {
                        int a = s.links[sample(s.links.size())].i;
                        if (seen[a] != stamp) {
                            j = nu + a;
                            break;
                        }
                    }
                    if (j < 0)
                        continue;
                    float coeff = 1.f / (1.f + expf(dot(z[u], z[i]) - dot(z[u], z[j])));
                    for (int d = 0; d < DIM; ++d) {
                        grad[u][d] += coeff * (z[i][d] - z[j][d]);
                        grad[i][d] += coeff * z[u][d];
                        grad[j][d] -= coeff * z[u][d];
                    }
                }
            }
            avg(grad, z, tmp);
            for (size_t j = 0; j < e.size(); j++) {
                float step = .85f / sqrtf(max(1.f, dot(z[j], z[j])));
                for (int d = 0; d < DIM; ++d)
                    e[j][d] = .999f * e[j][d] + step * z[j][d];
            }
        }
        avg(e, z, tmp);
    }
};
struct Graphs {
    Snapshot &s;
    LightGCN net;
    struct RP {
        float mass = 0, other = 0, anchor = 0, recent = 0, msg = 0, best = 0;
    };
    vector<RP> rp;
    vector<float> sim, penalty;
    vector<int> active, touched;
    vector<unsigned char> membership;
    Vec user{}, anchor{};
    int baseN = 0;
    Graphs(Snapshot &s, const Item2Vec &init)
        : s(s), net(s, init), rp(s.items.size()), sim(s.items.size()), penalty(s.items.size()),
          membership(s.items.size()) {
        for (int i = 0; i < int(s.items.size()); ++i)
            if (s.items[i].users) {
                penalty[i] = 1.f / sqrtf(s.items[i].users);
                if (s.items[i].active)
                    active.push_back(i);
            }
    }
    void expand(const Target &q, int qi, vector<int> &cand) {
        baseN = cand.size();
        for (int i : touched)
            rp[i] = RP{};
        touched.clear();
        user = q.u < 0 ? Vec{} : net.z[q.u];
        anchor = net.z[net.nu + q.anchor];
        // Exact RP3beta. alpha=1, beta=.5. Sum all length-three paths
        // u->i->v->j. Keep separate statistics for non-self paths.
        if (q.u >= 0) {
            auto &b = s.users[q.u];
            for (int k = b.start; k < b.end; ++k) {
                auto &seed = s.links[k];
                int i = seed.i;
                float prior = 1.f / float(b.end - b.start) / s.items[i].users;
                float recent = seed.intent() / (1.f + (s.t - seed.last) / 43200.f);
                for (int a = s.starts[i]; a < s.starts[i + 1]; ++a) {
                    int v = s.links[s.inverted[a]].u;
                    auto &h = s.users[v];
                    float mass = prior / (h.end - h.start);
                    for (int f = h.start; f < h.end; ++f) {
                        auto &l = s.links[f];
                        int j = l.i;
                        RP &x = rp[j];
                        if (!x.mass)
                            touched.push_back(j);
                        x.mass += mass;
                        if (v != q.u) {
                            x.other += mass;
                            x.anchor += mass * (i == q.anchor);
                            x.recent += mass * recent;
                            x.msg += mass * (l.msg != NEVER);
                            x.best = max(x.best, mass);
                        }
                    }
                }
            }
        }
        for (int i : cand)
            membership[i] = 1;
        // Each channel proposes 32 additional eligible items outside the
        // original pool independently. Bits 2 and 4 can overlap.
        auto add = [&](vector<int> &ids, int bit, auto score) {
            auto better = [&](int i, int j) {
                float x = score(i), y = score(j);
                return x != y ? x > y : s.items[i].id < s.items[j].id;
            };
            size_t end = 0;
            int take = 0;
            while (end < ids.size() && take < 32) {
                size_t stop = min(ids.size(), end + 48);
                partial_sort(ids.begin() + end, ids.begin() + stop, ids.end(), better);
                for (; end < stop && take < 32; ++end) {
                    int i = ids[end];
                    if (i == q.anchor || contacted(q.uid, s.items[i].id, s.t))
                        continue;
                    if (!membership[i])
                        cand.push_back(i);
                    membership[i] |= bit;
                    take++;
                    if (s.stamps[i] != qi) {
                        s.signals[i] = Signal{};
                        s.stamps[i] = qi;
                    }
                }
            }
        };
        vector<int> ids;
        for (int i : touched)
            if (s.items[i].active && !membership[i])
                ids.push_back(i);
        add(ids, 2, [&](int i) { return rp[i].mass * penalty[i]; });
        ids.clear();
        if (q.u >= 0) {
            ids.reserve(active.size());
            for (int i : active) {
                sim[i] = dot(user, net.z[net.nu + i]);
                if (!(membership[i] & 1) && sim[i] > 0)
                    ids.push_back(i);
            }
            add(ids, 4, [&](int i) { return sim[i]; });
        }
    }
    array<float, 13> features(int i, int u) const {
        auto &a = rp[i];
        float p = penalty[i];
        auto &x = net.z[net.nu + i];
        float norm = sqrtf(dot(x, x)), sc = u < 0 ? 0.f : sim[i];
        float ax = dot(x, anchor);
        return {float(membership[i]),
                a.mass * p,
                a.other * p,
                a.anchor * p,
                a.recent * p,
                a.msg * p,
                a.best * p,
                a.msg / (a.other + 1e-10f),
                sc,
                sc / (norm * sqrtf(dot(user, user)) + 1e-7f),
                ax,
                ax / (norm * sqrtf(dot(anchor, anchor)) + 1e-7f),
                norm};
    }
    void clear(const vector<int> &cand) {
        for (int i : cand)
            membership[i] = 0;
    }
};
