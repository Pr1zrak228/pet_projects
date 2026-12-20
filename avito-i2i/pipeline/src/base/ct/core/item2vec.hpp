// Tied-embedding skip-gram with negative sampling. Train independently per
// market and cutoff. Only prefix Links are used, never targets or catalog order.
constexpr int DIM = 24, LEN = 16, TOKEN = 16;
using Vec = array<float, DIM>;
inline float dot(const Vec &a, const Vec &b) {
    float s[4] = {};
    for (int i = 0; i < DIM; i += 4)
        for (int j = 0; j < 4; ++j)
            s[j] += a[i + j] * b[i + j];
    return (s[0] + s[1]) + (s[2] + s[3]);
}
struct Item2Vec {
    vector<Vec> embeddings;
    uint32_t state = 67321;
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    static float logistic(float z) {
        static const auto table = []() {
            array<float, 2049> ar{};
            for (int k = 0; k <= 2048; ++k)
                ar[k] = 1.f / (1.f + expf((1024 - k) / 128.f));
            return ar;
        }();
        return table[clamp(int(128 * z) + 1024, 0, 2048)];
    }
    inline void learn(int src, int ctx, float rate, const vector<Link> &links) {
        Vec &a = embeddings[src], delta{};
        // Three unigram negatives, one positive, fixed intercept.
        for (int k = 0; k < 4; k++) {
            int j = k == 0 ? ctx : links[(uint64_t(next()) * links.size()) >> 32].i;
            if (j == src || (k && j == ctx))
                continue;
            Vec &b = embeddings[j];
            float g = rate * ((k == 0) - logistic(dot(a, b) - 1.3f));
            for (int l = 0; l < DIM; ++l) {
                delta[l] += g * b[l];
                b[l] += g * a[l];
            }
        }
        for (int l = 0; l < DIM; ++l)
            a[l] += delta[l];
        float norm = dot(a, a);
        if (norm > 9.f)
            for (float &x : a)
                x *= 3.f / sqrtf(norm);
    }
    Item2Vec(const Snapshot &s) : embeddings(s.items.size()) {
        vector<uint8_t> trained(s.items.size(), 0);
        for (size_t i = 0; i < s.items.size(); i++) {
            if (!s.items[i].users)
                continue;
            uint32_t seed = uint32_t(s.items[i].id);
            for (float &x : embeddings[i]) {
                seed = mix(seed + 91871);
                x = (int(seed & 65535) - 32768) * .000009f;
            }
        }
        // Each buyer's items are ordered by first encounter. Two forward
        // offsets sample a short skip-gram window, in both traversal orders.
        for (int epoch = 0; epoch < 2; epoch++) {
            for (auto &buyer : s.users) {
                int n = buyer.end - buyer.start;
                if (n < 2)
                    continue;
                for (int p = 0; p < n - 1; p++) {
                    int anchor = epoch ? buyer.end - 1 - p : buyer.start + p;
                    const auto &a = s.links[anchor];
                    int span = min(5, n - 1 - p);
                    for (int k = 0; k < 1 + (span > 1); k++) {
                        int dist = k ? 2 + (next() % (span - 1)) : 1;
                        const auto &b = s.links[anchor + (epoch ? -dist : dist)];
                        int gap = abs(a.first - b.first);
                        if (gap > DAY * 3)
                            continue;
                        float lr = (epoch ? .083f : .115f) * (gap <= 1800 ? 1.f : .52f);
                        if (a.msg != NEVER || b.msg != NEVER)
                            lr *= 1.18f;
                        learn(a.i, b.i, lr, s.links);
                        trained[a.i] = trained[b.i] = 1;
                    }
                }
            }
        }
        for (size_t i = 0; i < embeddings.size(); ++i) {
            Vec &a = embeddings[i];
            if (!trained[i]) {
                a.fill(0);
                continue;
            }
            float f = 1.f / sqrtf(1e-9f + dot(a, a));
            for (float &x : a)
                x *= f;
        }
    }
};
struct Context {
    array<int, LEN> ids;
    // Prefix-only token descriptors followed by a rotation-invariant Gram row.
    array<array<float, TOKEN + LEN>, LEN> tokens{};
    Context(const Snapshot &s, const Target &q, const Item2Vec &model) {
        ids.fill(-1);
        if (q.u < 0)
            return;
        const auto &u = s.users[q.u];
        for (int k = u.start; k < u.end; k++) {
            auto &l = s.links[k];
            auto &v = s.signals[l.i];
            int z = v.pos;
            if (z < 0 || z >= LEN)
                continue;
            ids[z] = l.i;
            auto &x = s.items[l.i];
            auto &a = tokens[z];
            a[0] = 1;
            a[1] = l.i == q.anchor;
            a[2] = l.fav != NEVER;
            a[3] = l.msg != NEVER;
            a[4] = log1pf(l.n) / 2;
            a[5] = log1pf(l.sessions) / 2;
            a[6] = log1pf((s.t - l.last) / 60.f) / 10;
            a[7] = log1pf((l.last - l.first) / 60.f) / 10;
            a[8] = log1pf(l.dwell) / 6;
            a[9] = x.loc == s.items[q.anchor].loc;
            a[10] = v.session == 0;
            a[11] = log1pf(max(v.since, 0)) / 10;
            a[12] = log1pf(x.users) / 7;
            a[13] = log1pf(x.msg) / 4;
            a[14] = log1pf(l.activeViews) / 2;
            a[15] = l.gap < 0;
        }
        for (int j = 0; j < LEN && ids[j] >= 0; ++j)
            for (int k = 0; k < LEN && ids[k] >= 0; ++k)
                tokens[j][TOKEN + k] = dot(model.embeddings[ids[j]], model.embeddings[ids[k]]);
    }
    array<float, LEN * 3> candidate(int i, const Snapshot &s, const Item2Vec &model) const {
        array<float, LEN * 3> tail{};
        auto &sig = s.signals[i];
        for (int j = 0; j < LEN && ids[j] >= 0; ++j) {
            int seed = ids[j];
            tail[j] = dot(model.embeddings[seed], model.embeddings[i]);
            tail[LEN + j] = log1pf(sig.bySource[j] * 20);
            tail[2 * LEN + j] = seed == i ? 2.f : float(s.items[seed].loc == s.items[i].loc);
        }
        return tail;
    }
};
