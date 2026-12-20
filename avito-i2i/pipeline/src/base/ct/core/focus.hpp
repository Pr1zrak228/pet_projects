// Extra pointwise features of a candidate and a prefix-only buyer profile.
// These contain neither the scores nor the origins of RP3beta / LightGCN.
struct Focus {
    const Snapshot &s;
    const Target &q;
    struct Pref {
        int n = 0, f = 0, m = 0, mf = 0, delayed = 0, quick = 0, repeat = 0, attention = 0;
        int latest = NEVER, lm = NEVER, lf = NEVER;
        float dwell = 0, exposure = 0, fresh = 0, interest = 0;
        float lp = 0, lc = 0, age = 0;
        void add(const Link &l, const Item &it, int t) {
            ++n;
            f += l.fav != NEVER;
            m += l.msg != NEVER;
            mf += l.fav != NEVER && l.msg >= l.fav;
            delayed += l.msg != NEVER && l.msg - l.first >= 1800;
            quick += l.msg != NEVER && l.msg - l.first <= 90;
            repeat += l.n >= 2;
            attention += l.maxgap >= 20;
            latest = max(latest, l.last);
            lm = max(lm, l.msg);
            lf = max(lf, l.fav);
            float z = 1.f / (1.f + float(t - l.last) / 7200.f);
            exposure += z;
            interest += z * l.intent();
            dwell += l.dwell;
            fresh += l.first - it.first < 3600;
            lp += log1pf(it.users);
            lc += log1pf(it.msg);
            age += log1pf(float(t - it.first) / 3600.f);
        }
    };
    Pref all, orders, hot;
    unordered_map<int, Pref> loc;
    vector<int> times, pauses, dwell, msgTimes, favTimes, viewTimes;
    int lastOrder = -1, lastFav = -1, longest = 0, maxn = 0;
    Focus(const Snapshot &snap, const Target &query) : s(snap), q(query) {
        if (q.u < 0)
            return;
        auto &u = s.users[q.u];
        for (int k = u.start; k < u.end; ++k) {
            auto &l = s.links[k];
            auto &it = s.items[l.i];
            all.add(l, it, s.t);
            loc[it.loc].add(l, it, s.t);
            if (l.last >= s.t - 7200)
                hot.add(l, it, s.t);
            if (l.msg != NEVER) {
                orders.add(l, it, s.t);
                msgTimes.push_back(l.msg);
                if (lastOrder < 0 || l.msg > s.links[lastOrder].msg)
                    lastOrder = k;
            }
            if (l.fav != NEVER) {
                favTimes.push_back(l.fav);
                if (lastFav < 0 || l.fav > s.links[lastFav].fav)
                    lastFav = k;
            }
            if (l.view != NEVER)
                viewTimes.push_back(l.view);
            times.push_back(l.last);
            pauses.push_back(l.maxgap);
            dwell.push_back(l.dwell);
            longest = max(longest, l.dwell);
            maxn = max(maxn, l.n);
        }
        for (auto v : {&times, &pauses, &dwell, &msgTimes, &favTimes, &viewTimes})
            sort(v->begin(), v->end());
    }
    static int above(const vector<int> &a, int x) {
        return int(a.end() - upper_bound(a.begin(), a.end(), x));
    }
    static float density(const vector<int> &a, int t, int span) {
        return float(upper_bound(a.begin(), a.end(), t + span) -
                     lower_bound(a.begin(), a.end(), t - span));
    }
    array<float, 48> features(int i) const {
        auto &x = s.items[i];
        auto &sig = s.signals[i];
        bool own = sig.idx >= 0;
        const Link empty{-1, -1, NEVER, NEVER};
        auto &v = own ? s.links[sig.idx] : empty;
        auto it = loc.find(x.loc);
        const Pref blank;
        auto &b = it == loc.end() ? blank : it->second;
        float p = log1pf(x.users), c = log1pf(x.msg), age = log1pf(float(s.t - x.first) / 3600.f);
        float ap = (orders.lp + 2 * all.lp / max(all.n, 1)) / (orders.n + 2);
        float ac = (orders.lc + 2 * all.lc / max(all.n, 1)) / (orders.n + 2);
        float aa = (orders.age + 2 * all.age / max(all.n, 1)) / (orders.n + 2);
        float others = max(0, x.users - int(own));
        float unseenTime = float(s.t - (own && v.last == x.last ? x.recent2 : x.last));
        return {
            // Last contact, attention and location affinities.
            float(lastOrder >= 0 && s.items[s.links[lastOrder].i].loc == x.loc),
            float(lastFav >= 0 && s.items[s.links[lastFav].i].loc == x.loc), float(s.t - b.lm),
            float(s.t - b.lf), b.exposure / (.2f + all.exposure), b.interest / (.2f + all.interest),
            b.dwell / (20 + all.dwell), (b.m + .2f) / (all.m + 1.f), (b.f + .2f) / (all.f + 1.f),
            (b.m + .25f) / (b.n + 2.f), (b.f + .25f) / (b.n + 2.f), fabsf(p - ap), fabsf(c - ac),
            fabsf(age - aa), p - ap, c - ac, age - aa,
            // Conversion habits and temporal concentration.
            all.mf / (.5f + all.f), all.quick / (.5f + all.m), all.delayed / (.5f + all.m),
            all.attention / (2.f + all.n), all.fresh / (2.f + all.n), hot.exposure, float(hot.m),
            float(hot.f), float(hot.attention),
            // Within-profile rank and temporal proximity. The original time
            // gap fields have already been censored at the common cutoff.
            own ? v.dwell / (5.f + longest) : 0.f, own ? v.n / (1.f + maxn) : 0.f,
            own ? float(above(dwell, v.dwell)) : -1.f, own ? float(above(pauses, v.maxgap)) : -1.f,
            own ? float(above(viewTimes, v.view)) : -1.f,
            own ? float(above(msgTimes, v.last)) : -1.f,
            own ? float(above(favTimes, v.last)) : -1.f, own ? density(times, v.last, 120) : 0.f,
            own ? density(times, v.last, 900) : 0.f, own ? density(msgTimes, v.last, 600) : 0.f,
            own ? density(favTimes, v.last, 600) : 0.f, own ? float(v.first - x.first) : -1.f,
            own ? float(v.last - x.first) : -1.f, own ? float(v.last - all.lm) : 0.f,
            // Other buyers' evidence, normalized for exposure and age.
            (x.msg + .2f) / (others + 3.f), (x.fav - float(v.fav != NEVER) + .25f) / (others + 4.f),
            (x.totalDwell - min(300, v.dwell) + 25.f) / (others + 2.f),
            (x.msg + .5f) / (x.posDwell + 3.f),
            unseenTime * (others + 1) / (s.t - x.first + 3600.f), unseenTime * (x.u1 + 1) / 86400.f,
            (x.msg30 + .2f) / (x.user30 + 3.f), (x.m6h + .3f) / (x.u6h + 5.f)};
    }
};
