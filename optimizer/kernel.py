"""
Berthama e kerkimit (Large Neighborhood Search), e kompajluar me numba.

Nje iteracion: prish nje zone te planit -> rindertoje me insertim greedy -> pranoje ose ktheje mbrapa.
Asgje s'eshte e rastit: cila zone, sa detyra dhe cila rregull perdoren percaktohet nga numerues ciklike,
kurse pranimi behet me prag qe zbret ne zero (threshold accepting). Numri i iteracioneve eshte fiks.
"""
from collections import namedtuple

import numpy as np
from numba import njit

BIG = 2_000_000_000
NEG = -1e300

# Te dhenat e pandryshueshme te (nen)problemit. df[u,v] = d(u,v), dt[v,u] = d(u,v).
Data = namedtuple("Data", "df dt tail head tm two mand pure can cls near T dep avg_val avg_tm dens")

# Gjendja e nje kerkimi. Vargjet e rrugeve jane matrica [kamioni, pozita].
State = namedtuple("State", "seq hd tl lk n time rval r_of p_of bonus val "
                            "b_seq b_n ver b_ver dirty touched removed cand routes c_mark r_mark "
                            "memo_key memo_ver memo_d memo_s memo_a cd cs ca ks kf kq q f out fac")

# indekset e numeruesve te plote (S.q) dhe atyre real (S.f)
STAMP, ND, NREM, NC, NR, MARK, VER, MISS, TOTAL, S_MISS, S_TOTAL, BLINK, BMOD, KEEP = range(14)
VALUE, BON, S_VALUE, S_BON, MU, ROOM, PEN, S_PEN, LAM, FLOOR = range(10)


def make_state(D, max_cand=96):
    k, c = len(D.tm), len(D.cls)
    w = k + 4
    size = 1024
    while size < 2 * k * c and size < (1 << 20):
        size <<= 1
    i4, i8, f8 = np.int32, np.int64, np.float64
    return State(
        np.zeros((c, w), i4), np.zeros((c, w), i4), np.zeros((c, w), i4), np.zeros((c, w), i4),
        np.zeros(c, i8), np.zeros(c, i8), np.zeros(c, f8), np.full(k, -1, i4), np.zeros(k, i4),
        np.zeros(k, f8), np.zeros(D.pure.shape, f8),
        np.zeros((c, w), i4), np.zeros(c, i8), np.zeros(c, i8), np.zeros(c, i8), np.zeros(c, i8),
        np.zeros(c, i8), np.zeros(4 * k + 16, i4), np.zeros(k + 1, i4), np.zeros(c + 1, i4),
        np.zeros(k, i8), np.zeros(c, i8),
        np.zeros(size, i8), np.zeros(size, i8), np.zeros(size, i4), np.zeros(size, i4), np.zeros(size, i4),
        np.zeros((max_cand, c), i8), np.zeros((max_cand, c), i4), np.zeros((max_cand, c), i4),
        np.zeros(max_cand, f8), np.zeros(max_cand, f8), np.zeros(max_cand, i8),
        np.zeros(16, i8), np.zeros(16, f8), np.zeros((c, w), i4), np.ones(c, f8))


jit = njit(cache=True, nogil=True, error_model="numpy")
try:                                               # pa numerim referencash: rreth 6 here me shpejt, rezultat identik
    core = njit(cache=True, nogil=True, error_model="numpy", _nrt=False)
except Exception:                                  # nese nje version i numba s'e njeh kete opsion
    core = jit


# ---------------------------------------------------------------------------- distancat

@jit
def sssp(ptr, to, wt, src, dist, heap):
    """Dijkstra me heap binar; celesi = koha * 2^32 + nyja."""
    dist[:] = 1_000_000_000
    dist[src] = 0
    heap[0] = src
    size = 1
    while size:
        top = heap[0]
        size -= 1
        x = heap[size]
        i = 0
        while True:
            ch = 2 * i + 1
            if ch >= size:
                break
            if ch + 1 < size and heap[ch + 1] < heap[ch]:
                ch += 1
            if heap[ch] >= x:
                break
            heap[i] = heap[ch]
            i = ch
        heap[i] = x
        d, u = top >> 32, top & 0xFFFFFFFF
        if d != dist[u]:
            continue
        for e in range(ptr[u], ptr[u + 1]):
            v, nd = to[e], d + wt[e]
            if nd < dist[v]:
                dist[v] = nd
                key = (nd << 32) | v
                i = size
                size += 1
                while i > 0:
                    p = (i - 1) >> 1
                    if heap[p] <= key:
                        break
                    heap[i] = heap[p]
                    i = p
                heap[i] = key


@jit
def distance_rows(ptr, to, wt, nodes, lo, hi, df):
    """Plotesohen rreshtat lo..hi te matrices kompakte (vetem nyjet qe duhen)."""
    n, m = len(ptr) - 1, len(nodes)
    dist, heap = np.zeros(n, np.int64), np.zeros(len(to) + 8, np.int64)
    for i in range(lo, hi):
        sssp(ptr, to, wt, nodes[i], dist, heap)
        for j in range(m):
            df[i, j] = dist[nodes[j]]


@jit
def near_rows(df, tail, head, lo, hi, near):
    """Fqinjet me te afert te cdo detyre (distanca minimale ndermjet skajeve)."""
    k, cnt = len(tail) // 2, near.shape[1]
    key = np.zeros(k, np.int64)
    for i in range(lo, hi):
        a, b = tail[2 * i], head[2 * i]
        for j in range(k):
            x, y = tail[2 * j], head[2 * j]
            d = min(min(df[a, x], df[a, y]), min(df[b, x], df[b, y]))
            key[j] = d * k + j
        key[i] = 9_000_000_000_000_000_000
        part = np.partition(key, cnt - 1)[:cnt] if cnt < k else key.copy()
        part.sort()
        for j in range(cnt):
            near[i, j] = part[j] % k


# ---------------------------------------------------------------------------- gjendja

@core
def copy_row(dst, src, r, m):
    for p in range(m):
        dst[r, p] = src[r, p]


@core
def set_bonus(D, S, k, b):
    S.bonus[k] = b
    for c in range(D.pure.shape[0]):
        S.val[c, k] = max(D.pure[c, k] + b, 1e-12) if D.can[c, k] else -1.0


@core
def price(D, S, t):
    """Cmimi marzhinal i nje sekonde te kamioni me kohe t: dyshemeja + (t/T)^8 (gati falas kur ka vend, i plote kur eshte plot)."""
    if S.f[FLOOR] == 1.0:
        return 1.0
    x = t / D.T
    x *= x
    x *= x
    return S.f[FLOOR] + (1 - S.f[FLOOR]) * x * x


@core
def penalty(D, S, t):
    """Integrali i cmimit: 'kostoja' e gjithe kohes se nje kamioni (konveks ne t)."""
    if S.f[FLOOR] == 1.0:
        return S.f[LAM] * t
    x = t / D.T
    y = x * x
    y *= y
    return S.f[LAM] * (S.f[FLOOR] * t + (1 - S.f[FLOOR]) * D.T * y * y * x / 9)


@core
def rebuild(D, S, r):
    """Rillogarit lidhjet, kohen dhe vleren e kamionit r nga vargu i harqeve."""
    u, t, v, c = D.dep, 0, 0.0, D.cls[r]
    m = S.n[r]
    for p in range(m):
        a = S.seq[r, p]
        k = a >> 1
        x = D.tail[a]
        S.hd[r, p], S.tl[r, p], S.lk[r, p] = u, x, D.df[u, x]
        t += S.lk[r, p] + D.tm[k]
        v += D.pure[c, k]
        u = D.head[a]
        S.r_of[k], S.p_of[k] = r, p
    S.hd[r, m], S.tl[r, m], S.lk[r, m] = u, D.dep, D.df[u, D.dep]
    S.time[r], S.rval[r] = t + S.lk[r, m], v
    S.q[VER] += 1
    S.ver[r] = S.q[VER]


@core
def touch(S, r):
    q = S.q
    if S.dirty[r] == q[STAMP]:
        return
    S.dirty[r] = q[STAMP]
    S.touched[q[ND]] = r
    q[ND] += 1
    S.b_n[r], S.b_ver[r] = S.n[r], S.ver[r]
    copy_row(S.b_seq, S.seq, r, S.n[r])


@core
def begin(S):
    q, f = S.q, S.f
    q[STAMP] += 1
    q[ND] = q[NREM] = 0
    q[S_MISS], q[S_TOTAL], f[S_VALUE], f[S_BON], f[S_PEN] = q[MISS], q[TOTAL], f[VALUE], f[BON], f[PEN]


@core
def rollback(D, S):
    q, f = S.q, S.f
    for i in range(q[ND]):
        r = S.touched[i]
        for p in range(S.n[r]):
            S.r_of[S.seq[r, p] >> 1] = -1
    for i in range(q[ND]):
        r = S.touched[i]
        S.n[r] = S.b_n[r]
        copy_row(S.seq, S.b_seq, r, S.n[r])
        rebuild(D, S, r)
        S.ver[r] = S.b_ver[r]
    q[MISS], q[TOTAL], f[VALUE], f[BON], f[PEN] = q[S_MISS], q[S_TOTAL], f[S_VALUE], f[S_BON], f[S_PEN]


@core
def remove_range(D, S, r, i, j):
    touch(S, r)
    q, f = S.q, S.f
    f[VALUE] -= S.rval[r]
    q[TOTAL] -= S.time[r]
    f[PEN] -= penalty(D, S, S.time[r])
    m = S.n[r]
    for p in range(i, j):
        k = S.seq[r, p] >> 1
        S.r_of[k] = -1
        if D.mand[k]:
            q[MISS] += 1
            f[BON] -= S.bonus[k]
        S.removed[q[NREM]] = k
        q[NREM] += 1
    for p in range(j, m):
        S.seq[r, p - j + i] = S.seq[r, p]
    S.n[r] = m - (j - i)
    rebuild(D, S, r)
    f[VALUE] += S.rval[r]
    q[TOTAL] += S.time[r]
    f[PEN] += penalty(D, S, S.time[r])


@core
def insert_at(D, S, r, p, arc):
    touch(S, r)
    q, f = S.q, S.f
    f[VALUE] -= S.rval[r]
    q[TOTAL] -= S.time[r]
    f[PEN] -= penalty(D, S, S.time[r])
    for x in range(S.n[r], p, -1):
        S.seq[r, x] = S.seq[r, x - 1]
    S.seq[r, p] = arc
    S.n[r] += 1
    k = arc >> 1
    if D.mand[k]:
        q[MISS] -= 1
        f[BON] += S.bonus[k]
    rebuild(D, S, r)
    f[VALUE] += S.rval[r]
    q[TOTAL] += S.time[r]
    f[PEN] += penalty(D, S, S.time[r])


@core
def load(D, S, seq, n, weight, bonus0, lam, floor):
    """Vendos planin fillestar dhe pastron memorien e kerkimit te kaluar."""
    q, f = S.q, S.f
    keep = q[VER]
    q[:] = 0
    q[VER] = keep                                  # versionet s'perseriten: memo-ja mbetet e sakte
    f[:] = 0.0
    f[LAM], f[FLOOR] = lam, floor
    S.dirty[:] = 0
    S.c_mark[:] = 0
    S.r_mark[:] = 0
    S.r_of[:] = -1
    for k in range(len(D.tm)):
        set_bonus(D, S, k, bonus0 * D.avg_val * weight[k] if D.mand[k] else 0.0)
        q[MISS] += D.mand[k]
    for r in range(len(n)):
        S.n[r] = n[r]
        copy_row(S.seq, seq, r, n[r])
        rebuild(D, S, r)
        f[VALUE] += S.rval[r]
        q[TOTAL] += S.time[r]
        f[PEN] += penalty(D, S, S.time[r])
        S.fac[r] = price(D, S, S.time[r])
        for p in range(n[r]):
            k = S.seq[r, p] >> 1
            if D.mand[k]:
                q[MISS] -= 1
                f[BON] += S.bonus[k]


# ---------------------------------------------------------------------------- insertimi

@core
def scan(a, b, h, t, l, m, bound):
    best = bound
    for p in range(m):
        d = a[h[p]] + b[t[p]] - l[p]
        best = d if d < best else best
    return best


@core
def best_slot(D, S, k, r):
    """Koha shtese me e vogel per ta futur detyren k te kamioni r: (shtesa, pozita, harku)."""
    m, room = S.n[r] + 1, D.T - S.time[r] - D.tm[k]
    x, y = D.tail[2 * k], D.head[2 * k]
    h, t, l = S.hd[r], S.tl[r], S.lk[r]
    a, b = D.dt[x], D.df[y]
    d1 = scan(a, b, h, t, l, m, room + 1)
    d2 = BIG
    if D.two[k]:
        d2 = scan(D.dt[y], D.df[x], h, t, l, m, min(d1, room + 1))
    arc, d = 2 * k, d1
    if d2 < d1:
        arc, d, a, b = 2 * k + 1, d2, D.dt[y], D.df[x]
    if d > room:
        return BIG, 0, 0
    p = 0
    while a[h[p]] + b[t[p]] - l[p] != d:
        p += 1
    return d + D.tm[k], p, arc


@core
def evaluate(D, S, i, q):
    """Kostoja e kandidatit i ne rrugen e q-te; e lexuar nga memo-ja nese rruga s'ka ndryshuar."""
    k, r = S.cand[i], S.routes[q]
    if S.val[D.cls[r], k] <= 0:
        S.cd[i, q] = BIG
        return
    mask, vr = len(S.memo_key) - 1, S.ver[r]
    key = (k * len(S.n) + r) * 2 + (S.dirty[r] == S.q[STAMP])
    e = key & mask
    if S.memo_ver[e] != vr or S.memo_key[e] != key:
        o = (key ^ 1) & mask
        if S.memo_ver[o] == vr and S.memo_key[o] == key ^ 1:
            S.memo_d[e], S.memo_s[e], S.memo_a[e] = S.memo_d[o], S.memo_s[o], S.memo_a[o]
        else:
            S.memo_d[e], S.memo_s[e], S.memo_a[e] = best_slot(D, S, k, r)
        S.memo_ver[e], S.memo_key[e] = vr, key
    S.cd[i, q], S.cs[i, q], S.ca[i, q] = S.memo_d[e], S.memo_s[e], S.memo_a[e]


@core
def pick(D, S, i, mode):
    """Rruga me e mire per kandidatin i dhe prioriteti i tij sipas rregulles (0 raport, 1 fitim, 2 pendim, 3 raport i bute)."""
    k, mu = S.cand[i], S.f[MU]
    f1, f2, v1, q1, d1 = NEG, NEG, 0.0, -1, 0.0
    for q in range(S.q[NR]):
        d = float(S.cd[i, q])
        if d >= BIG:
            continue
        v = S.val[D.cls[S.routes[q]], k]
        d *= S.fac[S.routes[q]]
        f = v - mu * d
        if f > f1:
            f2, f1, q1, v1, d1 = f1, f, q, v, d
        elif f > f2:
            f2 = f
    S.kq[i], S.kf[i] = q1, f1
    if q1 < 0:
        return
    c0 = 0.02 * D.avg_tm + 0.5
    if mode == 0:
        S.ks[i] = v1 / (d1 + c0)
    elif mode == 1:
        S.ks[i] = f1
    elif mode == 3:
        S.ks[i] = v1 / np.sqrt(d1 + c0)
    else:
        gap = f1 - f2 if f2 > NEG else f1 + (2 * S.bonus[k] if D.mand[k] else D.avg_val)
        S.ks[i] = gap + 0.1 * f1 + S.bonus[k]


@core
def recreate(D, S, mode):
    nc, nr = S.q[NC], S.q[NR]
    if nc == 0 or nr == 0:
        return
    for i in range(nc):
        for q in range(nr):
            evaluate(D, S, i, q)
        pick(D, S, i, mode)
    mod = S.q[BMOD]
    while True:
        bs, bi = NEG, -1
        for i in range(nc):
            if S.kq[i] < 0:
                continue
            if mod > 0:                            # "blink": cdo i mod-ti kandidat kapercehet per nje hap
                S.q[BLINK] += 1
                if S.q[BLINK] % mod == 0:
                    continue
            if S.ks[i] > bs:
                bs, bi = S.ks[i], i
        if bi < 0:
            return
        bq = S.kq[bi]
        r = S.routes[bq]
        insert_at(D, S, r, S.cs[bi, bq], S.ca[bi, bq])
        S.kq[bi] = -1
        for i in range(nc):
            k = S.cand[i]
            if S.r_of[k] >= 0:
                continue
            old = S.cd[i, bq]
            evaluate(D, S, i, bq)
            now = S.cd[i, bq]
            if old == now and S.kq[i] != bq:
                continue
            if mode == 2 or S.kq[i] == bq or S.kq[i] < 0:
                pick(D, S, i, mode)
            elif now != BIG:
                f = S.val[D.cls[r], k] - S.f[MU] * S.fac[r] * now
                if f > S.kf[i] or (f == S.kf[i] and bq < S.kq[i]):
                    pick(D, S, i, mode)


@core
def add_route(S, r):
    q = S.q
    if S.r_mark[r] != q[MARK]:
        S.r_mark[r] = q[MARK]
        S.routes[q[NR]] = r
        q[NR] += 1


@core
def add_cand(S, k):
    q = S.q
    if S.c_mark[k] != q[MARK] and S.r_of[k] < 0 and q[NC] < len(S.ks):
        S.c_mark[k] = q[MARK]
        S.cand[q[NC]] = k
        q[NC] += 1


@core
def collect(D, S, seed, near_cnt, max_cand, max_routes):
    """Kandidatet per insertim (te hequrat + te lirat prane) dhe rruget ku mund te futen."""
    q = S.q
    q[MARK] += 1
    q[NC] = q[NR] = 0
    for i in range(q[ND]):
        add_route(S, S.touched[i])
    for i in range(q[NREM]):
        add_cand(S, S.removed[i])
    add_cand(S, seed)
    for s in range(-1, q[NREM]):
        src = seed if s < 0 else S.removed[s]
        lim = D.near.shape[1] if s < 0 else min(near_cnt, D.near.shape[1])
        for z in range(lim):
            x = D.near[src, z]
            r = S.r_of[x]
            if r < 0:
                if q[NC] < max_cand:
                    add_cand(S, x)
            elif q[NR] < max_routes and D.T - S.time[r] >= S.f[ROOM]:
                add_route(S, r)
        if q[NC] >= max_cand:
            break
    c = len(S.n)
    for z in range(c if S.f[FLOOR] < 1.0 else 0):      # dy kamione me vend te lire (me radhe) shihen gjithmone
        r = (z + q[STAMP]) % c
        if S.n[r] > 0 and D.T - S.time[r] > 0.1 * D.T and S.r_mark[r] != q[MARK]:
            add_route(S, r)
            if q[NR] >= max_routes + 2 or z > 8:
                break
    for r in range(len(S.n)):                      # nje kamion bosh per klase eshte gjithmone opsion
        if q[NR] >= max_routes:
            break
        if S.n[r] == 0:
            add_route(S, r)
            if D.pure.shape[0] == 1:
                break


@core
def absorb(D, S):
    """Fut cdo detyre te lire qe ze vend kudo (perfshire ato me kosto 0, mbi te cilat kamioni vec kalon)."""
    for k in range(len(D.tm)):
        if S.r_of[k] >= 0:
            continue
        bf, br, bp, ba = NEG, -1, 0, 0
        for r in range(len(S.n)):
            v = S.val[D.cls[r], k]
            if v <= 0:
                continue
            d, p, a = best_slot(D, S, k, r)
            if d != BIG and v - 0.1 * D.dens * d > bf:
                bf, br, bp, ba = v - 0.1 * D.dens * d, r, p, a
        if br >= 0:
            insert_at(D, S, br, bp, ba)


# ---------------------------------------------------------------------------- prishja

@core
def cut(D, S, k, length, off):
    r = S.r_of[k]
    if r < 0 or S.dirty[r] == S.q[STAMP]:
        return 0
    m, keep = S.n[r], S.q[KEEP]
    size = min(length, m)
    i = max(0, min(S.p_of[k] - off % size, m - size))
    if keep > 0 and size >= 2 and i + size + keep <= m:   # dy copa, me nje pjese te ruajtur ne mes
        h = size // 2
        remove_range(D, S, r, i + h + keep, i + size + keep)
        remove_range(D, S, r, i, i + h)
    else:
        remove_range(D, S, r, i, i + size)
    return 1


@core
def ruin_strings(D, S, seed, count, length, off):
    done = cut(D, S, seed, length, off)
    for z in range(D.near.shape[1]):
        if done >= count:
            return
        done += cut(D, S, D.near[seed, z], length, off)


@core
def ruin_near(D, S, seed, count):
    done = 0
    for z in range(-1, D.near.shape[1]):
        if done >= count:
            return
        k = seed if z < 0 else D.near[seed, z]
        r = S.r_of[k]
        if r >= 0:
            remove_range(D, S, r, S.p_of[k], S.p_of[k] + 1)
            done += 1


@core
def worst_link(S, x):
    """Detyra prane ecjes boshe me te gjate (e j-ta me radhe) te nje kamioni."""
    c = len(S.n)
    r, j = x % c, x // c % 4
    m = S.n[r]
    if m == 0:
        return -1
    last, lp = BIG, -1
    for _ in range(j + 1):
        b, bp = -1, -1
        for p in range(m + 1):
            d = S.lk[r, p]
            if (d < last or (d == last and p > lp)) and d > b:
                b, bp = d, p
        if bp < 0:
            break
        last, lp = b, bp
    return S.seq[r, min(max(lp, 0), m - 1)] >> 1


# ---------------------------------------------------------------------------- cikli kryesor

@core
def gcd(a, b):
    while b:
        a, b = b, a % b
    return a


@core
def is_better(miss, value, total, b_miss, b_value, b_total):
    if miss != b_miss:
        return miss < b_miss
    if value > b_value + 1e-12:
        return True
    return value > b_value - 1e-12 and total < b_total


@core
def search(D, S, seq, n, weight, iters, phase, thr_scale, cap_value, out_n, lam_scale, floor):
    """Kryen 'iters' iteracione nga plani (seq, n). Plani me i mire mbetet ne S.out / out_n."""
    q, f = S.q, S.f
    load(D, S, seq, n, weight, 10.0, lam_scale * D.dens, floor)
    k, c = len(D.tm), len(S.n)
    b_miss, b_value, b_total = q[MISS], f[VALUE], q[TOTAL]
    for r in range(c):
        out_n[r] = S.n[r]
        copy_row(S.out, S.seq, r, S.n[r])
    if k == 0:
        return b_miss, b_value, b_total
    cur = f[VALUE] + f[BON] - f[PEN]
    stride = max(1, int(k * 0.6180339887))         # hap bashke-i thjeshte me k: i viziton te gjitha detyrat
    while gcd(stride, k) != 1:
        stride += 1
    pos, thr0 = phase * 7919 % k, thr_scale * D.avg_val
    for it in range(iters):
        x = 1 - it / iters
        thr = thr0 * x * x
        pos = (pos + stride) % k
        seed, z = pos, it + phase
        begin(S)
        f[ROOM] = 0.0 if z % 16 == 0 else 0.3 * D.avg_tm
        length, count, off = 1 + z // 3 % 10, 1 + z // 7 % 3, z // 5 % 11
        q[BMOD] = (0, 101, 37, 211)[z // 2 % 4]
        f[MU] = D.dens * (0.3, 0.7, 1.2, 2.0)[z // 11 % 4]
        q[KEEP] = 1 + z // 19 % 4 if z % 3 == 0 else 0
        if z % 4 == 1:
            w = worst_link(S, z // 4)
            if w >= 0:
                seed = w
        if z % 4 == 3:
            ruin_near(D, S, seed, 2 + length)
        else:
            ruin_strings(D, S, seed, count, length, off)
        collect(D, S, seed, 12, 30, 10)
        recreate(D, S, z // 4 % 4)
        g = f[VALUE] + f[BON] - f[PEN]
        if g > cur - thr - 1e-15:
            cur = g
            for i in range(q[ND]):
                S.fac[S.touched[i]] = price(D, S, S.time[S.touched[i]])
            if is_better(q[MISS], f[VALUE], q[TOTAL], b_miss, b_value, b_total):
                absorb(D, S)
                cur = f[VALUE] + f[BON] - f[PEN]
                b_miss, b_value, b_total = q[MISS], f[VALUE], q[TOTAL]
                for r in range(c):
                    out_n[r] = S.n[r]
                    copy_row(S.out, S.seq, r, S.n[r])
                if b_miss == 0 and b_value >= cap_value - 1e-11:
                    break
        else:
            rollback(D, S)
        if q[MISS] > 0 and it % 500 == 0:          # te detyrueshmet qe mbeten jashte behen me "te rendesishme"
            for j in range(k):
                if D.mand[j] and S.r_of[j] < 0:
                    set_bonus(D, S, j, S.bonus[j] * 1.1)
    return b_miss, b_value, b_total
