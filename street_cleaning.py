"""
CLIPP Street Cleaning: zgjidhës determinist në një skript të vetëm (pa asnjë numër të rastit).

    python street_cleaning.py instances/ -o solutions            # çdo instancë në dosje
    python street_cleaning.py instance.txt --effort 8 -v         # kërkim më i gjatë për raste të vështira
    python street_cleaning.py instances/ -o gara --race 55       # dita e garës: 55 minuta, zgjidhja gjithmonë në disk
    python street_cleaning.py --check instance.txt zgjidhja.txt  # kontrollo një zgjidhje

Ndërtimi përdor vetëm Python standard (3.10+). Kërkimi për instancat ku koha s'mjafton kërkon: pip install numba numpy
"""
import argparse
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import cmp_to_key
from heapq import heappop, heappush
import os
from pathlib import Path
import threading
import time

try:
    import numpy as np
    from numba import njit
    SEARCH_ERROR = None
except ImportError as exc:                         # pa numba: ndertimi punon, kerkimi i avancuar jo
    np, SEARCH_ERROR = None, exc

    def njit(*args, **kwargs):
        return lambda f: f


def need_search():
    if SEARCH_ERROR is not None:
        raise SystemExit(f"Kjo instance kerkon kerkimin e avancuar: pip install numba numpy ({SEARCH_ERROR})")


# ====================================================================================================
# Instanca, detyrat dhe kufiri i sipërm
#   Leximi i instances, detyrat, vlerat dhe kufiri i siperm i rezultatit.
# ====================================================================================================

CAPACITY = {"S": 10, "M": 20, "L": 30}
INF = 1_000_000_000


class Instance:
    """Grafi i qytetit: rruget, flota, koha T, depoja dhe alfa."""

    def __init__(self, n, time_limit, depot, alpha, streets, fleet, name=""):
        self.n, self.T, self.depot, self.alpha, self.fleet, self.name = n, time_limit, depot, alpha, fleet, name
        self.m, self.c = len(streets), len(fleet)
        # kolonat e rrugeve: a, b, drejtimi, koha, gjatesia, kategoria, kerkesa per uje
        self.a, self.b, self.dir, self.time, self.length, self.cat, self.req = (
            [list(col) for col in zip(*streets)] if streets else [[] for _ in range(7)])
        self.cap = [CAPACITY[t] for t in fleet]
        self.out = [[] for _ in range(n)]          # dalje: (fqinji, koha, rruga)
        self.inc = [[] for _ in range(n)]          # hyrje: (fqinji, koha, rruga)
        for j in range(self.m):
            a, b, t = self.a[j], self.b[j], self.time[j]
            self.out[a].append((b, t, j))
            self.inc[b].append((a, t, j))
            if self.dir[j] == 2:
                self.out[b].append((a, t, j))
                self.inc[a].append((b, t, j))
        clean = [j for j in range(self.m) if self.cat[j] != "C"]
        self.l_max = sum(self.length[j] for j in clean)
        self.w_max = sum((30 - self.req[j]) * (self.length[j] / 1000) for j in clean)

    def delta(self, j, q):
        """Sa i shton rezultatit pastrimi i rruges j nga nje kamion me kapacitet q (None = s'mundet)."""
        if self.cat[j] == "C" or q < self.req[j]:
            return None
        v = self.alpha * self.length[j] / self.l_max if self.l_max else 0.0
        if self.w_max:
            v -= (1 - self.alpha) * (q - self.req[j]) * (self.length[j] / 1000) / self.w_max
        return v


def read_instance(path):
    path = Path(path)
    tok = path.read_text(encoding="utf-8").split()
    n, m, t, c, s = map(int, tok[:5])
    rows, p = [], 6
    for _ in range(m):
        a, b, d, ti, le, cat, r = tok[p:p + 7]
        rows.append((int(a), int(b), int(d), int(ti), int(le), cat, int(r)))
        p += 7
    fleet = tok[p:p + c]
    if len(fleet) != c:
        raise ValueError(f"{path}: priteshin {c} kamione")
    name = path.parent.name if path.stem == "instance" else path.stem
    return Instance(n, t, s, float(tok[5]), rows, fleet, name)


def dijkstra(adj, src):
    """Kohet me te shkurtra nga src te te gjitha nyjet."""
    dist = [INF] * len(adj)
    dist[src] = 0
    heap = [(0, src)]
    while heap:
        d, u = heappop(heap)
        if d > dist[u]:
            continue
        for v, t, _ in adj[u]:
            nd = d + t
            if nd < dist[v]:
                dist[v] = nd
                heappush(heap, (nd, v))
    return dist


class Problem:
    """
    Detyrat = rruget qe ia vlen te pastrohen. Harku 2k = A->B, harku 2k+1 = B->A i detyres k.

    Rezultati eshte i ndare sipas rrugeve:  Score = (1 - alfa) + suma e delta(rruga, kapaciteti).
    Prandaj mjafton te dime cilen rruge e ka pastruar cila klase kamioni.
    """

    def __init__(self, inst):
        self.inst = inst
        self.T, self.depot, self.c = inst.T, inst.depot, inst.c
        self.caps = sorted(set(inst.cap))
        self.veh_cls = [self.caps.index(q) for q in inst.cap]
        self.cls_count = [self.veh_cls.count(i) for i in range(len(self.caps))]
        self.from_depot = dijkstra(inst.out, inst.depot)
        self.to_depot = dijkstra(inst.inc, inst.depot)
        self.street, self.tail, self.head, self.tm = [], [], [], []
        self.two_way, self.mand, self.val, self.best_val, self.best_cls = [], [], [], [], []
        self.task_of = [-1] * inst.m
        self.impossible = []                      # te detyrueshme qe s'arrihen dot brenda T
        fd, td = self.from_depot, self.to_depot
        for j in range(inst.m):
            if inst.cat[j] == "C":
                continue
            mand = inst.cat[j] == "M"
            vals = [inst.delta(j, q) for q in self.caps]
            ok = [v for v in vals if v is not None and (mand or v > 1e-15)]
            if not mand and not ok:
                continue
            a, b, t = inst.a[j], inst.b[j], inst.time[j]
            trip = fd[a] + t + td[b]
            if inst.dir[j] == 2:
                trip = min(trip, fd[b] + t + td[a])
            if trip > inst.T or not ok:
                if mand:
                    self.impossible.append(j)
                continue
            self.task_of[j] = len(self.street)
            self.street.append(j)
            self.tail += [a, b]
            self.head += [b, a]
            self.tm.append(t)
            self.two_way.append(inst.dir[j] == 2)
            self.mand.append(mand)
            self.val.append([v if v is not None and (mand or v > 1e-15) else None for v in vals])
            self.best_val.append(max(ok))
            self.best_cls.append(vals.index(max(ok)))
        self.k = len(self.street)
        self.mand_count = sum(self.mand)
        self.base = 1 - inst.alpha
        self.cap = self.base + sum(self.best_val)     # tavani: cdo rruge nga klasa me e mire, pa kufi kohe
        self.upper = self._upper_bound()

    def _upper_bound(self):
        """Relaksim linear (knapsack i pjesshem): koha e flotes C*T pa llogaritur ecjen boshe."""
        room, ub, opt = self.c * self.T, self.base, []
        for k in range(self.k):
            if self.mand[k]:
                room -= self.tm[k]
                ub += self.best_val[k]
            else:
                opt.append(k)
        opt.sort(key=lambda k: (-self.best_val[k] / max(1, self.tm[k]), k))
        for k in opt:
            if room <= 0:
                break
            f = min(1.0, room / max(1, self.tm[k]))
            ub += f * self.best_val[k]
            room -= f * self.tm[k]
        return min(ub, self.cap)


class Plan:
    """Per cdo kamion nje varg harqesh qe pastrohen; ndermjet tyre ecet rruges me te shkurter."""
    __slots__ = ("seq", "value", "time", "missing", "sig")

    def __init__(self, seq, value, time, missing):
        self.seq, self.value, self.time, self.missing, self.sig = seq, value, time, missing, None

    def better_than(self, o):
        """Leksikografik: te detyrueshmet, pastaj rezultati, pastaj koha totale me e vogel."""
        if o is None:
            return True
        if self.missing != o.missing:
            return self.missing < o.missing
        if abs(self.value - o.value) > 1e-12:
            return self.value > o.value
        return self.time < o.time


def make_plan(P, seq, dist):
    """Ndertoi Plan nga vargjet; dist(u, v) jep kohen me te shkurter."""
    value, total, missing = 0.0, 0, P.mand_count
    for r, s in enumerate(seq):
        u = P.depot
        for a in s:
            k = a >> 1
            total += dist(u, P.tail[a]) + P.tm[k]
            u = P.head[a]
            value += P.val[k][P.veh_cls[r]]
            missing -= P.mand[k]
        if s:
            total += dist(u, P.depot)
    return Plan(seq, value, total, missing)


# ====================================================================================================
# Ndërtimi i parë (vetëm Python standard)
#   Ndertimi i pare: tur gjigant + ndarje ("route first, cluster second"). Vetem Python standard.
#
#   1. Cdo rruge i jepet klases me te vogel te kamionit qe e pastron -> zero humbje e panevojshme uji.
#   2. Per cdo klase: fqinji me i afert, me Dijkstra qe zgjerohet vetem deri te rruga e pare e pabere.
#   3. Turi pritet ne segmente maksimale me kohe <= T. Nga mosbarazimi i trekendeshit, nje nen-segment i nje
#      segmenti te lejuar eshte gjithmone i lejuar, prandaj prerja me e gjate jep numrin minimal te kamioneve
#      per ate tur (argumenti klasik i greedy-t).
# ====================================================================================================

class Walker:
    """Dijkstra lokale me vula kohore: s'pastron vargjet ne cdo thirrje."""

    def __init__(self, inst):
        self.adj = inst.out
        self.dist = [0] * inst.n
        self.seen = [0] * inst.n
        self.prev = [None] * inst.n
        self.stamp = 0
        self.memo = {}

    def grow(self, src, is_goal):
        """Nyja me e afert e cila e ploteson kushtin dhe koha deri te ajo."""
        self.stamp += 1
        st, seen, dist, prev, adj = self.stamp, self.seen, self.dist, self.prev, self.adj
        seen[src], dist[src], prev[src] = st, 0, None
        heap = [(0, src)]
        while heap:
            d, u = heappop(heap)
            if d > dist[u]:
                continue
            if is_goal(u):
                return u, d
            for v, t, j in adj[u]:
                nd = d + t
                if seen[v] != st or nd < dist[v]:
                    seen[v], dist[v], prev[v] = st, nd, (u, j)
                    heappush(heap, (nd, v))
        return -1, 0

    def time(self, u, v):
        if u == v:
            return 0
        key = (u, v)
        if key not in self.memo:
            x, d = self.grow(u, v.__eq__)
            if x < 0:
                raise ValueError(f"s'ka rruge {u}->{v}")
            self.memo[key] = d
        return self.memo[key]

    def path(self, u, v):
        """Lista (nyja, rruga) e rruges me te shkurter u->v, pa u-ne."""
        if u == v:
            return []
        if self.grow(u, v.__eq__)[0] < 0:
            raise ValueError(f"s'ka rruge {u}->{v}")
        steps, x = [], v
        while x != u:
            p, j = self.prev[x]
            steps.append((x, j))
            x = p
        steps.reverse()
        return steps


def giant_tour(P, walker, chosen, variant):
    """Turi i detyrave 'chosen'. Varianti (0-7) vendos cilen rruge marrim kur nje nyje ka disa mundesi."""
    out = {}
    for k in chosen:
        for a in ((2 * k, 2 * k + 1) if P.two_way[k] else (2 * k,)):
            out.setdefault(P.tail[a], []).append(a)
    deg = [0] * P.inst.n
    for v, arcs in out.items():
        deg[v] = len(arcs)
    done = [False] * P.k
    td, tm, head, tail, two = P.to_depot, P.tm, P.head, P.tail, P.two_way
    rule = variant & 3

    def key(i, a):
        left = deg[head[a]] - two[a >> 1]
        if rule == 0:
            return i
        if rule == 1:                              # rruget qorre te shkurtra te parat
            return (left != 0, tm[a >> 1], i)
        if rule == 2:                              # sa me larg depos
            return (-td[head[a]], i)
        return (left, tm[a >> 1], i)               # aty ku mbeten me pak pune

    u = P.depot
    if variant >= 4 and chosen:                    # nis nga detyra me e larget
        u = tail[2 * max(chosen, key=lambda k: (P.from_depot[tail[2 * k]], -k))]
    tour, link = [], []
    for _ in range(len(chosen)):
        x, d = walker.grow(u, deg.__getitem__)
        arcs = [a for a in out[x] if not done[a >> 1]]
        out[x] = arcs
        a = min(enumerate(arcs), key=lambda e: key(*e))[1]
        k = a >> 1
        done[k] = True
        deg[tail[2 * k]] -= 1
        if two[k]:
            deg[tail[2 * k + 1]] -= 1
        tour.append(a)
        link.append(d)
        u = head[a]
    return tour, link


def split(P, tour, link):
    routes, i, n = [], 0, len(tour)
    fd, td, tm = P.from_depot, P.to_depot, P.tm
    while i < n:
        t, j = fd[P.tail[tour[i]]] + tm[tour[i] >> 1], i + 1
        while j < n:
            nt = t + link[j] + tm[tour[j] >> 1]
            if nt + td[P.head[tour[j]]] > P.T:
                break
            t, j = nt, j + 1
        routes.append(tour[i:j])
        i = j
    return routes


def build(P, walker, variant, only_mandatory):
    """Kthen (vargjet, a u futen te gjitha detyrat)."""
    seq, complete = [[] for _ in range(P.c)], True
    for c, count in enumerate(P.cls_count):
        chosen = [k for k in range(P.k) if P.best_cls[k] == c and (P.mand[k] or not only_mandatory)]
        routes = split(P, *giant_tour(P, walker, chosen, variant))
        if len(routes) > count:
            complete = False                       # mbahen rruget me te vlefshme, tjerat i rregullon kerkimi
            worth = [sum(P.val[a >> 1][c] + P.mand[a >> 1] for a in s) for s in routes]
            routes = [routes[i] for i in sorted(range(len(routes)), key=lambda i: (-worth[i], i))[:count]]
        slots = [r for r in range(P.c) if P.veh_cls[r] == c]
        for r, s in zip(slots, routes):
            seq[r] = s
    return seq, complete


# ====================================================================================================
# Zgjidhja: shkrimi dhe kontrolli
#   Kthimi i planit ne levizje reale, shkrimi i zgjidhjes dhe kontrolli i pavarur i saj.
# ====================================================================================================



def expand(P, seq, walker):
    """Per cdo kamion: (nyjet, rruget e pershkuara, rruget e pastruara)."""
    inst, nodes, streets = P.inst, [], []
    for s in seq:
        n, st, u = [P.depot], [], P.depot
        for a in s:
            for v, j in walker.path(u, P.tail[a]):
                n.append(v)
                st.append(j)
            n.append(P.head[a])
            st.append(P.street[a >> 1])
            u = P.head[a]
        for v, j in walker.path(u, P.depot):
            n.append(v)
            st.append(j)
        nodes.append(n)
        streets.append(st)
    return list(zip(nodes, streets, assign_cleaning(inst, streets)))


def assign_cleaning(inst, streets):
    """
    Kur levizjet jane fikse, secilen rruge e pastron kamioni me delta me te madhe qe kalon aty:
    te detyrueshmet gjithmone, opsionalet vetem me delta > 0. Termat jane te pavarur, pra eshte optimale.
    """
    best, who = {}, {}
    for v, st in enumerate(streets):
        for j in st:
            d = inst.delta(j, inst.cap[v])
            if d is None or (inst.cat[j] == "O" and d <= 0):
                continue
            if j not in who or d > best[j]:
                who[j], best[j] = v, d
    return [list(dict.fromkeys(j for j in st if who.get(j) == v)) for v, st in enumerate(streets)]


def write_solution(routes, path):
    lines = [str(len(routes))]
    for nodes, streets, cleaned in routes:
        lines += [str(len(streets)), " ".join(map(str, nodes)), " ".join(map(str, cleaned))]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def read_plan(P, path):
    """Nga skedari i zgjidhjes prape ne vargje harqesh (per te vazhduar aty ku kemi mbetur)."""
    inst, lines = P.inst, Path(path).read_text(encoding="utf-8").split("\n")
    arc, seq, used = {}, [], set()
    for k in range(P.k):
        arc[P.tail[2 * k], P.head[2 * k]] = 2 * k
        if P.two_way[k]:
            arc[P.tail[2 * k + 1], P.head[2 * k + 1]] = 2 * k + 1
    for v in range(inst.c):
        nodes, mine, s = list(map(int, lines[2 + 3 * v].split())), set(map(int, lines[3 + 3 * v].split())), []
        for e in zip(nodes, nodes[1:]):
            a = arc.get(e)
            if a is not None and a >> 1 not in used and P.street[a >> 1] in mine:
                used.add(a >> 1)
                s.append(a)
        seq.append(s)
    return seq


def check_solution(inst, path):
    """Validator i pavarur: lexon skedarin dhe kontrollon cdo rregull nga zeroja. Kthen nje fjalor raporti."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    errors, edge = [], {}
    for j in range(inst.m):
        edge[inst.a[j], inst.b[j]] = j
        if inst.dir[j] == 2:
            edge[inst.b[j], inst.a[j]] = j
    c = int(lines[0])
    if c != inst.c:
        errors.append(f"numri i kamioneve {c}, priteshin {inst.c}")
    done, waste, times = set(), 0.0, []
    for v in range(min(c, inst.c)):
        n = int(lines[1 + 3 * v])
        nodes = list(map(int, lines[2 + 3 * v].split()))
        cleaned = list(map(int, lines[3 + 3 * v].split()))
        if len(nodes) != n + 1:
            errors.append(f"kamioni {v}: numri i nyjeve s'perputhet")
        if not nodes or nodes[0] != inst.depot or nodes[-1] != inst.depot:
            errors.append(f"kamioni {v}: s'fillon ose s'perfundon ne depo")
        t, passed = 0, set()
        for x, y in zip(nodes, nodes[1:]):
            j = edge.get((x, y))
            if j is None:
                errors.append(f"kamioni {v}: levizje e palejuar {x}->{y}")
                break
            t += inst.time[j]
            passed.add(j)
        if t > inst.T:
            errors.append(f"kamioni {v}: koha {t} > {inst.T}")
        times.append(t)
        q = CAPACITY[inst.fleet[v]]
        for j in cleaned:
            if j not in passed:
                errors.append(f"kamioni {v}: pastron {j} pa kaluar aty")
            if inst.cat[j] == "C" or q < inst.req[j]:
                errors.append(f"kamioni {v}: s'guxon ta pastroje {j}")
            waste += (q - inst.req[j]) * (inst.length[j] / 1000)
            done.add(j)
    mand = [j for j in range(inst.m) if inst.cat[j] == "M"]
    miss = sum(j not in done for j in mand)
    if miss:
        errors.append(f"mungojne {miss} rruge te detyrueshme")
    coverage = sum(inst.length[j] for j in done) / inst.l_max if inst.l_max else 0.0
    efficiency = 1 - waste / inst.w_max if inst.w_max else 1.0
    return {"valid": not errors, "errors": errors, "coverage": coverage, "efficiency": efficiency,
            "score": inst.alpha * coverage + (1 - inst.alpha) * efficiency, "mandatory": (len(mand) - miss, len(mand)),
            "total_time": sum(times), "max_time": max(times, default=0)}


# ====================================================================================================
# Bërthama LNS (numba)
#   Berthama e kerkimit (Large Neighborhood Search), e kompajluar me numba.
#
#   Nje iteracion: prish nje zone te planit -> rindertoje me insertim greedy -> pranoje ose ktheje mbrapa.
#   Asgje s'eshte e rastit: cila zone, sa detyra dhe cila rregull perdoren percaktohet nga numerues ciklike,
#   kurse pranimi behet me prag qe zbret ne zero (threshold accepting). Numri i iteracioneve eshte fiks.
# ====================================================================================================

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


# ====================================================================================================
# Popullata planesh
#   Kerkimi i avancuar per instancat ku koha ose flota s'mjafton: popullate planesh + kryqezim + LNS.
#
#   Puna ndahet ne pune te pavarura me madhesi fikse, prandaj rezultati eshte i njejte per cdo numer fijesh
#   (sado qe te jene). Nuk perdoren as numra te rastit, as koha e ores.
# ====================================================================================================

# Cmimi i kohes (pesha, dyshemeja). I pari e ngarkon njesoj cdo sekonde. I dyti e ben kohen gati falas te
# kamionet me vend te lire dhe te shtrenjte te ata plot, qe punet e lehta te zhvendosen nga kamionet e rralle (p.sh. L)
# te ata qe rrine kot. Ndizet vetem kur nje ishull perfundon me kamion kot (shih 'idle_truck').
PRICES = ((0.15, 1.0), (0.3, 0.02))


class Compact:
    """(Nen)problemi ne formen e vargjeve numpy: vetem detyrat/kamionet e zgjedhur dhe vetem nyjet qe duhen."""

    def __init__(self, P, vehicles=None, tasks=None, pool=None):
        self.P = P
        self.vehicles = list(range(P.c)) if vehicles is None else vehicles
        self.tasks = list(range(P.k)) if tasks is None else tasks
        ids, nodes = {P.depot: 0}, [P.depot]

        def node(v):
            if v not in ids:
                ids[v] = len(nodes)
                nodes.append(v)
            return ids[v]

        arcs = [2 * k + o for k in self.tasks for o in (0, 1)]
        tail = np.array([node(P.tail[a]) for a in arcs], np.int32)
        head = np.array([node(P.head[a]) for a in arcs], np.int32)
        ptr, to, wt = graph_arrays(P)
        n, k = len(nodes), len(self.tasks)
        df, node_arr = np.zeros((n, n), np.int32), np.array(nodes, np.int32)
        run_chunks(pool, n, lambda lo, hi: distance_rows(ptr, to, wt, node_arr, lo, hi, df))
        near = np.zeros((k, min(40, max(k - 1, 0))), np.int32)
        if near.shape[1]:
            run_chunks(pool, k, lambda lo, hi: near_rows(df, tail, head, lo, hi, near))
        vals = [P.val[t] for t in self.tasks]
        cls_n = len(P.caps)
        pure = np.array([[v[c] if v[c] is not None else 0.0 for v in vals] for c in range(cls_n)]).reshape(cls_n, k)
        can = np.array([[v[c] is not None for v in vals] for c in range(cls_n)], np.bool_).reshape(cls_n, k)
        tm = np.array([P.tm[t] for t in self.tasks], np.int64)
        best = np.array([max(0.0, P.best_val[t]) for t in self.tasks])
        total_t = max(1.0, float(tm.sum()))
        self.cap_value = float(sum(P.best_val[t] for t in self.tasks))
        self.data = Data(df, np.ascontiguousarray(df.T), tail, head, tm,
                           np.array([P.two_way[t] for t in self.tasks], np.bool_),
                           np.array([P.mand[t] for t in self.tasks], np.bool_), pure, can,
                           np.array([P.veh_cls[v] for v in self.vehicles], np.int64), near, P.T, 0,
                           max(float(best.sum()) / max(1, k), 1e-9), total_t / max(1, k), max(float(best.sum()) / total_t, 1e-12))
        self.local = threading.local()

    def state(self):
        if not hasattr(self.local, "s"):
            self.local.s = make_state(self.data)
        return self.local.s

    def improve(self, seq, iters, phase, thr, weight, price=0):
        """LNS mbi nje plan (vargje harqesh ne indeksimin e nenproblemit). Kthen Plan."""
        S, c = self.state(), len(self.vehicles)
        n = np.array([len(s) for s in seq], np.int64)
        arr = np.zeros((c, max(1, int(n.max(initial=0)))), np.int32)
        for r, s in enumerate(seq):
            arr[r, :len(s)] = s
        out_n = np.zeros(c, np.int64)
        miss, value, total = search(self.data, S, arr, n, weight, iters, phase, thr, self.cap_value, out_n, *PRICES[price])
        return Plan([S.out[r, :out_n[r]].tolist() for r in range(c)], value, total, miss)


def graph_arrays(P):
    """Grafi ne formen CSR (llogaritet nje here)."""
    if not hasattr(P, "csr"):
        ptr = np.zeros(P.inst.n + 1, np.int64)
        for u, e in enumerate(P.inst.out):
            ptr[u + 1] = ptr[u] + len(e)
        flat = [(v, t) for e in P.inst.out for v, t, _ in e]
        P.csr = ptr, np.array([v for v, _ in flat], np.int64), np.array([t for _, t in flat], np.int64)
    return P.csr


def run_chunks(pool, n, job, size=64):
    spans = [(lo, min(n, lo + size)) for lo in range(0, n, size)]
    if pool is None:
        for s in spans:
            job(*s)
    else:
        list(pool.map(lambda s: job(*s), spans))


def signature(plan, k):
    """Ciftet e detyrave te njepasnjeshme (bashkesi hash), per te matur sa te ngjashem jane dy plane."""
    if plan.sig is None:
        plan.sig = set()
        for s in plan.seq:
            t = [k] + [a >> 1 for a in s] + [k]
            if s:
                plan.sig.update((min(x, y), max(x, y)) for x, y in zip(t, t[1:]))
    return plan.sig


def similarity(p, q, k):
    a, b = signature(p, k), signature(q, k)
    return 2 * len(a & b) / max(1, len(a) + len(b))


def idle_truck(C, plan):
    """A rri kot ndonje kamion (nen 90% te T) ndersa nje tjeter eshte plot dhe ka ende rruge te vlefshme pa u bere?"""
    D = C.data
    if sum(map(len, plan.seq)) == len(C.tasks):
        return False
    use = []
    for s in plan.seq:
        t, u = 0, D.dep
        for a in s:
            t += int(D.df[u, D.tail[a]]) + int(D.tm[a >> 1])
            u = D.head[a]
        use.append((t + int(D.df[u, D.dep])) / D.T)
    return min(use) < 0.9 and max(use) > 0.98


def crossover(C, A, B, flip):
    """
    Femija merr, nje nga nje, rruget (nga te dy prinderit) qe mbulojne me shume vlere ende te pambuluar.
    Detyrat e perseritura hiqen; vendet bosh i mbush LNS-ja.
    """
    if flip:
        A, B = B, A
    D, c = C.data, len(C.vehicles)
    worth = np.maximum(D.pure, 0) + D.mand * float(D.pure.max(initial=0.0))
    routes = [(D.cls[r], p.seq[r]) for p in (A, B) for r in range(c)]
    free = [[r for r in range(c) if D.cls[r] == q] for q in range(D.pure.shape[0])]
    seq, used, left = [[] for _ in range(c)], set(), set(range(2 * c))
    for _ in range(c):
        best, bi = -1.0, -1
        for i in sorted(left):
            q, s = routes[i]
            if free[q]:
                v = sum(worth[q, a >> 1] for a in s if a >> 1 not in used)
                if v > best:
                    best, bi = v, i
        q, s = routes[bi]
        left.discard(bi)
        seq[free[q].pop(0)] = s = [a for a in s if a >> 1 not in used]
        used.update(a >> 1 for a in s)
    return seq


class Population:
    def __init__(self, compact, size=10, similar=0.75):
        self.C, self.size, self.similar, self.items = compact, size, similar, []

    def add(self, p):
        """Femija zevendeson binjaket me te dobet; perndryshe zevendeson me te dobetin e popullates."""
        twins = [q for q in self.items if similarity(p, q, self.C.P.k) >= self.similar]
        if any(not p.better_than(q) for q in twins):
            return
        self.items = [q for q in self.items if not any(q is t for t in twins)]
        i = len(self.items)
        while i > 0 and p.better_than(self.items[i - 1]):
            i -= 1
        self.items.insert(i, p)
        del self.items[self.size:]


def pair(i, n):
    """Cifti i i-te: (0,1),(0,2),(1,2),(0,3)... ; me te miret marrin pjese me shpesh."""
    if n < 2:
        return 0, 0
    i, b = i % (n * (n - 1) // 2), 1
    while i >= b:
        i, b = i - b, b + 1
    return i, b


class Evolver:
    """Gjendja e kerkimit per nje instance: ishujt shtohen nje nga nje, dhe elita e tyre bashkohet kur te duam."""

    def __init__(self, C, starts, cfg=None):
        k = len(C.tasks)
        self.C, self.starts = C, starts
        self.o = dict(size=12, batch=4, gens=50, init=max(20000, 40 * k), gen=max(3000, 8 * k), final=150)
        if k > 1500:                               # rrjete te medha: popullate me e vogel, me shume iteracione per plan
            self.o.update(size=6, gens=30, init=100_000, gen=15_000, final=60)
        self.o.update(cfg or {})
        self.weight, self.best, self.elite, self.price = np.ones(k), None, [], 0
        self.stop, self.on_best = (lambda: False), (lambda p: None)

    def solved(self):
        b = self.best
        return b is not None and b.missing == 0 and b.value >= self.C.cap_value - 1e-11

    def take(self, p, pop):
        """Regjistron planin dhe rrit peshen e te detyrueshmeve qe ai i la jashte."""
        if p.missing:
            on = {a >> 1 for s in p.seq for a in s}
            for t in range(len(self.C.tasks)):
                if self.C.data.mand[t] and t not in on:
                    self.weight[t] = min(self.weight[t] * 1.25, 1e4)
        pop.add(p)
        if p.better_than(self.best):
            self.best = p
            self.on_best(p)

    def generations(self, pop, count, phase, ex):
        C, o = self.C, self.o
        for g in range(count):
            if self.solved() or self.stop():
                return
            jobs, w = [], self.weight.copy()
            for b in range(o["batch"]):
                n = g * o["batch"] + b
                i, j = pair(n, len(pop.items))
                jobs.append((crossover(C, pop.items[i], pop.items[j], (g + b) % 2), phase + n * 2003 + 17))
            for p in ex.map(lambda z: C.improve(z[0], o["gen"], z[1], 0.5, w, self.price), jobs):
                self.take(p, pop)

    def island(self, number, keep, ex):
        """Nje popullate e re, e pavarur; 'keep' me te miret i shtohen elites."""
        C, o, starts = self.C, self.o, self.starts
        pop, phase, w = Population(C, o["size"]), number * 1_000_003, self.weight.copy()
        todo = list(range(o["size"]))
        while todo and not self.stop():            # ne porcione, qe te mund te ndalet ne cdo kohe (rezultati s'ndryshon)
            part, todo = todo[:ex._max_workers], todo[ex._max_workers:]
            for p in list(ex.map(lambda i: C.improve(starts[i % len(starts)], o["init"], phase + i * 1009 + 1, 1.0 + i % 3, w,
                                                     self.price), part)):
                self.take(p, pop)
        if not pop.items:
            return None
        self.generations(pop, o["gens"], phase, ex)
        self.elite += pop.items[:keep]
        if not self.price and not self.best.missing and idle_truck(C, self.best):
            self.price = 1
        return pop.items[0]

    def merge(self, count, phase, ex):
        """Popullata e perbashket me te miret e te gjithe ishujve."""
        pop = Population(self.C, 2 * self.o["size"])
        for p in self.elite:
            pop.add(p)
        self.generations(pop, count, phase, ex)
        return pop


def evolve(C, starts, effort, threads, log, cfg=None):
    """
    Kerkimi i plote: disa "ishuj" (popullata te pavarura) dhe ne fund nje popullate e perbashket me me te miret.
    'effort' percakton numrin e ishujve; cdo ishull ka buxhet fiks iteracionesh ne raport me numrin e detyrave.
    """
    E, islands = Evolver(C, starts, cfg), max(1, round(effort))
    with ThreadPoolExecutor(max(1, threads)) as ex:
        for isl in range(islands):
            top = E.island(isl, max(2, 2 * E.o["size"] // islands), ex)
            log(f"ishulli {isl + 1}/{islands}: {C.P.base + top.value:.6f} (mungojne {top.missing}), "
                f"me i miri deri tash {C.P.base + E.best.value:.6f}")
            if E.solved():
                return E.best
        if islands > 1:
            E.merge(E.o["final"], 777_000_001, ex)
            log(f"popullata e perbashket: {C.P.base + E.best.value:.6f} (mungojne {E.best.missing})")
    return E.best


# ====================================================================================================
# Divide and conquer për qytete shumë të mëdha
#   Divide and conquer per qytete shume te medha ku matrica e plote e distancave s'nxehet ne memorie.
#
#   Zgjidhen grupe te vogla kamionesh qe punojne prane njeri-tjetrit (plus rruget e lira perreth) si nenprobleme
#   te pavarura me matrice kompakte; rezultati i secilit kthehet ne planin e plote vetem nese eshte me i mire.
# ====================================================================================================

def divide_improve(P, plan, walker, rounds, threads, log, group=4, max_tasks=2500, max_free=300, iters_per_task=25):
    seq = [list(s) for s in plan.seq]
    idle, shift = 0, 0
    for rnd in range(rounds):
        owner = [-1] * P.k
        for r, s in enumerate(seq):
            for a in s:
                owner[a >> 1] = r
        free = sorted((k for k in range(P.k) if owner[k] < 0), key=lambda k: (not P.mand[k], -P.best_val[k], k))
        if not free or idle >= 3:
            break
        used_r, used_t, groups = set(), set(), []
        for i in range(min(len(free), 400)):
            k = free[(i + shift) % len(free)]
            if k not in used_t and len(groups) < 8:
                g = pick_group(P, walker, seq, owner, k, used_r, used_t, group, max_tasks, max_free)
                if g:
                    groups.append(g)
        shift += 37
        gain = False
        with ThreadPoolExecutor(max(1, threads)) as ex:
            for veh, tasks in groups:
                C = Compact(P, veh, tasks, ex)
                local = {k: i for i, k in enumerate(tasks)}
                start = [[2 * local[a >> 1] + (a & 1) for a in seq[r]] for r in veh]
                w = np.ones(len(tasks))
                old = C.improve(start, 0, 0, 0.0, w)
                tries = [old, *ex.map(lambda p: C.improve(start, iters_per_task * len(tasks), rnd * 131 + p, 0.5 + p, w, p), range(2))]
                new = old
                for t in tries:
                    new = t if t.better_than(new) else new
                if new is not old:
                    gain |= new.missing < old.missing or new.value > old.value + 1e-12
                    for r, s in zip(veh, new.seq):
                        seq[r] = [2 * tasks[a >> 1] + (a & 1) for a in s]
        idle = 0 if gain else idle + 1
        done = {a >> 1 for s in seq for a in s}
        miss = sum(P.mand[k] and k not in done for k in range(P.k))
        log(f"nenprobleme, raundi {rnd + 1}: {len(groups)} grupe, {P.k - len(done)} rruge te lira, mungojne {miss}")
    return make_plan(P, seq, walker.time)


def pick_group(P, walker, seq, owner, seed, used_r, used_t, group, max_tasks, max_free):
    """Kamionet dhe rruget e lira me te aferta rreth detyres 'seed' (Dijkstra qe zgjerohet nga ajo)."""
    veh, lone, seen, load = [], [], set(), 0

    def visit(x):
        nonlocal load
        for _, _, j in P.inst.out[x]:
            k = P.task_of[j]
            if k < 0 or k in seen:
                continue
            seen.add(k)
            r = owner[k]
            if r < 0:
                if k not in used_t and len(lone) < max_free:
                    lone.append(k)
            elif r not in used_r and r not in veh and len(veh) < group and (len(veh) < 2 or load + len(seq[r]) <= max_tasks):
                veh.append(r)
                load += len(seq[r])
        return len(seen) > (4000 if len(veh) >= group else 60000)

    walker.grow(P.tail[2 * seed], visit)
    empty = [r for r in range(P.c) if not seq[r] and r not in used_r]
    if len(veh) < group and empty:
        veh.append(empty[0])
    if not veh:
        return None
    tasks = lone + [a >> 1 for r in veh for a in seq[r]]
    used_r.update(veh)
    used_t.update(tasks)
    return veh, tasks


# ====================================================================================================
# Rrjedha e plotë
#   Rrjedha e plote: lexo -> ndertoj -> (nese duhet) kerko -> shkruaj -> kontrollo.
# ====================================================================================================

DENSE_NODES = 10000                                # deri ketu mbahet matrica e plote e distancave


def construct_all(inst, log=lambda s: None):
    """Ndertimi: (Problem, Walker, planet nga me i miri, a u arrit tavani)."""
    P, walker = Problem(inst), Walker(inst)
    if P.impossible:
        log(f"KUJDES: {len(P.impossible)} rruge te detyrueshme s'arrihen dot brenda T; instanca s'ka zgjidhje valide")
    plans = []
    for variant in range(8):
        seq, complete = build(P, walker, variant, False)
        plan = make_plan(P, seq, walker.time)
        if complete:                               # cdo rruge e vlefshme u pastrua nga klasa me e mire = tavani
            log(f"ndertimi {variant + 1} e arriti tavanin {P.cap:.6f}: optimale e vertetuar")
            return P, walker, [plan], True
        plans.append(plan)
        plans.append(make_plan(P, build(P, walker, variant, True)[0], walker.time))
    plans.sort(key=cmp_to_key(lambda a, b: -1 if a.better_than(b) else 1 if b.better_than(a) else 0))
    return P, walker, plans, False


def start_sequences(P, plans):
    """Pikenisjet e kerkimit: dy ndertimet me te mira, plani bosh dhe dy te tjera."""
    return [p.seq for p in plans[:2]] + [[[] for _ in range(P.c)]] + [p.seq for p in plans[2:4]]


def optimize(inst, effort=4, threads=2, log=lambda s: None):
    """Kthen (Problem, Walker, vargjet e kamioneve, eshte_vertetuar_optimale)."""
    P, walker, plans, capped = construct_all(inst, log)
    if capped:
        return P, walker, plans[0].seq, not P.impossible
    log(f"koha/flota s'mjafton per gjithcka: {P.k} detyra, {P.c} kamione, kufiri i siperm {P.upper:.6f}")
    if effort <= 0:
        return P, walker, plans[0].seq, False
    need_search()
    if inst.n <= DENSE_NODES or P.k <= DENSE_NODES:
        best = evolve(Compact(P), start_sequences(P, plans), effort, threads, log)
    else:
        best = divide_improve(P, plans[0], walker, 10 * max(1, round(effort)), threads, log)
    return P, walker, best.seq, best.missing == 0 and not P.impossible and best.value >= P.cap - P.base - 1e-11


def solve_file(path, out, effort=4, threads=2, log=lambda s: None):
    """Zgjidh nje skedar, e shkruan zgjidhjen dhe e kontrollon duke e lexuar prape nga disku."""
    t = time.perf_counter()
    inst = read_instance(path)
    P, walker, seq, proven = optimize(inst, effort, threads, log)
    write_solution(expand(P, seq, walker), out)
    rep = check_solution(inst, out)
    rep.update(name=inst.name, cap=P.cap, upper=P.upper, proven=proven and rep["valid"], seconds=time.perf_counter() - t)
    return rep


# ====================================================================================================
# Dita e garës: zgjidhja gjithmonë gati në disk, përmirësohet derisa të mbarojë koha
#   Modaliteti i gares: gjithmone ka nje zgjidhje te gatshme ne disk dhe vazhdon ta permiresoje derisa te mbarone koha.
#
#       python race.py instances/ -o gara --minutes 55
#
#   1. Per cdo instance shkruan menjehere zgjidhjen e ndertimit.
#   2. Pastaj sillet rreth instancave qe s'jane ende optimale te vertetuara dhe i permireson me radhe.
#   3. Skedari ne disk zevendesohet vetem nga nje zgjidhje e kontrolluar dhe me e mire. Mund te ndalet me Ctrl+C ne cdo
#      cast; nese e nis prape me te njejten dosje, vazhdon nga zgjidhjet qe ekzistojne.
#
#   Kerkimi eshte determinist: koha percakton vetem ku ndalet, jo cfare provohet.
# ====================================================================================================

class Job:
    def __init__(self, path, out):
        self.inst = read_instance(path)
        self.file = out / f"{self.inst.name}_solution.txt"
        self.P, self.walker, self.plans, capped = construct_all(self.inst)
        self.best, self.report, self.saved_at = None, None, 0.0
        self.evolver, self.step, self.rounds = None, 0, 0
        if self.file.exists():                     # vazhdo nga nje ekzekutim i meparshem
            try:
                self.plans.insert(0, make_plan(self.P, read_plan(self.P, self.file), self.walker.time))
            except (ValueError, IndexError, KeyError):
                pass
        for p in self.plans:
            if p.better_than(self.best):
                self.best = p
        self.done = (capped or self.best.value >= self.P.cap - self.P.base - 1e-11) and not self.best.missing
        self.save()

    def save(self):
        """Shkruan ne skedar te perkohshem, e kontrollon, dhe zevendeson te vjetrin vetem nese eshte me i mire."""
        tmp = self.file.with_suffix(".tmp")
        write_solution(expand(self.P, self.best.seq, self.walker), tmp)
        rep = check_solution(self.inst, tmp)
        old = check_solution(self.inst, self.file) if self.report is None and self.file.exists() else self.report
        if old is None or (rep["valid"], rep["score"]) >= (old["valid"], old["score"]):
            os.replace(tmp, self.file)
            self.report = rep
        else:
            tmp.unlink()
            self.report = old
        self.saved_at = time.perf_counter()

    def better(self, plan):
        self.best = plan
        if time.perf_counter() - self.saved_at > 5:
            self.save()

    def improve(self, ex, stop, threads):
        """Nje hap: dy ishuj te rinj dhe pastaj bashkimi i elites, me radhe."""
        need_search()
        self.rounds += 1
        if self.inst.n > DENSE_NODES and self.P.k > DENSE_NODES:
            plan = divide_improve(self.P, self.best, self.walker, 2, threads, lambda s: None)
            if plan.better_than(self.best):
                self.best = plan
        else:
            if self.evolver is None:
                self.evolver = Evolver(Compact(self.P), start_sequences(self.P, self.plans))
                self.evolver.on_best = lambda p: self.better(p) if p.better_than(self.best) else None
                self.evolver.elite.append(self.best)
            E, E_stop = self.evolver, stop
            E.stop = E_stop
            if self.step % 3 < 2:
                E.island(self.step - self.step // 3, 4, ex)
            else:
                pop = E.merge(E.o["final"] // 2, 777_000_001 + self.step * 1_000_003, ex)
                E.elite = pop.items[:E.o["size"]]
            self.step += 1
        self.done = self.best.value >= self.P.cap - self.P.base - 1e-11 and not self.best.missing
        self.save()


# ====================================================================================================
# Lidhja me repo-n e grupit: group_solve(instance) -> Solution, njësoj si algoritmet tjera në main.py
# ====================================================================================================

def group_solve(instance, effort=4):
    from clipp.solver import Solution, VehicleRoute
    rows = [(s.a, s.b, s.direction, s.time, s.length, s.category, s.requirement) for s in instance.streets]
    inst = Instance(instance.num_junctions, instance.max_time, instance.depot, instance.water_waste_penalty,
                    rows, list(instance.vehicle_types))
    P, walker, seq, _ = optimize(inst, effort, os.cpu_count() or 1)
    return Solution([
        VehicleRoute(vehicle_id=v, vehicle_type=inst.fleet[v], capacity=inst.cap[v], current_junction=nodes[-1],
                     junctions=nodes, total_time=sum(inst.time[j] for j in streets), street_ids=streets,
                     cleaned_street_ids=cleaned)
        for v, (nodes, streets, cleaned) in enumerate(expand(P, seq, walker))])


# ====================================================================================================
# Komandat
# ====================================================================================================

def find_instances(paths):
    for p in map(Path, paths):
        if p.is_file():
            yield p
        else:
            yield from sorted(p.glob("**/instance.txt")) or sorted(p.glob("*.txt"))


def race(a):
    t0, out, jobs = time.perf_counter(), Path(a.out), []
    out.mkdir(parents=True, exist_ok=True)
    stop = lambda: time.perf_counter() - t0 > 60 * a.race

    def show(j, what):
        r = j.report
        state = "OPTIMALE" if j.done and r["valid"] else "valide" if r["valid"] else "PAVLEFSHME"
        total = sum(x.report["score"] for x in jobs if x.report["valid"])
        print(f"[{(time.perf_counter() - t0) / 60:6.1f} min] {j.inst.name:28s} {state:10s} {r['score']:.6f} "
              f"(kufiri {j.P.upper:.6f})  {what:12s} shuma {total:.6f}", flush=True)

    try:
        for path in find_instances(a.paths):
            jobs.append(Job(path, out))
            show(jobs[-1], "ndertimi")
        with ThreadPoolExecutor(a.threads) as ex:
            while not stop() and any(not j.done for j in jobs):
                for j in jobs:
                    if not j.done and not stop():
                        j.improve(ex, stop, a.threads)
                        show(j, f"hapi {j.rounds}")
    except KeyboardInterrupt:
        print("\nu ndal; po ruhen me te mirat...")
        for j in jobs:
            j.save()
    ok = [j for j in jobs if j.report["valid"]]
    print(f"\n{len(ok)}/{len(jobs)} valide, {sum(j.done for j in jobs)} optimale te vertetuara, "
          f"shuma = {sum(j.report['score'] for j in ok):.9f}")
    for j in jobs:
        print(f"  {j.inst.name:28s} {j.report['score']:.9f}  {'' if j.report['valid'] else 'PAVLEFSHME: ' + j.report['errors'][0]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="skedar(e) ose dosje me instanca")
    ap.add_argument("-o", "--out", default="solutions", help="dosja e zgjidhjeve")
    ap.add_argument("--effort", type=float, default=4, help="numri i ishujve te kerkimit (0 = vetem ndertimi)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1, help="s'e ndryshon rezultatin, vetem kohen")
    ap.add_argument("--check", action="store_true", help="kontrollo nje zgjidhje: instance.txt zgjidhja.txt")
    ap.add_argument("--race", type=float, metavar="MINUTA",
                    help="dita e gares: zgjidhja gjithmone ne disk, permiresohet deri sa te mbarojne minutat")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    if a.check:
        rep = check_solution(read_instance(a.paths[0]), a.paths[1])
        print("VALIDE" if rep["valid"] else "E PAVLEFSHME", f"score={rep['score']:.15f}", *rep["errors"], sep="\n")
        return 0 if rep["valid"] else 1
    if a.race is not None:
        race(a)
        return 0
    out, rows = Path(a.out), []
    for path in find_instances(a.paths):
        log = (lambda s: print("   ", s, flush=True)) if a.verbose else (lambda s: None)
        name = path.parent.name if path.stem == "instance" else path.stem
        r = solve_file(path, out / f"{name}_solution.txt", a.effort, a.threads, log)
        rows.append(r)
        state = "OPTIMALE" if r["proven"] else "valide" if r["valid"] else "PAVLEFSHME"
        print(f"{r['name']:34s} {state:10s} score={r['score']:.9f} kufiri={r['upper']:.9f} "
              f"M {r['mandatory'][0]}/{r['mandatory'][1]}  {r['seconds']:.1f}s", flush=True)
        for e in r["errors"]:
            print("    !", e)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "valid", "score", "upper_bound", "proven_optimal", "coverage", "efficiency", "total_time", "seconds"])
        for r in rows:
            w.writerow([r["name"], r["valid"], repr(r["score"]), repr(r["upper"]), r["proven"], repr(r["coverage"]),
                        repr(r["efficiency"]), r["total_time"], f"{r['seconds']:.2f}"])
    ok = sum(r["valid"] for r in rows)
    print(f"\n{ok}/{len(rows)} valide, {sum(r['proven'] for r in rows)} optimale te vertetuara, "
          f"shuma = {sum(r['score'] for r in rows if r['valid']):.9f}, koha = {sum(r['seconds'] for r in rows):.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
