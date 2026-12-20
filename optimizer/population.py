"""
Kerkimi i avancuar per instancat ku koha ose flota s'mjafton: popullate planesh + kryqezim + LNS.

Puna ndahet ne pune te pavarura me madhesi fikse, prandaj rezultati eshte i njejte per cdo numer fijesh
(sado qe te jene). Nuk perdoren as numra te rastit, as koha e ores.
"""
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np

from .model import Plan
from . import kernel as K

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
        run_chunks(pool, n, lambda lo, hi: K.distance_rows(ptr, to, wt, node_arr, lo, hi, df))
        near = np.zeros((k, min(40, max(k - 1, 0))), np.int32)
        if near.shape[1]:
            run_chunks(pool, k, lambda lo, hi: K.near_rows(df, tail, head, lo, hi, near))
        vals = [P.val[t] for t in self.tasks]
        cls_n = len(P.caps)
        pure = np.array([[v[c] if v[c] is not None else 0.0 for v in vals] for c in range(cls_n)]).reshape(cls_n, k)
        can = np.array([[v[c] is not None for v in vals] for c in range(cls_n)], np.bool_).reshape(cls_n, k)
        tm = np.array([P.tm[t] for t in self.tasks], np.int64)
        best = np.array([max(0.0, P.best_val[t]) for t in self.tasks])
        total_t = max(1.0, float(tm.sum()))
        self.cap_value = float(sum(P.best_val[t] for t in self.tasks))
        self.data = K.Data(df, np.ascontiguousarray(df.T), tail, head, tm,
                           np.array([P.two_way[t] for t in self.tasks], np.bool_),
                           np.array([P.mand[t] for t in self.tasks], np.bool_), pure, can,
                           np.array([P.veh_cls[v] for v in self.vehicles], np.int64), near, P.T, 0,
                           max(float(best.sum()) / max(1, k), 1e-9), total_t / max(1, k), max(float(best.sum()) / total_t, 1e-12))
        self.local = threading.local()

    def state(self):
        if not hasattr(self.local, "s"):
            self.local.s = K.make_state(self.data)
        return self.local.s

    def improve(self, seq, iters, phase, thr, weight, price=0):
        """LNS mbi nje plan (vargje harqesh ne indeksimin e nenproblemit). Kthen Plan."""
        S, c = self.state(), len(self.vehicles)
        n = np.array([len(s) for s in seq], np.int64)
        arr = np.zeros((c, max(1, int(n.max(initial=0)))), np.int32)
        for r, s in enumerate(seq):
            arr[r, :len(s)] = s
        out_n = np.zeros(c, np.int64)
        miss, value, total = K.search(self.data, S, arr, n, weight, iters, phase, thr, self.cap_value, out_n, *PRICES[price])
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
