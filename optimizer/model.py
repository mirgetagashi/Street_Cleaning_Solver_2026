"""Leximi i instances, detyrat, vlerat dhe kufiri i siperm i rezultatit."""
from heapq import heappop, heappush
from pathlib import Path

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
