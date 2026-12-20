"""
Ndertimi i pare: tur gjigant + ndarje ("route first, cluster second"). Vetem Python standard.

1. Cdo rruge i jepet klases me te vogel te kamionit qe e pastron -> zero humbje e panevojshme uji.
2. Per cdo klase: fqinji me i afert, me Dijkstra qe zgjerohet vetem deri te rruga e pare e pabere.
3. Turi pritet ne segmente maksimale me kohe <= T. Nga mosbarazimi i trekendeshit, nje nen-segment i nje
   segmenti te lejuar eshte gjithmone i lejuar, prandaj prerja me e gjate jep numrin minimal te kamioneve
   per ate tur (argumenti klasik i greedy-t).
"""
from heapq import heappop, heappush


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
