"""Kthimi i planit ne levizje reale, shkrimi i zgjidhjes dhe kontrolli i pavarur i saj."""
from pathlib import Path

CAPACITY = {"S": 10, "M": 20, "L": 30}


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
