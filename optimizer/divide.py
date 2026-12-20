"""
Divide and conquer per qytete shume te medha ku matrica e plote e distancave s'nxehet ne memorie.

Zgjidhen grupe te vogla kamionesh qe punojne prane njeri-tjetrit (plus rruget e lira perreth) si nenprobleme
te pavarura me matrice kompakte; rezultati i secilit kthehet ne planin e plote vetem nese eshte me i mire.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .construct import Walker
from .model import Plan, make_plan
from .population import Compact


def improve(P, plan, walker, rounds, threads, log, group=4, max_tasks=2500, max_free=300, iters_per_task=25):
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
