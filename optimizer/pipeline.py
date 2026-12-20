"""Rrjedha e plote: lexo -> ndertoj -> (nese duhet) kerko -> shkruaj -> kontrollo."""
from functools import cmp_to_key
import time

from . import construct, output
from .model import Problem, make_plan

DENSE_NODES = 10000                                # deri ketu mbahet matrica e plote e distancave


def construct_all(inst, log=lambda s: None):
    """Ndertimi: (Problem, Walker, planet nga me i miri, a u arrit tavani)."""
    P, walker = Problem(inst), construct.Walker(inst)
    if P.impossible:
        log(f"KUJDES: {len(P.impossible)} rruge te detyrueshme s'arrihen dot brenda T; instanca s'ka zgjidhje valide")
    plans = []
    for variant in range(8):
        seq, complete = construct.build(P, walker, variant, False)
        plan = make_plan(P, seq, walker.time)
        if complete:                               # cdo rruge e vlefshme u pastrua nga klasa me e mire = tavani
            log(f"ndertimi {variant + 1} e arriti tavanin {P.cap:.6f}: optimale e vertetuar")
            return P, walker, [plan], True
        plans.append(plan)
        plans.append(make_plan(P, construct.build(P, walker, variant, True)[0], walker.time))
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
    try:
        from . import divide, population
    except ImportError as exc:
        raise SystemExit(f"Kjo instance kerkon kerkimin e avancuar: pip install numba numpy ({exc})")
    if inst.n <= DENSE_NODES or P.k <= DENSE_NODES:
        best = population.evolve(population.Compact(P), start_sequences(P, plans), effort, threads, log)
    else:
        best = divide.improve(P, plans[0], walker, 10 * max(1, round(effort)), threads, log)
    return P, walker, best.seq, best.missing == 0 and not P.impossible and best.value >= P.cap - P.base - 1e-11


def solve_file(path, out, effort=4, threads=2, log=lambda s: None):
    """Zgjidh nje skedar, e shkruan zgjidhjen dhe e kontrollon duke e lexuar prape nga disku."""
    from .model import read_instance
    t = time.perf_counter()
    inst = read_instance(path)
    P, walker, seq, proven = optimize(inst, effort, threads, log)
    output.write_solution(output.expand(P, seq, walker), out)
    rep = output.check_solution(inst, out)
    rep.update(name=inst.name, cap=P.cap, upper=P.upper, proven=proven and rep["valid"], seconds=time.perf_counter() - t)
    return rep
