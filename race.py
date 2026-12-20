"""
Modaliteti i gares: gjithmone ka nje zgjidhje te gatshme ne disk dhe vazhdon ta permiresoje derisa te mbarone koha.

    python race.py instances/ -o gara --minutes 55

1. Per cdo instance shkruan menjehere zgjidhjen e ndertimit.
2. Pastaj sillet rreth instancave qe s'jane ende optimale te vertetuara dhe i permireson me radhe.
3. Skedari ne disk zevendesohet vetem nga nje zgjidhje e kontrolluar dhe me e mire. Mund te ndalet me Ctrl+C ne cdo
   cast; nese e nis prape me te njejten dosje, vazhdon nga zgjidhjet qe ekzistojne.

Kerkimi eshte determinist: koha percakton vetem ku ndalet, jo cfare provohet.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

from optimizer import output
from optimizer.model import make_plan, read_instance
from optimizer.pipeline import DENSE_NODES, construct_all, start_sequences
from solve import find_instances


class Job:
    def __init__(self, path, out):
        self.inst = read_instance(path)
        self.file = out / f"{self.inst.name}_solution.txt"
        self.P, self.walker, self.plans, capped = construct_all(self.inst)
        self.best, self.report, self.saved_at = None, None, 0.0
        self.evolver, self.step, self.rounds = None, 0, 0
        if self.file.exists():                     # vazhdo nga nje ekzekutim i meparshem
            try:
                self.plans.insert(0, make_plan(self.P, output.read_plan(self.P, self.file), self.walker.time))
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
        output.write_solution(output.expand(self.P, self.best.seq, self.walker), tmp)
        rep = output.check_solution(self.inst, tmp)
        old = output.check_solution(self.inst, self.file) if self.report is None and self.file.exists() else self.report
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
        from optimizer import divide, population
        self.rounds += 1
        if self.inst.n > DENSE_NODES and self.P.k > DENSE_NODES:
            plan = divide.improve(self.P, self.best, self.walker, 2, threads, lambda s: None)
            if plan.better_than(self.best):
                self.best = plan
        else:
            if self.evolver is None:
                self.evolver = population.Evolver(population.Compact(self.P), start_sequences(self.P, self.plans))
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("-o", "--out", default="race")
    ap.add_argument("--minutes", type=float, default=55)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    t0, out, jobs = time.perf_counter(), Path(a.out), []
    out.mkdir(parents=True, exist_ok=True)
    stop = lambda: time.perf_counter() - t0 > 60 * a.minutes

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


if __name__ == "__main__":
    main()
