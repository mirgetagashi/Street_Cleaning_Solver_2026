"""
Zgjidhes determinist per CLIPP Street Cleaning.

    python solve.py instances/                      # cdo instance ne dosje
    python solve.py instance.txt --effort 8         # kerkim me i gjate per raste te veshtira
    python solve.py --check instance.txt zgjidhja.txt
"""
import argparse
import csv
import os
from pathlib import Path

from optimizer.model import read_instance
from optimizer.output import check_solution
from optimizer.pipeline import solve_file


def find_instances(paths):
    for p in map(Path, paths):
        if p.is_file():
            yield p
        else:
            yield from sorted(p.glob("**/instance.txt")) or sorted(p.glob("*.txt"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="skedar(e) ose dosje me instanca")
    ap.add_argument("-o", "--out", default="solutions", help="dosja e zgjidhjeve")
    ap.add_argument("--effort", type=float, default=4, help="numri i ishujve te kerkimit (0 = vetem ndertimi)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1, help="s'e ndryshon rezultatin, vetem kohen")
    ap.add_argument("--check", action="store_true", help="kontrollo nje zgjidhje: instance.txt zgjidhja.txt")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    if a.check:
        rep = check_solution(read_instance(a.paths[0]), a.paths[1])
        print("VALIDE" if rep["valid"] else "E PAVLEFSHME", f"score={rep['score']:.15f}", *rep["errors"], sep="\n")
        return 0 if rep["valid"] else 1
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
