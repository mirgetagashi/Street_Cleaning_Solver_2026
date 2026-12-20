"""python -m unittest discover tests"""
import ast
import itertools
import tempfile
import unittest
from pathlib import Path

from optimizer import construct, output, pipeline
from optimizer.model import Problem, make_plan, read_instance

TOY = """6 10 300 3 0 0.5
0 1 2 30 200 M 10
1 3 2 25 150 O 10
1 2 2 35 300 M 20
0 3 1 20 0 C 0
3 5 2 15 100 O 10
2 4 2 30 250 M 30
3 4 2 40 350 O 20
4 5 2 20 0 C 0
5 2 2 45 400 O 30
5 0 2 25 0 C 0
S M L
"""


class SolverTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.toy = self.dir / "toy.txt"
        self.toy.write_text(TOY)

    def tight(self, t):
        p = self.dir / f"toy{t}.txt"
        p.write_text(TOY.replace("6 10 300", f"6 10 {t}"))
        return p

    def test_shembulli_zyrtar_arrin_rezultatin_e_perkryer(self):
        r = pipeline.solve_file(self.toy, self.dir / "s.txt")
        self.assertTrue(r["valid"] and r["proven"])
        self.assertAlmostEqual(r["score"], 1.0)

    def test_zgjidhja_e_statement_it_jep_0_9(self):
        s = self.dir / "statement.txt"
        s.write_text("3\n4\n0 1 3 5 0\n0 1 4\n5\n0 1 2 4 5 0\n2\n8\n0 1 2 4 5 2 4 5 0\n5 8\n")
        r = output.check_solution(read_instance(self.toy), s)
        self.assertTrue(r["valid"])
        self.assertAlmostEqual(r["score"], 0.9)

    def test_validatori_kap_gabimet(self):
        inst, s = read_instance(self.toy), self.dir / "bad.txt"
        for text in ("3\n1\n0 1\n0\n0\n0\n\n0\n0\n\n",                 # s'kthehet ne depo, mungojne te detyrueshmet
                     "3\n2\n0 3 0\n\n0\n0\n\n0\n0\n\n",                 # 3->0 eshte kunder kahut
                     "3\n5\n0 1 2 4 5 0\n0 2 5\n0\n0\n\n0\n0\n\n"):     # kamioni S s'pastron kerkese 20/30
            s.write_text(text)
            self.assertFalse(output.check_solution(inst, s)["valid"])

    def test_kerkimi_eshte_determinist_dhe_s_varet_nga_fijet(self):
        p = self.tight(150)
        a = [pipeline.solve_file(p, self.dir / f"{t}.txt", effort=2, threads=t) for t in (1, 3)]
        self.assertTrue(a[0]["valid"])
        self.assertEqual((self.dir / "1.txt").read_text(), (self.dir / "3.txt").read_text())

    def test_kerkimi_gjen_optimumin_e_numerimit_te_plote(self):
        for t in (130, 150, 170):
            r = pipeline.solve_file(self.tight(t), self.dir / "x.txt", effort=1, threads=2)
            best = brute_force(read_instance(self.tight(t)))
            self.assertEqual(r["valid"], best is not None)
            if best is not None:
                self.assertAlmostEqual(r["score"], best, places=9)

    def test_segmentet_e_ndarjes_respektojne_kohen(self):
        P = Problem(read_instance(self.toy))
        w = construct.Walker(P.inst)
        for v in range(8):
            for r, s in enumerate(construct.build(P, w, v, False)[0]):
                alone = [s if i == r else [] for i in range(P.c)]
                self.assertLessEqual(make_plan(P, alone, w.time).time, P.T)

    def test_ska_randomness_ne_kod(self):
        banned = {"random", "secrets", "uuid"}
        for f in Path(pipeline.__file__).parent.glob("*.py"):
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                names = [a.name for a in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else []
                self.assertFalse(banned & set(names), f.name)
                self.assertFalse(isinstance(node, ast.Attribute) and node.attr in banned, f.name)


def brute_force(inst):
    """Optimumi i vertete per shembullin e vogel: te gjitha bashkesite e rrugeve qe i arrin dot secila klase."""
    reach = []
    for v in range(inst.c):
        sets, stack = set(), [(inst.depot, 0, frozenset())]
        seen = set()
        while stack:
            u, t, got = stack.pop()
            if (u, t, got) in seen:
                continue
            seen.add((u, t, got))
            if u == inst.depot:
                sets.add(got)
            for x, dt, j in inst.out[u]:
                if t + dt <= inst.T:
                    stack.append((x, t + dt, got | {j}))
        reach.append([s for s in sets if not any(s < o for o in sets)])
    best = None
    for combo in itertools.product(*reach):
        total, ok = 1 - inst.alpha, True
        for j in range(inst.m):
            ds = [inst.delta(j, inst.cap[v]) for v in range(inst.c) if j in combo[v]]
            ds = [d for d in ds if d is not None]
            if inst.cat[j] == "M":
                if not ds:
                    ok = False
                    break
                total += max(ds)
            elif inst.cat[j] == "O" and ds:
                total += max(0.0, max(ds))
        if ok and (best is None or total > best):
            best = total
    return best


if __name__ == "__main__":
    unittest.main()
