"""
Provon se nje instance s'ka zgjidhje valide (pip install highspy).

    python prove_infeasible.py instances_paper/d.txt instances_paper/i.txt

Ideja: rruget e detyrueshme me kerkese >= r i bejne vetem kamionet me kapacitet >= r. Llogarisim kohen minimale
qe u duhet te gjithe atyre kamioneve bashke per t'i pershkuar. Kerkojme vetem qe ne cdo nyje hyrjet = daljet
(secili kamion ben rruge te mbyllur) dhe qe secila rruge te pershkohet se paku nje here. Keto kushte i ploteson cdo
zgjidhje valide, prandaj: nese minimumi e kalon kohen qe kane kamionet (numri * T), zgjidhje valide s'ekziston.
E kunderta s'vlen: "pa prove" s'do te thote se instanca ka zgjidhje.
"""
import sys

import highspy

from optimizer.model import read_instance


def minimal_time(inst, r):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    balance, cost = [[] for _ in range(inst.n)], []
    for j in range(inst.m):
        arcs = [(inst.a[j], inst.b[j])] + ([(inst.b[j], inst.a[j])] if inst.dir[j] == 2 else [])
        x = [h.addVariable(lb=0, type=highspy.HighsVarType.kInteger) for _ in arcs]
        for (u, v), y in zip(arcs, x):
            balance[u].append(1 * y)
            balance[v].append(-1 * y)
            cost.append(inst.time[j] * y)
        if inst.cat[j] == "M" and inst.req[j] >= r:
            h.addConstr(h.qsum(x) >= 1)
    for terms in balance:
        if terms:
            h.addConstr(h.qsum(terms) == 0)
    h.minimize(h.qsum(cost))
    return h.getInfo().mip_dual_bound                 # kufi i poshtem i garantuar


for path in sys.argv[1:]:
    inst, proof = read_instance(path), False
    for r in (30, 20, 10):
        trucks = sum(q >= r for q in inst.cap)
        need, have = minimal_time(inst, r), trucks * inst.T
        proof |= need > have + 1e-6
        print(f"{inst.name}: kerkesa >= {r}: duhen se paku {need:,.0f} s, {trucks} kamione kane {have:,} s",
              "-> E PAMUNDUR" if need > have + 1e-6 else "")
    print(f"{inst.name}:", "s'ka zgjidhje valide (e vertetuar)" if proof else "pa prove pamundesie", "\n")
