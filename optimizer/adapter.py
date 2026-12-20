"""
Lidhja me repo-n e grupit: solve(instance) -> Solution, njesoj si algoritmat tjere ne main.py.

    from optimizer import adapter
    ALGORITHMS["islands-lns"] = adapter.solve
"""
import os

from clipp.solver import Solution, VehicleRoute

from .model import Instance
from .output import expand
from .pipeline import optimize


def solve(instance, effort=4):
    rows = [(s.a, s.b, s.direction, s.time, s.length, s.category, s.requirement) for s in instance.streets]
    inst = Instance(instance.num_junctions, instance.max_time, instance.depot, instance.water_waste_penalty,
                    rows, list(instance.vehicle_types))
    P, walker, seq, _ = optimize(inst, effort, os.cpu_count() or 1)
    return Solution([
        VehicleRoute(vehicle_id=v, vehicle_type=inst.fleet[v], capacity=inst.cap[v], current_junction=nodes[-1],
                     junctions=nodes, total_time=sum(inst.time[j] for j in streets), street_ids=streets,
                     cleaned_street_ids=cleaned)
        for v, (nodes, streets, cleaned) in enumerate(expand(P, seq, walker))])
