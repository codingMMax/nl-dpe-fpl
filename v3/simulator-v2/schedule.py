"""schedule.py — when each unit of a workload runs.

A workload is a list of stages. A stage runs one kernel (kernel.py) on `units` units, in order: tokens through a GEMM,
jobs through a DIMM, tiles through the softmax. A unit can wait for units of other stages: `needs(u)` lists them as
(stage name, unit) pairs, from any stage, listed before or after it.

The rule (the streamed hand-off). For unit u of a stage, with u - 1 the stage's previous unit and dep each unit it needs:

    start(u)  = max(start(u - 1) + interval,  dep's start + dep's first_out)
    finish(u) = max(start(u) + latency,       dep's finish + tail)

- first_out: a producer's cycles from its start to its first output, so a consumer can start on it early;
- tail: a consumer's cycles from its last input to its own finish, so it ends no sooner than that after its producer.
A kernel that does not define first_out and tail hands over whole units (both = its latency): a unit then starts once
every unit it needs has finished. The first units start at time 0.

A Schedule gives each unit's start and finish, T (the last finish), the critical path and the busy cycles per stage,
and the energy per stage. For example, a projection and its LOG conversion, token by token:

    q, log_q = GEMM(core, 768, 64), GEMM(core, 64, 64, "log")
    s = Schedule([Stage("q", q, n), Stage("log_q", log_q, n, needs=lambda t: [("q", t)])])
    s.T, s.path, s.busy, s.energy_pj
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple


class Timing(NamedTuple):
    latency: int        # cycles of one unit alone
    interval: int       # cycles between two units back to back
    first_out: int      # cycles from a unit's start to its first output
    tail: int           # cycles from a unit's last input to its finish


def timing(kernel) -> Timing:
    """a kernel's four numbers; without first_out and tail it hands over whole units"""
    latency = kernel.latency
    return Timing(latency, kernel.interval, getattr(kernel, "first_out", latency), getattr(kernel, "tail", latency))


class Delay:
    """a fixed number of cycles per unit, on no crossbar and at no energy (for example the head's epilogue, whose
    energy its Rescale kernel already counts)"""
    crossbars = 0

    def __init__(self, latency: int, interval: int | None = None):
        self.latency = latency
        self.interval = latency if interval is None else interval

    def energy_pj(self, n: int) -> dict[str, float]:
        return {"total": 0.0}


@dataclass
class Stage:
    name: str
    kernel: object                                                  # latency, interval, energy_pj(n); first_out, tail
    units: int
    needs: Callable[[int], list[tuple[str, int]]] = lambda u: []    # the (stage, unit) pairs that unit u waits for


class Schedule:

    def __init__(self, stages: list[Stage]):
        self.stages: dict[str, Stage] = {}
        self.timing: dict[str, Timing] = {}                         # read once per stage
        for s in stages:
            t = timing(s.kernel)
            if s.name in self.stages or s.name == "total":
                raise ValueError(f"stage name {s.name!r} taken (names are unique; 'total' is the energy sum)")
            if s.units < 0 or t.interval < 0 or not (0 <= t.first_out <= t.latency and 0 <= t.tail <= t.latency):
                raise ValueError(f"stage {s.name!r}: {s.units} units, {t}; want units, interval >= 0 and "
                                 "0 <= first_out, tail <= latency")
            self.stages[s.name], self.timing[s.name] = s, t
        self.start = {name: [] for name in self.stages}             # start[stage][u]
        self.finish = {name: [] for name in self.stages}            # finish[stage][u]
        self._place_all()

    def _place_all(self) -> None:
        """place each stage's units in order, each one as soon as every unit it needs is placed (so the order of the
        stages in the list does not matter)"""
        left = sum(s.units for s in self.stages.values())
        while left:
            placed = 0
            for name, s in self.stages.items():
                while len(self.start[name]) < s.units:
                    u = len(self.start[name])
                    deps = self._needs(name, u)
                    if any(v >= len(self.start[d]) for d, v in deps):
                        break                                       # it waits for a unit not placed yet
                    self._place(name, u, deps)
                    placed += 1
            if not placed:
                stuck = [f"{n}[{len(self.start[n])}]" for n, s in self.stages.items() if len(self.start[n]) < s.units]
                raise ValueError(f"the needs form a cycle: none of {', '.join(stuck)} can be placed")
            left -= placed

    def _needs(self, name: str, u: int) -> list[tuple[str, int]]:
        deps = list(self.stages[name].needs(u))
        for d, v in deps:
            if d not in self.stages or not 0 <= v < self.stages[d].units:
                raise ValueError(f"{name}[{u}] needs {d}[{v}], which does not exist")
        return deps

    def _place(self, name: str, u: int, deps: list[tuple[str, int]]) -> None:
        """the rule"""
        me = self.timing[name]
        start = self.start[name][u - 1] + me.interval if u > 0 else 0
        for d, v in deps:
            start = max(start, self.start[d][v] + self.timing[d].first_out)
        finish = start + me.latency
        for d, v in deps:
            finish = max(finish, self.finish[d][v] + me.tail)
        self.start[name].append(start)
        self.finish[name].append(finish)

    @property
    def T(self) -> int:
        """cycles from time 0 to the last finish"""
        return max((max(f) for f in self.finish.values() if f), default=0)

    @property
    def path(self) -> dict[str, int]:
        """the critical path in cycles per stage; they sum to T. From the last finish back to time 0, each time steps
        to the term of the rule that set it (on a tie the first, in the rule's order), and the cycles between go to a
        stage: a latency, an interval or a tail to the stage itself, a first_out to the producer"""
        cycles = dict.fromkeys(self.stages, 0)
        T = self.T
        point = next((("finish", name, u) for name, f in self.finish.items() for u, t in enumerate(f) if t == T), None)
        while point is not None:
            point, stage, c = self._cause(*point)
            cycles[stage] += c
        return cycles

    def _cause(self, kind: str, name: str, u: int) -> tuple[tuple | None, str, int]:
        """the term that set a start or a finish: (its time point, None at time 0; the stage charged; the cycles)"""
        me, deps = self.timing[name], self.stages[name].needs(u)
        if kind == "finish":
            t = self.finish[name][u]
            if t == self.start[name][u] + me.latency:
                return ("start", name, u), name, me.latency
            for d, v in deps:
                if t == self.finish[d][v] + me.tail:
                    return ("finish", d, v), name, me.tail
        else:
            t = self.start[name][u]
            if u > 0 and t == self.start[name][u - 1] + me.interval:
                return ("start", name, u - 1), name, me.interval
            for d, v in deps:
                if t == self.start[d][v] + self.timing[d].first_out:
                    return ("start", d, v), d, self.timing[d].first_out
            return None, name, 0                                    # time 0: nothing to wait for

    @property
    def busy(self) -> dict[str, int]:
        """cycles in which a stage has a unit in flight: the union of its units' [start, finish)"""
        busy = {}
        for name in self.stages:
            total = end = 0
            for s, f in zip(self.start[name], self.finish[name]):    # the starts are in order
                if f > end:
                    total += f - max(s, end)
                    end = f
            busy[name] = total
        return busy

    @property
    def energy_pj(self) -> dict[str, float]:
        """energy per stage (its kernel's, for its units) and the total"""
        energy = {name: s.kernel.energy_pj(s.units)["total"] for name, s in self.stages.items()}
        energy["total"] = sum(energy.values())
        return energy
