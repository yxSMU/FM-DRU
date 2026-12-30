"""Experiment registry. Each entry is one configuration before seed expansion."""

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Task:
    dataset: str
    digits: str
    margin: float = 0.1
    depth: int = 10
    loss: str = "margin"
    tail: bool = False
    split: str = "balanced"

    @property
    def name(self):
        objective = f"m{self.margin:.2f}" if self.loss == "margin" else self.loss
        return f"{self.dataset}-{self.digits}-{objective}-r{self.depth}-{'tail' if self.tail else 'each'}-{self.split}"


ALL = "0123456789"


def task(ds, d, m):
    return Task(ds, d, m, split={2: "binary", 10: "full"}.get(len(d), "balanced"))


def registry():
    groups = {}
    groups["table1"] = [
        task(ds, d, 0.3)
        for ds, digits in [("mnist", "01 25 36 49 78"), ("fashion", "01 25 26 47 89")]
        for d in digits.split()
    ]
    groups["table2"] = [
        task("mnist", "0123", 0.3),
        task("mnist", ALL[:8], 0.1),
        task("fashion", ALL[:8], 0.1),
        task("fashion", ALL[:9], 0.1),
    ]
    groups["table3"] = [task(ds, ALL, 0.1) for ds in ["mnist", "fashion"]]
    groups["table4"] = []
    for ds, settings in [
        ("mnist", [("01", 0.3), ("49", 0.3), ("012", 0.5), ("358", 0.5), (ALL, 0.1)]),
        ("fashion", [("01", 0.3), ("24", 0.3), ("158", 0.4), ("024", 0.4), (ALL, 0.1)]),
    ]:
        for d, m in settings:
            q = task(ds, d, m)
            groups["table4"].extend([q, Task(ds, d, loss="mlp", split=q.split)])
    groups["table5"] = [
        Task("mnist", ALL, depth=r, loss=l)
        for r, l in product([1, 10], ["bce", "margin"])
    ]
    cases = [("02", 0.3), ("012", 0.5), (ALL, 0.1)]
    groups["fig3"] = [
        Task("mnist", d, m, r) for d, m in cases for r in [1, 5, 10, 15, 20]
    ]
    groups["fig4"] = [
        Task("mnist", d, m, tail=t) for d, m in cases for t in [False, True]
    ]
    groups["fig5"] = []
    for ds, digits in [("mnist", ["49", "012", ALL]), ("fashion", ["24", "158", ALL])]:
        for d in digits:
            grid = (
                [2, 3, 5, 10, 30, 40, 50]
                if len(d) == 2
                else [1, 2, 3, 5, 10, 20, 30, 40, 50, 60, 70]
            )
            if d == "012":
                grid = [2, 5, 10, 20, 30, 40, 50, 60, 70]
            groups["fig5"].extend(task(ds, d, v / 100) for v in grid)
    return groups
