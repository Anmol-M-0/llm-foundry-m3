#!/usr/bin/env python3
"""One-line rules on the locked decision splits: how much of a score needs no learning?

    python3 -I scripts/rule_baselines.py data/decisions
"""
import re
import sys
from collections import Counter
from pathlib import Path


def unesc(s):
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m[1], m[1]), s)


def nums(s):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]


def field(o, name):
    m = re.search(name + r"[ =](\d+)", o)
    return float(m[1]) if m else None


def feasible(state, o):
    if "Service" not in o:
        return False
    cost, risk, lat = (float(x) for x in re.search(r"cost <= (\d+); risk <= (\d+)/10; latency <= (\d+)", state).groups())
    return field(o, "cost") <= cost and field(o, "risk") <= risk and field(o, "latency") <= lat


def best(values):
    return values.index(max(values))


def highest_quality(s, q, o):
    return best([field(x, "quality") if field(x, "quality") is not None else -1 for x in o])


def feasible_quality(s, q, o):
    ok = [feasible(s, x) for x in o]
    if not any(ok):
        return next((i for i, x in enumerate(o) if "abstain" in x), 0)
    return best([field(x, "quality") if k else -1 for x, k in zip(o, ok)])


def goal_child(s, q, o):
    """The child that is the goal itself, else the child listed with most children."""
    goal = re.search(r"Goal node: (\w+)", s)[1]
    size = {}
    for l in s.split("\n")[1:]:
        n, k = l.split(" -> ")
        size[n] = 0 if k == "LEAF" else len(k.split(","))
    names = [x.split()[-1] for x in o]
    return best([99 if n == goal else size[n] for n in names])


RULES = {
    "graph_navigation": {"lowest remaining cost": lambda s, q, o: best([-nums(x.split("remaining cost")[1])[0] for x in o]),
                         "lowest edge + remaining (exact)": lambda s, q, o: best([-(nums(x.split("edge cost")[1])[0] + nums(x.split("remaining cost")[1])[0]) for x in o])},
    "constrained_choice": {"highest quality": highest_quality, "highest quality among feasible": feasible_quality},
    "ranking": {"highest quality": highest_quality},
    "tree_branch": {"goal if listed, else most children": goal_child},
}

root = Path(sys.argv[1])
for split in ("test", "ood"):
    hit, n = Counter(), Counter()
    pick = {}
    for line in (root / f"{split}.tsv").read_text().splitlines():
        f = [unesc(x) for x in line.split("\t")]
        fam, ans, s, q, o = f[1], int(f[3]), f[4], f[5], f[6:]
        n[fam] += 1
        pick.setdefault(fam, Counter())[o[ans]] += 1
        for name, rule in RULES.get(fam, {}).items():
            hit[fam, name] += rule(s, q, o) == ans
    for (fam, name), h in hit.items():
        print(f"{split}\t{fam}\t{name}\t{100 * h / n[fam]:.1f}%")
    for fam in ("binary_gate", "ordinal_score"):
        print(f"{split}\t{fam}\tmost common answer\t{100 * pick[fam].most_common(1)[0][1] / n[fam]:.1f}%")
