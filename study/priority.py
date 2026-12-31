"""A predeclared smaller schedule for the pinned FedKIND_Edge_Study release.

Uses the role-specific protocol and the new result paths from study.design.
"""
from . import design as d

# The cells are a subset of the previous rigorous plan. Phase order retains
# dependencies and all three seeds. Each phase is cumulative via its stage name.
PHASES = (
    (("E5","badnets",("B","F")), ("E6","badnets",("B","F"))),
    (("E5","badnets",("V","N","EGF")), ("E6","badnets",("no_budget","no_nll","lag0"))),
    (("E1","badnets",("B","F")), ("E3","badnets",("B","F")),
     ("M5","badnets",("B","F")), ("M6","badnets",("B","F"))),
    (("E5","none",("B","F")),),
    (("E5","dynamic",("B","F")), ("E6","dynamic",("B","F"))),
    (("E5","dba",("B","F")), ("E5","blend",("B","F"))),
    (("E6","none",("B","F")),),
)
STAGES = {}
selected = []
for phase in PHASES:
    selected.extend((c,a,s,m) for s in d.SEEDS for c,a,methods in phase for m in methods)
    assert len(set(selected)) == len(selected)
    seen = set()
    for job in selected:
        assert job in d.BLOCK and set(d.dependencies(job)) <= seen, job
        seen.add(job)
    STAGES[f"priority{len(selected)}"] = tuple(selected)
assert tuple(STAGES) == ("priority12","priority30","priority54","priority60","priority72","priority84","priority90")
assert set(selected) <= set(d.jobs("rigorous"))

def main():
    original=d.jobs
    def selected_jobs(stage):
        return list(STAGES[stage]) if stage in STAGES else original(stage)
    # The existing CLI and its strict summary accept the new cumulative names.
    d.jobs=selected_jobs
    d.LEVELS.update({stage:len(items) for stage,items in STAGES.items()})
    from . import cli
    cli.main()

if __name__=="__main__":
    main()
