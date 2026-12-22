"""Verify planning outcomes independently from the frozen forecast files."""

import tempfile
from planner import *

with tempfile.TemporaryDirectory() as folder:
    target = Path(folder)
    replay(BASE / "forecasts", target)
    for n in ("plans.json", "costs.csv"):
        assert sha(target / n) == sha(BASE / "results" / n), n
    print("Exact replay of recorded work orders and all 70 cost summaries.")
