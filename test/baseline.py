"""Use the reviewed sampler without changing the working tree."""

import subprocess
from pathlib import Path


def original_sampler():
    root = Path(__file__).resolve().parents[1]
    revision = "ed0aa2dcbc3fe3584f295d08487083716799af2c"
    path = "afqmc/monte_carlo.py"
    source = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=root)
    namespace = {}
    exec(compile(source, f"{revision}:{path}", "exec"), namespace)
    return namespace["MonteCarloGreen"]
