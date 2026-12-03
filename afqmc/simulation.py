import numpy as np

from .runtime import RuntimeGreenFunction


def simulate(model, M, thermalization, measurements, observable, seed=None, *, rebuild_interval=5):
    run = RuntimeGreenFunction(model, M, seed=seed, rebuild_interval=rebuild_interval)
    run.run(thermalization, measurements, observable)
    return {name: np.asarray(values) for name, values in run.measurements.items()}
