import numpy as np

from .runtime import RuntimeGreenFunction


def simulate(model, M, thermalization, measurements, observable, seed=None):
    run = RuntimeGreenFunction(model, M, seed=seed)
    run.run(thermalization, measurements, observable)
    return {name: np.asarray(values) for name, values in run.measurements.items()}
