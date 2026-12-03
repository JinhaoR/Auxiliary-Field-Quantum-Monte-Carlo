"""Independent same-configuration checks. Run python -m analysis.check_stability."""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from copy import deepcopy
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from afqmc import simulate
from afqmc.lattice import SquareLattice
from afqmc.monte_carlo import MonteCarloGreen
from afqmc.runtime import RuntimeGreenFunction
from analysis.baseline import original_sampler
from models.hubbard_model.model import HubbardModel


def reference(model, X, sector, cut=None, need_green=True):
    """Block cyclic system. Its determinant is det(I+P), its first inverse block G.

    With no cut use symmetric T D T slices, independently of the sampler's
    measurement conversion. Otherwise start immediately after field (l,k).
    """
    eye = np.eye(len(model.T))
    kinetic = model.T @ model.T
    steps = []
    for l, row in enumerate(X):
        fields = eye.copy()
        for k, x in enumerate(row):
            factor = model.factor(k, x, sector)
            if factor is not None:
                a, b, v = factor
                fields[a] += v * fields[b]
            if (l, k) == cut:
                steps.append(fields @ kinetic)
                split = len(steps)
                fields = eye.copy()
        if cut is None:
            steps.append(model.T @ fields @ model.T)
        elif l == cut[0]:
            steps.append(fields)
        else:
            steps.append(fields @ kinetic)
    if cut is not None:
        steps = steps[split:] + steps[:split]

    # Short products keep the reference small. Include the wrap with a plus sign.
    blocks = []
    for start in range(0, len(steps), 3):
        block = eye
        for step in steps[start:start+3]:
            block = step @ block
        blocks.append(block)
    n = len(eye)
    system = np.eye(len(blocks)*n)
    for j, block in enumerate(blocks):
        i = (j+1) % len(blocks)
        system[i*n:(i+1)*n, j*n:(j+1)*n] += block if i == 0 else -block
    sign, logdet = np.linalg.slogdet(system)
    assert sign != 0
    green = None
    if need_green:
        rhs = np.zeros((len(system), n))
        rhs[:n] = eye
        green = np.linalg.solve(system, rhs)[:n]
    return green, sign, logdet


def audit(model, M, seed, sampler, cuts, sweeps):
    with patch("afqmc.runtime.MonteCarloGreen", lambda x, m, rng, interval: sampler(x, m, rng)):
        runtime = RuntimeGreenFunction(model, M, seed)
    mc = runtime.MC
    errors = dict(G=0., ratio=0., probability=0., measurement=0.)
    wrong = 0
    flip = mc.flip

    def checked_flip(l, k):
        nonlocal wrong
        if (l, k) not in cuts:
            return flip(l, k)
        shadow = deepcopy(mc.rng)
        new_x, changes, scalar = model.propose(k, mc.X[l, k], shadow)
        draw = shadow.random()
        trial = mc.X.copy()
        trial[l, k] = new_x
        ratio = exact = scalar
        for s in model.sectors:
            g, sign, logdet = reference(model, mc.X, s, (l, k))
            assert np.isfinite(mc.G[s]).all() and np.isfinite(g).all()
            errors["G"] = max(errors["G"], abs(g - mc.G[s]).max())
            if s in changes:
                ratio *= mc.determinant_ratio(mc.G[s], *changes[s])
            _, new_sign, new_logdet = reference(model, trial, s, (l, k), False)
            exact *= new_sign * sign * np.exp(new_logdet - logdet)
        assert np.isfinite(ratio) and np.isfinite(exact) and exact >= 0
        errors["ratio"] = max(errors["ratio"], abs(ratio-exact))
        errors["probability"] = max(errors["probability"], abs(np.clip(ratio, 0, 1)-min(1, exact)))
        accepted = flip(l, k)
        mismatch = accepted != (draw < min(1., exact))
        if mismatch and wrong == 0:
            print(f"  first sampled mismatch ({l},{k}): {ratio=:.9g} {exact=:.9g} {draw=:.9g}")
        wrong += int(mismatch)
        if sweep == 0 and (l, k) == (28, 0):
            print(f"  (28,0) ratio={ratio:.10g} reference={exact:.10g} draw={draw:.10g}")
        return accepted

    mc.flip = checked_flip
    for sweep in range(sweeps):
        mc.sweep()
        for s, g in runtime.measurement_greens().items():
            ref, _, _ = reference(model, mc.X, s)
            assert np.isfinite(g).all() and np.isfinite(ref).all()
            errors["measurement"] = max(errors["measurement"], abs(g-ref).max())
    print("  max absolute errors", {k: "%.3g" % v for k, v in errors.items()},
          "decision mismatches", wrong, "/", len(cuts)*sweeps)
    return max(errors.values()), wrong


class ShearModel:
    """Two equal determinants, noncommuting bond factors and biased field weights."""
    T = np.array([[1., .07], [.07, .96]])
    sectors = (0, 1)

    def initial_field(self, M, rng):
        return rng.choice([-1, 1], size=(M, 2))

    def factor(self, field, x, sector):
        return field, 1-field, .2*x

    def propose(self, field, x, rng):
        return -x, {s: (field, 1-field, -.4*x) for s in self.sectors}, np.exp(-.6*x)


def check_signed_ratios():
    # One site, one slice. Changing D from +1 to -3 gives det(I+D_new) /
    # det(I+D_old) = -1 in each sector. Paired signs must be accepted.
    class SignedFlip:
        T = np.eye(1)
        sectors = (0, 1)
        scalar = 1.

        def factor(self, k, x, sector):
            return 0, 0, -4.*x

        def propose(self, k, x, rng):
            return 1, {s: (0, 0, -4.) for s in self.sectors}, self.scalar

    model = SignedFlip()
    def sampler():
        return MonteCarloGreen(np.zeros((1, 1)), model, 42)
    assert sampler().sweep() == 1.
    model.scalar = 0.
    assert sampler().sweep() == 0.
    model.sectors = (0,)
    for model.scalar in (1., np.nan, np.inf):
        with np.testing.assert_raises(FloatingPointError):
            sampler().sweep()
    print("Paired negative, zero, negative and nonfinite combined ratios checked")


def run_checks():
    seed = 1234
    model = HubbardModel(SquareLattice(8), U=4, dtau=.1)
    cuts = {(l, k) for l in (0, 4, 14, 24, 28, 34, 39) for k in (0, 31, 63)}
    print("Reviewed sampler, default parameters")
    audit(model, 40, seed, original_sampler(), cuts, 1)
    class EndOnly(original_sampler()):
        """Isolate propagation drift with accurate initial and final matrices."""
        def rebuild_green(self, sector):
            g, _, _ = reference(self.model, self.X, sector,
                                (self.M-1, self.X.shape[1]-1))
            return g
    print("Accurate rebuild only at the two ends of the default sweep")
    audit(model, 40, seed, EndOnly, cuts, 1)
    print("Current sampler, default parameters")
    err, wrong = audit(model, 40, seed, MonteCarloGreen, cuts, 3)
    assert err < 1e-8 and wrong == 0

    for test_model, M in [(HubbardModel(SquareLattice(2), dtau=.12), 7), (ShearModel(), 7)]:
        fields = test_model.initial_field(M, np.random.default_rng(seed)).shape[1]
        print(type(test_model).__name__, "all cuts")
        err, wrong = audit(test_model, M, seed, MonteCarloGreen,
                           {(l, k) for l in range(M) for k in range(fields)}, 2)
        assert err < 1e-10 and wrong == 0

    model = HubbardModel(SquareLattice(4), U=0, dtau=.1)
    eig, basis = np.linalg.eigh(model.hopping_matrix())
    exact = (basis * expit(4 * eig)) @ basis.T
    samples = simulate(model, 40, 1, 3, lambda g: {"G": g[+1]}, seed)
    error = np.max(abs(samples["G"] - exact))
    print("Noninteracting max G error", error)
    assert error < 1e-10
    drift_test = RuntimeGreenFunction(model, 40, seed)
    drift_test.MC.G[+1][0, 0] += .001
    with np.testing.assert_raises_regex(FloatingPointError, "Green drift"):
        drift_test.MC.sweep()
    model = HubbardModel(SquareLattice(4))
    def repeat():
        return simulate(model, 8, 2, 4, lambda g: {"G": g[-1]}, seed)["G"]
    np.testing.assert_array_equal(repeat(), repeat())
    print("Identical seeded interacting samples")
    check_signed_ratios()
    print("Colder interacting case, L=4, U=8, beta=12")
    err, wrong = audit(HubbardModel(SquareLattice(4), U=8), 120, seed, MonteCarloGreen,
                       {(0, 0), (62, 1), (119, 15)}, 3)
    assert err < 1e-8 and wrong == 0


if __name__ == "__main__":
    run_checks()
