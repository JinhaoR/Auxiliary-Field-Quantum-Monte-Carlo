"""Continuous-time interaction expansion for the two-component honeycomb model.

Import with src on the Python path. At zero twist the two spin traces
are identical and real. The sampler uses their square.
"""

import numpy as np

from lattice import HoneycombLattice


class FreeBand:
    """Free imaginary-time contractions at a fixed electronic boundary twist."""

    def __init__(self, kinetic, beta):
        self.beta = beta
        self.energies, basis = np.linalg.eigh(kinetic)
        # Element [i,j] is <c_i^dagger c_j> when evaluated at equal time.
        self.projectors = basis.conj()[:, None, :] * basis[None, :, :]
        self.log_holes = -np.logaddexp(0., -beta * self.energies)
        self.log_z = np.logaddexp(0., -beta * self.energies).sum()

    def contraction(self, create, annihilate, dt):
        # For dt >= 0 use exp(dt*e) f(e). The other branch is antiperiodic.
        later = dt >= 0
        lag = dt - self.beta * later
        propagator = np.exp(lag[..., None] * self.energies + self.log_holes)
        value = (self.projectors[create, annihilate] * propagator).sum(axis=-1)
        return np.where(later, value, -value)


class Simulation:
    """Grand-canonical CT-INT sampler. L counts honeycomb unit cells per side."""

    def __init__(self, L, beta, seed, t=1., U=-6., d=1., q=3., mu=-3.1):
        self.lattice = HoneycombLattice(L)
        self.beta = beta
        self.rng = np.random.default_rng(seed)
        self.t, self.mu = t, mu
        # First cell coordinate winds at A(0,y) -> B(L-1,y).
        self.seams = np.zeros(len(self.lattice.bonds), dtype=int)
        self.seams[np.arange(L) * (3 * L) + 1] = -1
        ops, kinds, coefficients, pairs = [], [], [], []

        def vertex(kind, coefficient, first=None, second=None):
            if coefficient > 0:
                ops.append((first or (-1, -1, 0), second or (-1, -1, 0)))
                kinds.append(kind)
                coefficients.append(coefficient)

        if U > 0 or d < 0 or q < 0:
            raise ValueError("The spin-square expansion requires U <= 0, d >= 0, q >= 0")
        for i in range(self.lattice.N):
            vertex(0, -U, first=(i, i, 0))
            vertex(0, -U, second=(i, i, 0))
        for (i, j), winding in zip(self.lattice.bonds, self.seams):
            forward, backward = (j, i, winding), (i, j, -winding)
            start = len(ops)
            for hop, reverse in ((forward, backward), (backward, forward)):
                vertex(1, d, first=hop)
                vertex(1, d, second=hop)
                vertex(2, q, hop, reverse)
            half = (len(ops) - start) // 2
            pairs.extend((v, v+half) for v in range(start, start+half))

        self.ops = np.asarray(ops, dtype=int).reshape(-1, 2, 3)
        self.kinds = np.asarray(kinds, dtype=int)
        self.activity = sum(coefficients)
        self.cumulative = np.cumsum(coefficients)
        self.pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        pair_coeffs = np.asarray(coefficients)[self.pairs[:, 0]]**2
        self.pair_cumulative = np.cumsum(pair_coeffs)
        self.free = self.free_band(0.)
        self.vertices = np.empty(0, dtype=int)
        self.times = np.empty(0)
        self.blocks = [np.empty((0, 0)), np.empty((0, 0))]
        self.logdet = 0.

    def free_band(self, electron_twist):
        dtype = complex if electron_twist else float
        kinetic = -self.mu * np.eye(self.lattice.N, dtype=dtype)
        for (i, j), winding in zip(self.lattice.bonds, self.seams):
            hop = -self.t
            if electron_twist:
                hop *= np.exp(1j * winding * electron_twist)
            kinetic[j, i] += hop
            kinetic[i, j] += np.conj(hop)
        return FreeBand(kinetic, self.beta)

    def change_blocks(self, vertices, times, blocks, insert, vertex, time, index):
        blocks = list(blocks)
        for band, (a, b, _) in enumerate(self.ops[vertex]):
            if a < 0:
                continue
            ops = self.ops[vertices, band]
            active = ops[:, 0] >= 0
            if insert:
                ops, tau = ops[active], times[active]
                n = len(tau)
                block = np.empty((n+1, n+1))
                block[:n, :n] = blocks[band]
                block[n, :n] = self.free.contraction(a, ops[:, 1], time - tau)
                block[:n, n] = self.free.contraction(ops[:, 0], b, tau - time)
                block[n, n] = self.free.contraction(a, b, np.asarray(0.))
            else:
                local_index = np.count_nonzero(active[:index])
                keep = np.arange(len(blocks[band])) != local_index
                block = blocks[band][np.ix_(keep, keep)]
            blocks[band] = block
        return blocks

    def step(self):
        if not self.activity:
            return
        n = len(self.vertices)
        insert = self.rng.random() < 0.5
        if len(self.pairs) and self.rng.random() < 0.30:
            # Insert both orientations of one transfer, or remove uniformly
            # from all existing conjugate pairs. These moves help sample
            # correlated transfers whose two constituents rarely occur alone.
            counts = np.bincount(self.vertices, minlength=len(self.ops))
            pairs_per_group = counts[self.pairs[:, 0]]*counts[self.pairs[:, 1]]
            existing = pairs_per_group.sum()
            activity = self.pair_cumulative[-1]
            if insert:
                group = np.searchsorted(self.pair_cumulative, self.rng.random()*activity)
                plus, minus = self.pairs[group]
                next_count = existing + counts[plus] + counts[minus] + 1
                log_proposal = np.log(self.beta**2*activity/next_count)
                changes = [(plus, self.rng.random()*self.beta, n),
                           (minus, self.rng.random()*self.beta, n+1)]
            elif existing:
                group = np.searchsorted(np.cumsum(pairs_per_group),
                                        self.rng.integers(existing), side="right")
                indices = [self.rng.choice(np.flatnonzero(self.vertices == v))
                           for v in self.pairs[group]]
                changes = [(self.vertices[i], self.times[i], i)
                           for i in sorted(indices, reverse=True)]
                log_proposal = np.log(existing/(self.beta**2*activity))
            else:
                return
        elif insert:
            vertex = np.searchsorted(self.cumulative, self.rng.random()*self.activity)
            time = self.rng.random() * self.beta
            index = n
            log_proposal = np.log(self.beta*self.activity/(n+1))
            changes = [(vertex, time, index)]
        elif n:
            index = self.rng.integers(n)
            vertex, time = self.vertices[index], self.times[index]
            log_proposal = np.log(n/(self.beta*self.activity))
            changes = [(vertex, time, index)]
        else:
            return
        vertices, times, blocks = self.vertices, self.times, self.blocks
        for vertex, time, index in changes:
            blocks = self.change_blocks(vertices, times, blocks, insert, vertex, time, index)
            if insert:
                vertices = np.append(vertices, vertex)
                times = np.append(times, time)
            else:
                vertices = np.delete(vertices, index)
                times = np.delete(times, index)
        logdet = sum(np.linalg.slogdet(block)[1] for block in blocks)
        if np.log(self.rng.random()) < log_proposal + 2*(logdet - self.logdet):
            self.blocks, self.logdet = blocks, logdet
            self.vertices, self.times = vertices, times

    def response(self, free, twist):
        """Symmetric flux response, 2[1-Re Z(phi)/Z(0)]/(beta*phi^2)."""
        phases, logs = [], []
        for band in range(2):
            ops = self.ops[self.vertices, band]
            active = ops[:, 0] >= 0
            ops, tau = ops[active], self.times[active]
            block = free.contraction(ops[:, 0, None], ops[None, :, 1],
                                     tau[:, None] - tau[None, :])
            phase, logdet = np.linalg.slogdet(block)
            # Each physical hopping pair carries twice the electron twist.
            phases.append(phase**2 * np.exp(1j*twist*ops[:, 2].sum()))
            logs.append(logdet)
        magnitude = np.exp(4*(free.log_z-self.free.log_z)
                           + 2*(sum(logs)-self.logdet))
        co = magnitude * (phases[0]*phases[1]).real
        counter = magnitude * (phases[0]*phases[1].conj()).real
        return 2*(1-np.asarray((co, counter)))/(self.beta*twist**2)

    def sample(self, warmup, measurements, steps, twist=0.1):
        """One row per bin: order_U, order_d, order_q, coflow, counterflow.

        The last two columns approach pair-phase free-energy curvatures along
        the first cell boundary as twist tends to zero (no geometry factor).
        Each warmup or measurement interval contains 'steps' proposals.
        """
        free = self.free_band(twist/2)
        rows = np.empty((measurements, 5))
        for _ in range(warmup * steps):
            self.step()
        for row in rows:
            for _ in range(steps):
                self.step()
            row[:3] = np.bincount(self.kinds[self.vertices], minlength=3)
            row[3:] = self.response(free, twist)
        return rows
