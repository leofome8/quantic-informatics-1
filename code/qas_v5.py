"""Artigo 4, round v5: extensions of qas_core3 requested by the QIP editorial assessment.

1. QCE evaluation mechanism (re-implementation, records the exact state of the kept circuit):
   fitness modes  qiskit_seed50  exact E + 0.486 SE (what the published code computes)
                  exact          exact E, no noise and no offset
                  gauss          exact E + fresh N(0,1) * SE at every call (the authors' estimator without its seed)
                  sampled        mean energy of 1024 real bitstrings
                  reeval         as sampled, but the parent is re-sampled every generation (no stored lucky value)
                  cvar           selection by CVaR(0.1) of the 1024 bitstrings (mean of the best 10%),
                                 stopping test on the mean of the same bitstrings
2. Architecture ablation under a fixed budget (no stop at the optimum), snapshots of the kept circuit at
   several budgets in one run (the run with a smaller budget is an exact prefix of the run with a larger one):
   Q-FIX-RAMP-P6    the linear ramp with p = 6 and the same tuned scale
   Q-FIX-CMA-RAMP   CMA-ES on the six angles, started at the tuned ramp (same start as the warm-started evolution)
   Q-EVO-WARM-ANG   the warm-started engine with angle mutations only (no term or layer added or removed)
   Q-EVO-WARM+CMA   warm-started evolution for half of the budget, then CMA-ES on all angles of the best circuit
   Q-EVO-QAOA+CMA   the same after evolution from random p = 1 circuits
"""
import math
import time

import numpy as np

import qas_core3 as Q

# ============================================================================ 1. QCE mechanism


def _stats(p, psi, E, shots):
    pr = np.abs(psi) ** 2
    m = float(pr @ E)
    var = max(float(pr @ (E * E)) - m * m, 0.0)
    return pr, m, math.sqrt(var / shots)


def qce_minimize_v5(p, rng, variant, shots=1024, generations=10000, tol=1.0, fitness="sampled", offspring=4):
    """Same loop as qas_core3.qce_minimize (one parent, four children, child accepted if <= stored parent value,
    stop when the stored value is within tol of the optimum or after `generations` generations). For
    fitness in {qiskit_seed50, sampled} the random stream is the one of qce_minimize."""
    psi0 = Q.zero_state(p.n) if variant == "af" else Q.apcd_state(p.n)
    E = -p.f
    ref = -p.f_max
    k10 = max(1, int(math.ceil(0.1 * shots)))
    cnt = {"evals": 0}

    def evaluate(g):
        """returns (selection value, stopping value)"""
        cnt["evals"] += 1
        psi = Q.run_qce(p, g, variant, psi0)
        if fitness in ("qiskit_seed50", "exact", "gauss"):
            _, m, se = _stats(p, psi, E, shots)
            if fitness == "qiskit_seed50":
                v = m + Q.QISKIT_Z0 * se
            elif fitness == "exact":
                v = m
            else:
                v = m + float(rng.normal()) * se
            return v, v
        e = E[Q.sample(psi, shots, rng)]
        mean = float(np.mean(e))
        if fitness == "cvar":
            return float(np.mean(np.sort(e)[:k10])), mean
        return mean, mean

    parents = [Q.qce_init(p.n, rng) for _ in range(offspring)]
    vals = [evaluate(g) for g in parents]
    k = int(np.argmin([v[0] for v in vals]))
    cur_g, (cur_v, cur_m) = parents[k], vals[k]
    gen = 1
    while True:
        if fitness == "reeval":
            cur_v, cur_m = evaluate(cur_g)
        if gen >= generations:
            break
        if tol is not None and cur_m - ref <= tol:
            break
        kids = [Q.qce_mutate(cur_g, p.n, rng, variant) for _ in range(offspring)]
        kv = [evaluate(g) for g in kids]
        j = int(np.argmin([v[0] for v in kv]))
        if kv[j][0] <= cur_v:
            cur_g, (cur_v, cur_m) = kids[j], kv[j]
        gen += 1
    psi = Q.run_qce(p, cur_g, variant, psi0)
    pr, m, se = _stats(p, psi, E, shots)
    opt = np.isclose(p.f, p.f_max)
    return dict(stored=cur_v, stored_mean=cur_m, exact_E=m, se=se, ref=ref, p_opt=float(pr[opt].sum()),
                gens=gen, evals=cnt["evals"], len=len(cur_g),
                n_2q=sum(1 for t in cur_g if len(t) == 4), S_max=max_cut_entropy(psi, p.n))


# ============================================================================ entanglement over every cut


def max_cut_entropy(psi, n):
    best = 0.0
    for a in range(1, n):
        s = np.linalg.svd(psi.reshape(2 ** a, 2 ** (n - a)), compute_uv=False)
        pr = s ** 2
        pr = pr[pr > 1e-14]
        best = max(best, float(-np.sum(pr * np.log2(pr))))
    return best


def max_schmidt_rank(psi, n, eps=1e-10):
    best = 1
    for a in range(1, n):
        s = np.linalg.svd(psi.reshape(2 ** a, 2 ** (n - a)), compute_uv=False)
        best = max(best, int(np.sum(s ** 2 > eps)))
    return best


# ============================================================================ 2. fixed-budget ablation


class CapLedger(Q.Ledger):
    """Ledger whose 'exhausted' can be capped below the total budget (used for the evolution half of a hybrid)."""

    def __init__(self, p, budget):
        super().__init__(p, budget, False)
        self.cap = budget

    @property
    def exhausted(self):
        return self.used >= min(self.cap, self.budget)


class Snap:
    """Tracks the kept circuit (best CVaR so far) and records it when the ledger reaches each checkpoint."""

    def __init__(self, p, led, checkpoints, grammar):
        self.p, self.led, self.grammar = p, led, grammar
        self.todo = sorted(checkpoints)
        self.best = (-np.inf, None)
        self.rows = []
        self.t0 = time.time()

    def offer(self, fit, genome):
        if fit > self.best[0]:
            self.best = (fit, [(gm, list(ts)) for gm, ts in genome])
        while self.todo and self.led.used >= self.todo[0]:
            b = self.todo.pop(0)
            self.rows.append(self.row(b))

    def row(self, b):
        g = self.best[1]
        psi = Q.run_anchored(self.p, g)
        d = Q.diagnostics(self.p, ("anchored", g, psi))
        d.update(S_max=max_cut_entropy(psi, self.p.n), chi_max=max_schmidt_rank(psi, self.p.n),
                 budget=b, used=self.led.used, final_ratio=Q.ratio(self.p, self.led.best_at(b)),
                 secs=time.time() - self.t0)
        return d


def _eval(p, led, snap, shots, rng):
    alpha = Q.CFG["alpha"]
    En = Q.e_norm(p)

    def ev(genome):
        fv = p.f[Q.sample(Q.run_anchored(p, genome, En), shots, rng)]
        led.record(fv)
        c = Q.cvar(fv, alpha)
        snap.offer(c, genome)
        return c
    return ev


def mutate_angles(genome, p, rng):
    """The angle moves of qas_core3.mutate_anchored only: perturb one gamma or one mixer angle."""
    g = [(gm, list(ts)) for gm, ts in genome]
    li = int(rng.integers(len(g)))
    sd = 0.2 * Q.CFG.get("mut_scale", 1.0)
    if rng.random() < 0.2 / 0.45 or not g[li][1]:
        gm, ts = g[li]
        g[li] = (float(gm + rng.normal(0, sd)), ts)
    else:
        ts = g[li][1]
        k = int(rng.integers(len(ts)))
        x = list(ts[k])
        x[-1] = float(x[-1] + rng.normal(0, sd))
        ts[k] = tuple(x)
    return g


def _flat(genome):
    x = []
    for gm, ts in genome:
        x.append(gm)
        x += [t[-1] for t in ts]
    return np.array(x, float)


def _unflat(genome, x):
    out, i = [], 0
    for gm, ts in genome:
        g = float(x[i]); i += 1
        nt = []
        for t in ts:
            y = list(t); y[-1] = float(x[i]); i += 1
            nt.append(tuple(y))
        out.append((g, nt))
    return out


def _cma_on(genome, ev, led, rng, sigma0=0.1):
    import cma
    x0 = _flat(genome)
    es = cma.CMAEvolutionStrategy(x0, sigma0, {"seed": int(rng.integers(1, 2 ** 31 - 1)), "verbose": -9})
    while not led.exhausted:
        xs = es.ask()
        fs = []
        for x in xs:
            if led.exhausted:
                break
            fs.append(-ev(_unflat(genome, np.asarray(x))))
        if len(fs) < len(xs):
            break
        es.tell(xs, fs)


def arm_fixed(arm, p, budget, shots, rng, checkpoints):
    led = CapLedger(p, budget)
    snap = Snap(p, led, checkpoints, "anchored")
    ev = _eval(p, led, snap, shots, rng)
    ramp = Q.ramp_genome(p)
    if arm == "Q-FIX-RAMP-P6":
        g6 = Q.ramp_genome(p, depth=6)
        psi6 = Q.run_anchored(p, g6)
        snap.best = (np.inf, g6)  # a fixed circuit: it is the kept circuit at every budget
        while not led.exhausted:
            led.record(p.f[Q.sample(psi6, shots, rng)])
            snap.offer(-np.inf, g6)
    elif arm == "Q-FIX-CMA-RAMP":
        _cma_on(ramp, ev, led, rng)
    elif arm == "Q-EVO-WARM-ANG":
        st = {"k": 0}

        def init():
            st["k"] += 1
            return [(gm, list(ts)) for gm, ts in ramp] if st["k"] == 1 else mutate_angles(ramp, p, rng)
        Q.mu_plus_lambda(init, lambda g: mutate_angles(g, p, rng), ev, led, rng)
    elif arm in ("Q-EVO-WARM+CMA", "Q-EVO-QAOA+CMA"):
        led.cap = budget // 2
        mut = lambda g: Q.mutate_anchored(g, p, rng)
        if arm == "Q-EVO-WARM+CMA":
            st = {"k": 0}

            def init():
                st["k"] += 1
                return [(gm, list(ts)) for gm, ts in ramp] if st["k"] == 1 else mut(ramp)
        else:
            init = lambda: Q.init_anchored(p, rng)
        Q.mu_plus_lambda(init, mut, ev, led, rng)
        led.cap = budget
        _cma_on(snap.best[1], ev, led, rng)
    else:
        raise ValueError(arm)
    while snap.todo:  # a budget the arm could not spend (cannot happen with budgets that are multiples of shots)
        snap.rows.append(snap.row(snap.todo.pop(0)))
    return snap.rows
