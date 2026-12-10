"""Equal-sample audit of evolutionary quantum architecture search (QAS)
for combinatorial optimisation -- version 2.

Currency: bitstring samples. A circuit evaluation with S shots costs S samples;
a classical evaluation of one bitstring costs 1. Every sample is a candidate
solution. Reference: exhaustive enumeration needs 2^N samples.

New in v2
  * set partitioning benchmark (Svensson et al. instances, as used by the
    QCE papers of Fernandez, Bloot and Moret)
  * Q-EVO-WARM: QAOA-anchored evolution warm-started from the fixed ramp
  * Q-QCE-AF / Q-QCE-APCD: faithful re-implementation of the published QCE
    ((1+4) scheme, their gate sets, mutation operators and initialisation)
  * C-GA (uniform crossover + bit-flip mutation, same engine), C-TABU
  * C-SA, C-TABU and the ramp angle all read their settings from CFG, which is
    filled by a tuning stage with the same number of configurations per method
    on tuning instances that are disjoint from the confirmatory ones.
"""
from __future__ import annotations

import math
import time
import zlib
from dataclasses import dataclass

import numpy as np

CDT = np.complex128

# ----------------------------------------------------------------------------
# Configuration (overwritten by the frozen tuning result)
# ----------------------------------------------------------------------------

DEFAULT_CFG = {
    "ramp_delta": {"maxcut3": 0.75, "sk": 0.75, "setpart": 0.75},
    "ramp_depth": 3,
    "sa_t0": {"maxcut3": 2.0, "sk": 2.0, "setpart": 2.0},
    "sa_t1": {"maxcut3": 0.05, "sk": 0.05, "setpart": 0.05},
    "tabu_tenure_frac": {"maxcut3": 0.25, "sk": 0.25, "setpart": 0.25},
    "tabu_restart_mult": {"maxcut3": 4, "sk": 4, "setpart": 4},
    "mu": 8, "lam": 8, "tourn": 2, "alpha": 0.1,
    "ga_pc": {"maxcut3": 0.8, "sk": 0.8, "setpart": 0.8},
    "ga_mu": {"maxcut3": 8, "sk": 8, "setpart": 8},
    "qce_offspring": 4,
}
CFG = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_CFG.items()}
STOP_AT_OPT = False


def cfg_fam(key, fam):
    v = CFG[key]
    return v[fam] if isinstance(v, dict) else v


# ----------------------------------------------------------------------------
# Problems
# ----------------------------------------------------------------------------


@dataclass
class Problem:
    family: str
    name: str
    n: int
    edges: np.ndarray  # (m,2) pairs with a nonzero ZZ coupling
    J: np.ndarray  # (m,) couplings on those pairs
    h: np.ndarray  # (n,) local fields
    energy: np.ndarray  # (2^n,) Ising energy up to a constant; lower is better
    f: np.ndarray  # (2^n,) objective to MAXIMISE
    f_max: float
    f_min: float
    zvec: np.ndarray  # (n,2^n) int8, z = 1 - 2 b
    n_opt: int


def _bits(n):
    idx = np.arange(2 ** n, dtype=np.int64)
    sh = (n - 1 - np.arange(n)).astype(np.int64)
    return ((idx[:, None] >> sh) & 1).astype(np.int8)  # qubit 0 = MSB


def random_regular_graph(n, d, rng):
    for _ in range(10_000):
        stubs = np.repeat(np.arange(n), d)
        rng.shuffle(stubs)
        pairs = stubs.reshape(-1, 2)
        if np.any(pairs[:, 0] == pairs[:, 1]):
            continue
        e = np.sort(pairs, axis=1)
        if len({tuple(x) for x in e}) != len(e):
            continue
        return e
    raise RuntimeError("could not sample regular graph")


def _finish(family, name, n, edges, J, h, energy, f, z):
    fmax, fmin = float(f.max()), float(f.min())
    return Problem(family, name, n, np.asarray(edges, dtype=np.int64).reshape(-1, 2), np.asarray(J, float),
                   np.asarray(h, float), energy, f, fmax, fmin, z, int(np.sum(np.isclose(f, fmax))))


def make_problem(family, n, seed):
    """Random instance families (instance determined by seed)."""
    rng = np.random.default_rng(10_000 + seed * 97 + n)
    if family == "maxcut3":
        edges = random_regular_graph(n, 3, rng)
        J = np.ones(len(edges))
    elif family == "sk":
        edges = np.stack(np.triu_indices(n, 1), axis=1)
        J = rng.choice([-1.0, 1.0], size=len(edges))
    else:
        raise ValueError(family)
    z = (1 - 2 * _bits(n)).T.astype(np.int8)
    E = np.zeros(2 ** n)
    for (i, j), w in zip(edges, J):
        E += w * (z[i] * z[j])
    f = (len(edges) - E) / 2.0 if family == "maxcut3" else -E
    return _finish(family, f"{family}-n{n}-s{seed}", n, edges, J, np.zeros(n), E, f, z)


def parse_sp(text):
    L = text.strip().splitlines()
    n = int(L[0])
    w = np.array([int(x) for x in L[1].split(",")], float)
    c = np.array([int(x) for x in L[2].split(",")], float)
    A = np.array([[int(x) for x in l.split()] for l in L[3:]], float)
    return n, w, c, A


def make_setpart(name, text):
    """Set partitioning QUBO E(x) = w.x + sum_i c_i (A_i.x - 1)^2 (Svensson et al.;
    same penalty form as Fernandez et al.). f = -E, so f_max = -optimum."""
    n, w, c, A = parse_sp(text)
    b = _bits(n).astype(float)
    E = b @ w + ((b @ A.T - 1.0) ** 2) @ c
    # Ising coefficients with x = (1 - z)/2 (used for scales and mixer edges)
    q = w - (A * c[:, None]).sum(0)  # linear QUBO term (A binary)
    Q = 2.0 * (A.T * c) @ A  # pairwise QUBO term Q_jk for j != k
    np.fill_diagonal(Q, 0.0)
    iu = np.triu_indices(n, 1)
    Jm = Q[iu] / 4.0
    keep = np.abs(Jm) > 0
    edges = np.stack(iu, axis=1)[keep]
    J = Jm[keep]
    h = -q / 2.0 - Q.sum(1) / 4.0
    z = (1 - 2 * _bits(n)).T.astype(np.int8)
    return _finish("setpart", name, n, edges, J, h, E, -E, z)


SP_TEXT = {}  # filled by the notebook / loader: name -> instance text


def load_sp_dir(path):
    import glob, os
    for fn in glob.glob(os.path.join(path, "*.txt")):
        SP_TEXT[os.path.basename(fn)[:-4]] = open(fn).read()


def get_problem(family, n, seed, inst=None):
    if family == "setpart":
        return make_setpart(inst, SP_TEXT[inst])
    return make_problem(family, n, seed)


def ratio(p, fval):
    return (fval - p.f_min) / (p.f_max - p.f_min)


def e_scale(p):
    """RMS local field sqrt((2 sum J^2 + sum h^2)/n). For 3-regular Max-Cut this is
    sqrt(3); for +-1 SK it is sqrt(n-1) (the usual 1/sqrt(n) convention)."""
    return math.sqrt((2.0 * float(np.sum(p.J ** 2)) + float(np.sum(p.h ** 2))) / p.n)


def e_norm(p):
    return (p.energy - np.mean(p.energy)) / e_scale(p)


# ----------------------------------------------------------------------------
# Statevector simulator
# ----------------------------------------------------------------------------

_H = np.array([[1, 1], [1, -1]], dtype=CDT) / math.sqrt(2)
_RXP2 = np.array([[1, -1j], [-1j, 1]], dtype=CDT) / math.sqrt(2)


def _rx(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=CDT)


def _ry(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=CDT)


def _rz(t):
    return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]], dtype=CDT)


def apply_1q(psi, U, q, n):
    v = psi.reshape(2 ** q, 2, 2 ** (n - q - 1))
    a0 = v[:, 0, :].copy()
    a1 = v[:, 1, :]
    out = np.empty_like(v)
    out[:, 0, :] = U[0, 0] * a0 + U[0, 1] * a1
    out[:, 1, :] = U[1, 0] * a0 + U[1, 1] * a1
    return out.reshape(-1)


def apply_controlled_1q(psi, U, c, t, n):
    v = psi.reshape([2] * n).copy()
    sl = [slice(None)] * n
    sl[c] = 1
    sub = v[tuple(sl)]
    ta = t if t < c else t - 1
    sub = np.moveaxis(sub, ta, 0)
    a0 = sub[0].copy()
    a1 = sub[1].copy()
    sub[0] = U[0, 0] * a0 + U[0, 1] * a1
    sub[1] = U[1, 0] * a0 + U[1, 1] * a1
    v[tuple(sl)] = np.moveaxis(sub, 0, ta)
    return v.reshape(-1)


def apply_cnot(psi, c, t, n):
    v = psi.reshape([2] * n).copy()
    sl = [slice(None)] * n
    sl[c] = 1
    sub = v[tuple(sl)]
    ta = t if t < c else t - 1
    v[tuple(sl)] = np.flip(sub, axis=ta)
    return v.reshape(-1)


def apply_zz(psi, p, i, j, theta):
    return psi * np.exp(-0.5j * theta * (p.zvec[i] * p.zvec[j]))


def apply_xx(psi, p, i, j, theta):
    n = p.n
    psi = apply_1q(apply_1q(psi, _H, i, n), _H, j, n)
    psi = apply_zz(psi, p, i, j, theta)
    return apply_1q(apply_1q(psi, _H, i, n), _H, j, n)


def apply_yy(psi, p, i, j, theta):
    n = p.n
    A, Ad = _RXP2, _RXP2.conj().T
    psi = apply_1q(apply_1q(psi, A, i, n), A, j, n)
    psi = apply_zz(psi, p, i, j, theta)
    return apply_1q(apply_1q(psi, Ad, i, n), Ad, j, n)


def plus_state(n):
    return np.full(2 ** n, 1 / math.sqrt(2 ** n), dtype=CDT)


def zero_state(n):
    psi = np.zeros(2 ** n, dtype=CDT)
    psi[0] = 1.0
    return psi


def apcd_state(n, beta=0.5):
    """Fernandez et al. APCD prefix with gamma=0: H then RX(2 beta) on every qubit."""
    u = _rx(2 * beta) @ _H
    single = u @ np.array([1, 0], dtype=CDT)
    psi = single
    for _ in range(n - 1):
        psi = np.kron(psi, single)
    return psi.astype(CDT)


# ----------------------------------------------------------------------------
# Genomes
# ----------------------------------------------------------------------------
# free grammar (v1): ("rx"|"ry"|"rz", q, t), ("cx", c, t), ("zz", i, j, t); start |0>
# QCE grammar: ("rx"|"ry"|"rz", q, t), ("crx"|"cry"|"crz"|"rxx"|"ryy"|"rzz", a, b, t)
# anchored grammar: [(gamma, [("x"|"y", q, b) | ("xx"|"yy", i, j, b)]), ...]; start |+>


def run_gates(p, genome, psi):
    n = p.n
    for g in genome:
        k = g[0]
        if k == "rx":
            psi = apply_1q(psi, _rx(g[2]), g[1], n)
        elif k == "ry":
            psi = apply_1q(psi, _ry(g[2]), g[1], n)
        elif k == "rz":
            psi = apply_1q(psi, _rz(g[2]), g[1], n)
        elif k == "cx":
            psi = apply_cnot(psi, g[1], g[2], n)
        elif k in ("zz", "rzz"):
            psi = apply_zz(psi, p, g[1], g[2], g[3])
        elif k == "rxx":
            psi = apply_xx(psi, p, g[1], g[2], g[3])
        elif k == "ryy":
            psi = apply_yy(psi, p, g[1], g[2], g[3])
        elif k == "crx":
            psi = apply_controlled_1q(psi, _rx(g[3]), g[1], g[2], n)
        elif k == "cry":
            psi = apply_controlled_1q(psi, _ry(g[3]), g[1], g[2], n)
        elif k == "crz":
            psi = apply_controlled_1q(psi, _rz(g[3]), g[1], g[2], n)
        else:
            raise ValueError(k)
    return psi


def run_free(p, genome):
    return run_gates(p, genome, zero_state(p.n))


def run_anchored(p, genome, En=None):
    n = p.n
    En = e_norm(p) if En is None else En
    psi = plus_state(n)
    for gamma, terms in genome:
        psi = psi * np.exp(-1j * gamma * En)
        for t in terms:
            if t[0] == "x":
                psi = apply_1q(psi, _rx(2 * t[2]), t[1], n)
            elif t[0] == "y":
                psi = apply_1q(psi, _ry(2 * t[2]), t[1], n)
            elif t[0] == "xx":
                psi = apply_xx(psi, p, t[1], t[2], 2 * t[3])
            elif t[0] == "yy":
                psi = apply_yy(psi, p, t[1], t[2], 2 * t[3])
    return psi


def qaoa_genome(gammas, betas, n):
    """Standard QAOA for minimising E: exp(-i g E) then exp(+i b sum X)."""
    return [(float(g), [("x", q, -float(b)) for q in range(n)]) for g, b in zip(gammas, betas)]


def ramp_genome(p, delta=None, depth=None):
    depth = CFG["ramp_depth"] if depth is None else depth
    delta = cfg_fam("ramp_delta", p.family) if delta is None else delta
    k = (np.arange(depth) + 0.5) / depth
    return qaoa_genome(k * delta, (1 - k) * delta, p.n)


TWO_Q = {"cx", "zz", "rzz", "rxx", "ryy", "crx", "cry", "crz"}


def n_two_qubit(genome, grammar, p):
    if grammar in ("free", "qce-af", "qce-apcd"):
        return sum(1 for g in genome if g[0] in TWO_Q)
    return sum(len(p.edges) + sum(1 for t in terms if t[0] in ("xx", "yy")) for _, terms in genome)


def n_params(genome, grammar):
    if grammar in ("free", "qce-af", "qce-apcd"):
        return sum(1 for g in genome if g[0] != "cx")
    return sum(1 + len(t) for _, t in genome)


# --- free grammar (v1) --------------------------------------------------------


def _rand_free_gate(n, rng):
    k = rng.choice(["rx", "ry", "rz", "cx", "zz"], p=[0.25, 0.25, 0.1, 0.2, 0.2])
    if k in ("cx", "zz"):
        i, j = rng.choice(n, 2, replace=False)
        return ("cx", int(i), int(j)) if k == "cx" else ("zz", int(i), int(j), float(rng.uniform(-math.pi, math.pi)))
    return (str(k), int(rng.integers(n)), float(rng.uniform(-math.pi, math.pi)))


def random_free(n, rng, lmin=None, lmax=None):
    lmin = n if lmin is None else lmin
    lmax = 6 * n if lmax is None else lmax
    return [_rand_free_gate(n, rng) for _ in range(int(rng.integers(lmin, lmax + 1)))]


def init_free(n, rng):
    g = [("ry", q, float(rng.uniform(-math.pi, math.pi))) for q in range(n)]
    g += [("cx", q, q + 1) for q in range(n - 1)]
    return g


def mutate_free(genome, n, rng, lmax=None):
    lmax = 6 * n if lmax is None else lmax
    g = list(genome)
    op = rng.choice(["insert", "delete", "swap", "modify"])
    if op == "insert" and len(g) < lmax:
        g.insert(int(rng.integers(len(g) + 1)), _rand_free_gate(n, rng))
    elif op == "delete" and len(g) > 1:
        del g[int(rng.integers(len(g)))]
    elif op == "swap" and len(g) > 1:
        i, j = rng.choice(len(g), 2, replace=False)
        g[i], g[j] = g[j], g[i]
    else:
        idx = [k for k, x in enumerate(g) if x[0] != "cx"]
        if idx:
            k = int(rng.choice(idx))
            x = list(g[k])
            x[-1] = float(x[-1] + rng.normal(0, 0.3 * CFG.get("mut_scale", 1.0)))
            g[k] = tuple(x)
    return g


# --- QCE grammar (faithful to Fernandez et al.'s public code) -----------------

QCE_DOUBLE = ["crx", "cry", "crz", "rxx", "ryy", "rzz"]


def qce_single_set(variant):
    return ["rx", "ry", "rz"] if variant == "af" else ["ry"]


def qce_init(n, rng):
    return [(str(rng.choice(["rx", "ry", "rz"])), int(rng.integers(n)), float(rng.uniform(0, 2 * math.pi)))]


def _qce_rand_gate(n, rng, variant, lo, hi):
    if rng.random() < 0.5:
        return (str(rng.choice(qce_single_set(variant))), int(rng.integers(n)), float(rng.uniform(lo, hi)))
    k = str(rng.choice(QCE_DOUBLE))
    a = int(rng.integers(n))
    b = int(rng.choice([q for q in range(n) if q != a]))
    return (k, a, b, float(rng.uniform(lo, hi)))


def qce_mutate(genome, n, rng, variant):
    g = list(genome)
    draw = rng.choice(["INSERT", "DELETE", "SWAP", "MODIFY"])
    if len(g) <= 1 or draw == "INSERT":
        g.insert(int(rng.integers(len(g) + 1)), _qce_rand_gate(n, rng, variant, -2 * math.pi, 2 * math.pi))
    elif draw == "DELETE":
        del g[int(rng.integers(len(g)))]
    elif draw == "SWAP":
        i = int(rng.integers(len(g)))
        g[i] = _qce_rand_gate(n, rng, variant, 0.0, 2 * math.pi)
    else:
        i = int(rng.integers(len(g)))
        x = list(g[i])
        x[-1] = float(x[-1] + rng.normal(0, 0.1))
        g[i] = tuple(x)
    return g


def run_qce(p, genome, variant, psi0=None):
    if psi0 is None:
        psi0 = zero_state(p.n) if variant == "af" else apcd_state(p.n)
    return run_gates(p, genome, psi0.copy())


# --- anchored grammar ---------------------------------------------------------


def _rand_term(p, rng):
    k = rng.choice(["x", "y", "xx", "yy"], p=[0.4, 0.2, 0.2, 0.2])
    b = float(rng.uniform(-math.pi / 2, math.pi / 2))
    if k in ("x", "y") or len(p.edges) == 0:
        return (str(k) if k in ("x", "y") else "x", int(rng.integers(p.n)), b)
    e = p.edges[int(rng.integers(len(p.edges)))]
    return (str(k), int(e[0]), int(e[1]), b)


def init_anchored(p, rng):
    return qaoa_genome([float(rng.uniform(0, 1))], [float(rng.uniform(0, 1))], p.n)


def random_anchored(p, rng, pmax=4):
    out = []
    for _ in range(int(rng.integers(1, pmax + 1))):
        k = int(rng.integers(1, 2 * p.n + 1))
        out.append((float(rng.uniform(-math.pi, math.pi)), [_rand_term(p, rng) for _ in range(k)]))
    return out


def mutate_anchored(genome, p, rng, pmax=4, tmax=None):
    tmax = 3 * p.n if tmax is None else tmax
    g = [(gm, list(ts)) for gm, ts in genome]
    op = rng.choice(["gamma", "beta", "add_term", "del_term", "add_layer", "del_layer"],
                    p=[0.2, 0.25, 0.2, 0.15, 0.1, 0.1])
    li = int(rng.integers(len(g)))
    if op == "gamma":
        gm, ts = g[li]
        g[li] = (float(gm + rng.normal(0, 0.2 * CFG.get("mut_scale", 1.0))), ts)
    elif op == "beta" and g[li][1]:
        ts = g[li][1]
        k = int(rng.integers(len(ts)))
        x = list(ts[k])
        x[-1] = float(x[-1] + rng.normal(0, 0.2 * CFG.get("mut_scale", 1.0)))
        ts[k] = tuple(x)
    elif op == "add_term" and len(g[li][1]) < tmax:
        g[li][1].append(_rand_term(p, rng))
    elif op == "del_term" and len(g[li][1]) > 1:
        del g[li][1][int(rng.integers(len(g[li][1])))]
    elif op == "add_layer" and len(g) < pmax:
        gm, ts = g[-1]
        g.append((float(gm), [tuple(t) for t in ts]))
    elif op == "del_layer" and len(g) > 1:
        del g[li]
    else:
        gm, ts = g[li]
        g[li] = (float(gm + rng.normal(0, 0.2 * CFG.get("mut_scale", 1.0))), ts)
    return g


# ----------------------------------------------------------------------------
# Budget ledger
# ----------------------------------------------------------------------------


class Ledger:
    def __init__(self, p, budget, stop_at_opt=False):
        self.p, self.budget, self.stop_at_opt = p, budget, stop_at_opt
        self.used = 0
        self.best = -np.inf
        self.trace_s = [0]
        self.trace_f = [-np.inf]
        self.hit = None

    @property
    def exhausted(self):
        return self.used >= self.budget or (self.stop_at_opt and self.hit is not None)

    def record(self, fvals):
        room = self.budget - self.used
        if room <= 0 or (self.stop_at_opt and self.hit is not None):
            return
        fvals = np.asarray(fvals)[:room]
        cm = np.maximum.accumulate(fvals)
        if self.hit is None:
            k = np.flatnonzero(np.isclose(fvals, self.p.f_max))
            if k.size:
                self.hit = self.used + int(k[0]) + 1
        prev = np.concatenate([[self.best], cm[:-1]])
        for k in np.flatnonzero(cm > np.maximum(prev, self.best)):
            self.trace_s.append(self.used + int(k) + 1)
            self.trace_f.append(float(cm[k]))
        self.used += len(fvals)
        self.best = max(self.best, float(cm[-1]))

    def best_at(self, s):
        k = np.searchsorted(self.trace_s, s, side="right") - 1
        return self.trace_f[k]


def sample(psi, shots, rng):
    pr = np.abs(psi) ** 2
    cdf = np.cumsum(pr)
    cdf /= cdf[-1]
    return np.minimum(np.searchsorted(cdf, rng.random(shots)), len(pr) - 1)


def cvar(fvals, alpha):
    k = max(1, int(math.ceil(alpha * len(fvals))))
    return float(np.mean(np.sort(fvals)[-k:]))


# ----------------------------------------------------------------------------
# Shared (mu + lambda) engine, optional crossover
# ----------------------------------------------------------------------------


def mu_plus_lambda(init_fn, mutate_fn, eval_fn, ledger, rng, mu=None, lam=None, tourn=None,
                   crossover_fn=None, pc=0.0):
    mu = CFG["mu"] if mu is None else mu
    lam = CFG["lam"] if lam is None else lam
    tourn = CFG["tourn"] if tourn is None else tourn
    pop = []
    for _ in range(mu):
        if ledger.exhausted:
            break
        x = init_fn()
        pop.append((eval_fn(x), x))

    def pick():
        cand = [pop[int(rng.integers(len(pop)))] for _ in range(tourn)]
        return max(cand, key=lambda t: t[0])[1]

    while not ledger.exhausted:
        kids = []
        for _ in range(lam):
            if ledger.exhausted:
                break
            p1 = pick()
            if crossover_fn is not None and rng.random() < pc:
                child = mutate_fn(crossover_fn(p1, pick()))
            else:
                child = mutate_fn(p1)
            kids.append((eval_fn(child), child))
        pop = sorted(pop + kids, key=lambda t: t[0], reverse=True)[:mu]
    return max(pop, key=lambda t: t[0])


# ----------------------------------------------------------------------------
# Arms
# ----------------------------------------------------------------------------


def _circuit_eval(p, ledger, runner, shots, rng):
    alpha = CFG["alpha"]

    def ev(genome):
        fv = p.f[sample(runner(genome), shots, rng)]
        ledger.record(fv)
        return cvar(fv, alpha)
    return ev


def arm_q_fix_ramp(p, budget, shots, rng):
    led = Ledger(p, budget, STOP_AT_OPT)
    genome = ramp_genome(p)
    psi = run_anchored(p, genome)
    while not led.exhausted:
        led.record(p.f[sample(psi, shots, rng)])
    return led, ("anchored", genome, psi)


def arm_q_fix_cma(p, budget, shots, rng):
    import cma
    depth = CFG["ramp_depth"]
    led = Ledger(p, budget, STOP_AT_OPT)
    En = e_norm(p)
    best = {"fit": -np.inf, "g": None}

    def obj(x):
        g = qaoa_genome(x[:depth], x[depth:], p.n)
        fv = p.f[sample(run_anchored(p, g, En), shots, rng)]
        led.record(fv)
        c = cvar(fv, CFG["alpha"])
        if c > best["fit"]:
            best.update(fit=c, g=g)
        return -c

    x0 = np.concatenate([np.linspace(0.1, 0.6, depth), np.linspace(0.6, 0.1, depth)])
    es = cma.CMAEvolutionStrategy(x0, 0.3, {"seed": int(rng.integers(1, 2 ** 31 - 1)), "verbose": -9})
    while not led.exhausted:
        xs = es.ask()
        fs = []
        for x in xs:
            if led.exhausted:
                break
            fs.append(obj(np.asarray(x)))
        if len(fs) < len(xs):
            break
        es.tell(xs, fs)
    return led, ("anchored", best["g"], run_anchored(p, best["g"], En))


def arm_q_evo(p, budget, shots, rng, grammar, warm=False):
    led = Ledger(p, budget, STOP_AT_OPT)
    if grammar == "free":
        runner = lambda g: run_free(p, g)
        init = lambda: init_free(p.n, rng)
        mut = lambda g: mutate_free(g, p.n, rng)
    else:
        En = e_norm(p)
        runner = lambda g: run_anchored(p, g, En)
        mut = lambda g: mutate_anchored(g, p, rng)
        if warm:
            base = ramp_genome(p)
            state = {"k": 0}

            def init():
                state["k"] += 1
                return [(gm, list(ts)) for gm, ts in base] if state["k"] == 1 else mut(base)
        else:
            init = lambda: init_anchored(p, rng)
    fit, g = mu_plus_lambda(init, mut, _circuit_eval(p, led, runner, shots, rng), led, rng)
    return led, (grammar, g, runner(g))


def arm_q_rand(p, budget, shots, rng, grammar):
    led = Ledger(p, budget, STOP_AT_OPT)
    if grammar == "free":
        runner = lambda g: run_free(p, g)
        gen = lambda: random_free(p.n, rng)
    else:
        En = e_norm(p)
        runner = lambda g: run_anchored(p, g, En)
        gen = lambda: random_anchored(p, rng)
    ev = _circuit_eval(p, led, runner, shots, rng)
    best = (-np.inf, None)
    while not led.exhausted:
        g = gen()
        c = ev(g)
        if c > best[0]:
            best = (c, g)
    return led, (grammar, best[1], runner(best[1]))


QISKIT_Z0 = float(np.random.default_rng(50).normal())  # the single draw a seed-50 qiskit Estimator reuses on every call


def qce_minimize(p, rng, variant, shots, ledger=None, generations=None, tol=None, offspring=None, fitness="sampled"):
    """Faithful QCE: one parent, `offspring` mutated children per generation, the
    parent keeps its stored (sampled) value, acceptance if a child is <= parent.
    Fitness = sampled expectation of the cost (lower is better), or with
    fitness="qiskit_seed50" the deterministic value the published code obtains.
    Returns the value trace (their metric) and the final genome."""
    offspring = CFG["qce_offspring"] if offspring is None else offspring
    psi0 = zero_state(p.n) if variant == "af" else apcd_state(p.n)
    E = -p.f
    ref = -p.f_max

    def evaluate(g):
        psi = run_qce(p, g, variant, psi0)
        if fitness == "qiskit_seed50":
            # what the published code computes: qiskit's reference Estimator with shots=1024 and a fixed
            # seed adds rng.normal(mean, sqrt(var/shots)) with a fresh default_rng(50) on every call,
            # i.e. the same draw z0 each time -> exact expectation + z0 * standard error
            pr = np.abs(psi) ** 2
            m = float(pr @ E)
            var = max(float(pr @ (E * E)) - m * m, 0.0)
            return m + QISKIT_Z0 * math.sqrt(var / shots)
        idx = sample(psi, shots, rng)
        if ledger is not None:
            ledger.record(p.f[idx])
        return float(np.mean(E[idx]))

    parents = [qce_init(p.n, rng) for _ in range(offspring)]
    vals = [evaluate(g) for g in parents]
    k = int(np.argmin(vals))
    cur_g, cur_v = parents[k], vals[k]
    trace = [cur_v]
    gen = 1
    while True:
        if ledger is not None and ledger.exhausted:
            break
        if generations is not None and gen >= generations:
            break
        if tol is not None and cur_v - ref <= tol:
            break
        kids = [qce_mutate(cur_g, p.n, rng, variant) for _ in range(offspring)]
        kv = []
        for g in kids:
            if ledger is not None and ledger.exhausted:
                break
            kv.append(evaluate(g))
        if kv:
            j = int(np.argmin(kv))
            if kv[j] <= cur_v:
                cur_g, cur_v = kids[j], kv[j]
        trace.append(cur_v)
        gen += 1
    return trace, cur_g


def arm_q_qce(p, budget, shots, rng, variant):
    led = Ledger(p, budget, STOP_AT_OPT)
    _, g = qce_minimize(p, rng, variant, shots, ledger=led)
    return led, ("qce-" + variant, g, run_qce(p, g, variant))


def _bits_to_idx(b, w):
    return int(np.dot(b, w))


def arm_c_evo(p, budget, rng, crossover=False):
    led = Ledger(p, budget, STOP_AT_OPT)
    n = p.n
    w = 1 << (n - 1 - np.arange(n))

    def ev(b):
        fv = p.f[_bits_to_idx(b, w)]
        led.record(np.array([fv]))
        return fv

    def mut(b):
        m = rng.random(n) < 1.0 / n
        if not m.any():
            m[int(rng.integers(n))] = True
        return np.where(m, 1 - b, b)

    def ux(a, b):
        return np.where(rng.random(n) < 0.5, a, b)

    if crossover:
        mu_plus_lambda(lambda: rng.integers(0, 2, n), mut, ev, led, rng, mu=cfg_fam("ga_mu", p.family),
                       lam=cfg_fam("ga_mu", p.family), crossover_fn=ux, pc=cfg_fam("ga_pc", p.family))
    else:
        mu_plus_lambda(lambda: rng.integers(0, 2, n), mut, ev, led, rng)
    return led, None


def arm_c_sa(p, budget, rng):
    led = Ledger(p, budget, STOP_AT_OPT)
    n = p.n
    t0, t1 = cfg_fam("sa_t0", p.family), cfg_fam("sa_t1", p.family)
    scale = e_scale(p) * (2.0 if p.family != "maxcut3" else 1.0)  # f is E/2 for Max-Cut, -E otherwise
    x = int(rng.integers(2 ** n))
    fx = p.f[x]
    led.record(np.array([fx]))
    while not led.exhausted:
        T = scale * t0 * (t1 / t0) ** (led.used / budget)
        y = x ^ (1 << int(rng.integers(n)))
        fy = p.f[y]
        led.record(np.array([fy]))
        if fy >= fx or rng.random() < math.exp((fy - fx) / T):
            x, fx = y, fy
    return led, None


def arm_c_tabu(p, budget, rng):
    """Single-flip tabu search; scanning the n neighbours costs n samples."""
    led = Ledger(p, budget, STOP_AT_OPT)
    n = p.n
    tenure = max(1, int(round(cfg_fam("tabu_tenure_frac", p.family) * n)))
    restart = int(cfg_fam("tabu_restart_mult", p.family) * n)
    masks = (1 << (n - 1 - np.arange(n))).astype(np.int64)
    x = int(rng.integers(2 ** n))
    led.record(np.array([p.f[x]]))
    best_local = p.f[x]
    tabu_until = np.zeros(n, dtype=np.int64)
    it, since = 0, 0
    while not led.exhausted:
        nb = x ^ masks
        fv = p.f[nb]
        led.record(fv)
        allowed = (tabu_until <= it) | (fv > best_local)
        if not allowed.any():
            allowed[:] = True
        cand = np.flatnonzero(allowed)
        top = cand[fv[cand] == fv[cand].max()]
        k = int(rng.choice(top))
        x = int(nb[k])
        tabu_until[k] = it + tenure
        if fv[k] > best_local:
            best_local, since = fv[k], 0
        else:
            since += 1
        it += 1
        if since >= restart and not led.exhausted:
            x = int(rng.integers(2 ** n))
            led.record(np.array([p.f[x]]))
            best_local, since = p.f[x], 0
            tabu_until[:] = 0
    return led, None


def arm_c_unif(p, budget, rng):
    led = Ledger(p, budget, STOP_AT_OPT)
    while not led.exhausted:
        led.record(p.f[rng.integers(0, 2 ** p.n, min(4096, budget - led.used))])
    return led, None


ARMS = ["Q-FIX-RAMP", "Q-FIX-CMA", "Q-EVO-QAOA", "Q-EVO-WARM", "Q-EVO-FREE", "Q-QCE-AF", "Q-QCE-APCD",
        "Q-RAND-QAOA", "Q-RAND-FREE", "C-EVO", "C-GA", "C-SA", "C-TABU", "C-UNIF"]


def run_arm(arm, p, budget, shots, rng):
    return {
        "Q-FIX-RAMP": lambda: arm_q_fix_ramp(p, budget, shots, rng),
        "Q-FIX-CMA": lambda: arm_q_fix_cma(p, budget, shots, rng),
        "Q-EVO-QAOA": lambda: arm_q_evo(p, budget, shots, rng, "anchored"),
        "Q-EVO-WARM": lambda: arm_q_evo(p, budget, shots, rng, "anchored", warm=True),
        "Q-EVO-FREE": lambda: arm_q_evo(p, budget, shots, rng, "free"),
        "Q-QCE-AF": lambda: arm_q_qce(p, budget, shots, rng, "af"),
        "Q-QCE-APCD": lambda: arm_q_qce(p, budget, shots, rng, "apcd"),
        "Q-RAND-QAOA": lambda: arm_q_rand(p, budget, shots, rng, "anchored"),
        "Q-RAND-FREE": lambda: arm_q_rand(p, budget, shots, rng, "free"),
        "C-EVO": lambda: arm_c_evo(p, budget, rng),
        "C-GA": lambda: arm_c_evo(p, budget, rng, crossover=True),
        "C-SA": lambda: arm_c_sa(p, budget, rng),
        "C-TABU": lambda: arm_c_tabu(p, budget, rng),
        "C-UNIF": lambda: arm_c_unif(p, budget, rng),
    }[arm]()


# ----------------------------------------------------------------------------
# Diagnostics and one grid cell
# ----------------------------------------------------------------------------


def half_cut_entropy(psi, n):
    a = n // 2
    s = np.linalg.svd(psi.reshape(2 ** a, 2 ** (n - a)), compute_uv=False)
    pr = s ** 2
    pr = pr[pr > 1e-14]
    return float(-np.sum(pr * np.log2(pr)))


def diagnostics(p, circ):
    grammar, genome, psi = circ
    pr = np.abs(psi) ** 2
    return {"max_prob": float(pr.max()), "p_opt": float(pr[np.isclose(p.f, p.f_max)].sum()),
            "exp_ratio": ratio(p, float(pr @ p.f)), "S_half": half_cut_entropy(psi, p.n),
            "n_2q": n_two_qubit(genome, grammar, p), "n_params": n_params(genome, grammar)}


def arm_id(arm):
    return zlib.crc32(arm.encode()) & 0x7FFFFFFF


def set_cfg(cfg):
    global CFG
    CFG = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_CFG.items()}
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(CFG.get(k), dict):
            CFG[k].update(v)
        else:
            CFG[k] = v


def run_cell(family, n, seed, arm, shots, budget_mult, checkpoints=(1 / 64, 1 / 16, 1 / 4, 1, 4, 16),
             stop_at_opt=True, cfg=None, inst=None, tag=""):
    global STOP_AT_OPT
    STOP_AT_OPT = stop_at_opt
    set_cfg(cfg)
    p = get_problem(family, n, seed, inst)
    budget = int(budget_mult * 2 ** p.n)
    inst_id = zlib.crc32(p.name.encode()) & 0x7FFFFFFF
    rng = np.random.default_rng([seed, p.n, arm_id(arm), shots, inst_id, 11])
    t0 = time.time()
    led, circ = run_arm(arm, p, budget, shots, rng)
    row = {"family": family, "inst": p.name, "n": p.n, "seed": seed, "arm": arm,
           "shots": shots if arm.startswith("Q-") else 1, "tag": tag,
           "budget": budget, "used": led.used, "final_ratio": ratio(p, led.best),
           "hit_samples": led.hit if led.hit is not None else np.nan,
           "hit_over_2n": (led.hit / 2 ** p.n) if led.hit is not None else np.nan,
           "n_opt": p.n_opt, "secs": time.time() - t0}
    for c in checkpoints:
        if c <= budget_mult:
            row[f"r@{c:g}"] = ratio(p, led.best_at(int(c * 2 ** p.n)))
    if circ is not None and circ[1] is not None:
        row.update(diagnostics(p, circ))
    return row
