"""Shows what qiskit.primitives.Estimator (the V1 primitive of Qiskit 1.x) returns when it is created as in the
notebook of Fernandez, Bloot and Moret: Estimator(options={"seed": 50, "shots": 1024}).
Every call on the same circuit returns the same number, E + z0 * SE with z0 = 0.4864, the first standard-normal
draw of seed 50. Without the seed, each call draws fresh noise.
Requires qiskit >= 1.0, < 2.0 (the class was removed in Qiskit 2.0). Run: python code/check_seeded_estimator.py"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import Estimator
from qiskit.quantum_info import SparsePauliOp, Statevector

n = 6
rng = np.random.default_rng(1)
terms = [("Z" * 0 + "I" * i + "ZZ" + "I" * (n - i - 2), float(rng.integers(1, 9))) for i in range(n - 1)]
terms += [("I" * i + "Z" + "I" * (n - i - 1), float(rng.integers(-5, 6))) for i in range(n)]
H = SparsePauliOp.from_list(terms)
M = H.to_matrix()
z0 = np.random.default_rng(50).normal()
print(f"z0 of seed 50 = {z0:.4f}")
seeded = Estimator(options={"seed": 50, "shots": 1024})
fresh = Estimator(options={"shots": 1024})
for k in range(5):
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(float(rng.uniform(0, np.pi)), q)
    for _ in range(k):
        a, b = rng.choice(n, 2, replace=False)
        qc.rxx(float(rng.uniform(0, 2 * np.pi)), int(a), int(b))
    sv = Statevector(qc).data
    E = float(np.real(sv.conj() @ M @ sv))
    se = float(np.sqrt(max(np.real(sv.conj() @ M @ M @ sv) - E * E, 0.0) / 1024))
    s = [seeded.run(qc, H).result().values[0] for _ in range(3)]
    f = [fresh.run(qc, H).result().values[0] for _ in range(3)]
    print(f"circuit {k}: exact E {E:9.4f}  SE {se:7.4f}  seeded calls {np.round(s, 4)}  (value-E)/SE {(s[0] - E) / se:7.4f}"
          f"  unseeded calls {np.round(f, 4)}")
