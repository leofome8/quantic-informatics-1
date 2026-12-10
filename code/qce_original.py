"""Artigo 4 - rodada v4, etapa A: o codigo ORIGINAL do QCE (Fernandez, Bloot e Moret), sem nenhuma alteracao no
algoritmo, com dois estimadores:
  seed50 : o do notebook dos autores, Estimator(options={"seed": 50, "shots": 1024})
  fresh  : o mesmo Estimator com 1024 shots, mas com ruido de amostragem novo a cada chamada
           (semente = um gerador proprio por execucao, para ser reproduzivel)
Variantes: AF-QCE (portas RX, RY, RZ, sem prefixo) e APCD-QCE (porta RY, com o prefixo do notebook), como o
notebook descreve. Protocolo do notebook: 10.000 geracoes, populacao 4, tol = 1.0.

O codigo dos autores e baixado do GitHub no commit fixado (b4ebe68); nao e redistribuido aqui.

Uso (ambiente com qiskit 1.1.2):
    python qce_original.py --pasta C:\\artigo4\\v4 --processos 24
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import io
import json
import socket
import sys
import time
import urllib.request
import uuid
import zipfile
from multiprocessing import get_context

COMMIT = "b4ebe68"
REPO = "brunooziel/quantum-circuit-evolutionary-framework-applied-on-set-partitioning-problem"
REF = {"6.1": 102.0, "6.2": 33.0, "6.3": 66.0, "8.1": 150.0, "8.2": 60.0, "8.3": 52.0, "8.4": 20.0,
       "10.1": 71.0, "10.2": 20.0, "10.3": 105.0, "10.4": 85.0, "10.5": 145.0}
STUBS = {
    "qiskit_aer/__init__.py": "",
    "qiskit_aer/primitives.py": "class Estimator:\n    pass\n",
    "qiskit_aer/noise.py": "class NoiseModel:\n    pass\n\ndef depolarizing_error(*a, **k):\n    return None\n",
    "gurobipy/__init__.py": "class GRB:\n    MINIMIZE = 1\n    BINARY = 'B'\n\nclass Model:\n    pass\n",
    "seaborn/__init__.py": "",
    "matplotlib/__init__.py": "",
    "matplotlib/pyplot.py": "def __getattr__(name):\n    raise RuntimeError('plotting is disabled in this run')\n",
}
CAMPOS = ["inst", "variant", "mode", "run", "final", "ref", "success", "exact_E", "exact_success", "p_opt", "H_min", "gens", "len", "secs", "qiskit"]


def preparar(pasta):
    raiz = os.path.join(pasta, f"qce_repo_{COMMIT}")
    if not os.path.isdir(raiz):
        url = f"https://codeload.github.com/{REPO}/zip/{COMMIT}"
        print(f"baixando o codigo dos autores ({COMMIT}) ...")
        dados = urllib.request.urlopen(url, timeout=120).read()
        with zipfile.ZipFile(io.BytesIO(dados)) as z:
            topo = z.namelist()[0].split("/")[0]
            z.extractall(pasta)
        os.rename(os.path.join(pasta, topo), raiz)
    stub = os.path.join(pasta, "stub_qce")
    for rel, txt in STUBS.items():
        f = os.path.join(stub, rel)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "w") as fh:
            fh.write(txt)
    return raiz, stub


_QCE = {}


def _init(raiz, stub):
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, stub)
    sys.path.insert(0, os.path.join(raiz, "functions"))
    import qce  # noqa: F401  (codigo dos autores)
    import _utility  # noqa: F401
    _QCE["raiz"] = raiz


def _ansatz_apcd(n):
    """Copia literal da celula 3 do notebook experiment_qce.ipynb."""
    from qiskit import QuantumCircuit
    gamma, beta = 0, 0.5
    q = QuantumCircuit(n)
    for i in range(n):
        q.h(i)
        q.rz(2 * gamma, i)
    for i in range(n - 1):
        q.cx(i, i + 1)
        q.rz(2 * gamma, i + 1)
        q.cx(i, i + 1)
    for i in range(n):
        q.rx(2 * beta, i)
    return q


def job(a):
    inst, variant, mode, run = a
    import contextlib
    import random
    import numpy as np
    import qiskit
    import qce
    import _utility as U
    from qiskit.circuit.library import RXGate, RYGate, RZGate
    from qiskit.primitives import Estimator
    w, c, A = U.read_instance(os.path.join(_QCE["raiz"], "Instances_Benchmark", f"{inst}.txt"))
    H = U.build_hamiltonian((w, c, A))
    # como o notebook manda: AF descomenta a linha de RX, RY, RZ; APCD usa so RY e o prefixo
    qce.single_gates = [RXGate, RYGate, RZGate] if variant == "af" else [RYGate]
    cd = None if variant == "af" else _ansatz_apcd(H.num_qubits)
    a_, b_ = inst.split(".")
    vid = 0 if variant == "af" else 1
    np.random.seed(int(1e6 * vid + 1e4 * int(a_) + 100 * int(b_) + run) % (2 ** 31))
    random.seed(int(1e6 * vid + 1e4 * int(a_) + 100 * int(b_) + run))
    if mode == "seed50":
        est = Estimator(options={"seed": 50, "shots": 1024})
    else:
        est = Estimator(options={"shots": 1024, "seed": np.random.default_rng([run, vid, int(a_), int(b_), 2026])})
    t = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        vals, circs = qce.minimize(estimator=est, hamiltonian=H, cd_qaoa=cd, generations=10_000, population=4,
                                   ref_value=REF[inst], restart=False, plot=False, tol=1e-0)
    fin = float(vals[-1])
    # qualidade verdadeira do circuito final (fora do laco do algoritmo, nao altera a execucao)
    from qiskit.quantum_info import Statevector
    circ = cd.compose(circs[-1]) if cd is not None else circs[-1]
    pr = Statevector(circ).probabilities()
    diag = np.real(H.to_matrix(sparse=True).diagonal())
    hmin = float(diag.min())
    eE = float(pr @ diag)
    return dict(inst=inst, variant=variant, mode=mode, run=run, final=fin, ref=REF[inst], success=int(fin - REF[inst] <= 1.0),
                exact_E=eE, exact_success=int(eE - REF[inst] <= 1.0), p_opt=float(pr[diag <= hmin + 1e-9].sum()), H_min=hmin,
                gens=len(vals), len=len(circs[-1].data), secs=round(time.time() - t, 1), qiskit=qiskit.__version__)


def main():
    P = argparse.ArgumentParser()
    P.add_argument("--pasta", required=True)
    P.add_argument("--processos", type=int, default=os.cpu_count())
    P.add_argument("--execucoes", type=int, default=20)
    P.add_argument("--tamanhos", default="6,8,10")
    P.add_argument("--limite-horas", type=float, default=5.0)
    A = P.parse_args()
    os.makedirs(A.pasta, exist_ok=True)
    import qiskit
    if not qiskit.__version__.startswith("1.1."):
        sys.exit(f"Este passo precisa do qiskit 1.1.x (encontrado {qiskit.__version__}). Veja o LEIA-ME.")
    raiz, stub = preparar(A.pasta)
    out = os.path.join(A.pasta, "qce_original.csv")
    feito = set()
    if os.path.exists(out):
        for r in csv.DictReader(open(out)):
            feito.add((r["inst"], r["variant"], r["mode"], int(r["run"])))
    tam = A.tamanhos.split(",")
    insts = [k for k in REF if k.split(".")[0] in tam]
    jobs = [(i, v, m, r) for r in range(A.execucoes) for m in ("seed50", "fresh") for v in ("apcd", "af") for i in insts
            if (i, v, m, r) not in feito]
    print(f"[qce_original] ja feitas {len(feito)}, a rodar {len(jobs)} | limite {A.limite_horas} h")
    t0 = time.time()
    n = 0
    with get_context("spawn").Pool(A.processos, initializer=_init, initargs=(raiz, stub)) as pool:
        for row in pool.imap_unordered(job, jobs, chunksize=1):
            novo = not os.path.exists(out)
            with open(out, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=CAMPOS)
                if novo:
                    w.writeheader()
                w.writerow(row)
            n += 1
            el = time.time() - t0
            print(f"\r[qce_original] {n}/{len(jobs)}  decorrido {el / 3600:5.2f} h", end="", flush=True)
            if el > A.limite_horas * 3600:
                print(f"\n[qce_original] limite de {A.limite_horas} h atingido")
                break
    print(f"\n[qce_original] fim -> {out}")


if __name__ == "__main__":
    main()
