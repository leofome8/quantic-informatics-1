"""Artigo 4 - rodada v5 (resposta ao parecer da QIP), em paralelo no computador local.

Etapas, na ordem em que rodam (cada uma para de lancar celulas quando atinge o seu limite de horas):
  mecanismo  : QCE re-implementado nas 12 instancias de 6 a 10 qubits, 30 execucoes, AF e APCD, seis modos de
               avaliacao (exact, cvar, reeval, qiskit_seed50, sampled, gauss); guarda p(otimo) e E exato do circuito final
  ablacao    : orcamento fixo sem parar no otimo, N = 12, 14, 16 (Max-Cut, SK) e 12, 14 (set partitioning), 256 shots,
               cinco bracos novos (rampa p = 6, CMA a partir da rampa, evolucao so de angulos, evolucao + CMA)
  n18        : N = 18, orcamento 2^N, os dois bracos que isolam a arquitetura (evolucao so de angulos, CMA a partir da rampa)

Uso (dentro desta pasta):
    python rodar_v5.py --pasta C:\\artigo4\\v5 --processos 24
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import hashlib
import json
import socket
import sys
import time
import uuid
from multiprocessing import get_context

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import qas_core3 as Q  # noqa: E402
import qas_v5 as V  # noqa: E402

Q.load_sp_dir(os.path.join(AQUI, "instancias"))
CONGELADA = json.load(open(os.path.join(AQUI, "frozen_config.json")))
CFG = CONGELADA["cfg"]
assert hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest() == CONGELADA["sha256"], \
    "a configuracao congelada foi alterada"
EVO = json.load(open(os.path.join(AQUI, "evo_config.json")))
assert hashlib.sha256(json.dumps({"configs": EVO["configs"], "chosen": EVO["chosen"]}, sort_keys=True).encode()).hexdigest() \
    == EVO["sha256"], "evo_config.json foi alterado"

MODOS = ["exact", "cvar", "reeval", "qiskit_seed50", "sampled", "gauss"]
BRACOS = ["Q-FIX-RAMP-P6", "Q-FIX-CMA-RAMP", "Q-EVO-WARM-ANG", "Q-EVO-WARM+CMA", "Q-EVO-QAOA+CMA"]
TESTE = os.environ.get("ARTIGO4_TESTE") == "1"


def lista(s):
    return [x.strip() for x in str(s).split(",") if x.strip()]


def faixa(s):
    out = []
    for part in lista(s):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def cfg_braco(arm, fam):
    """Motor calibrado da v3: os bracos que partem da rampa usam a escolha de Q-EVO-WARM, o hibrido aleatorio a de Q-EVO-QAOA."""
    base = "Q-EVO-QAOA" if arm == "Q-EVO-QAOA+CMA" else "Q-EVO-WARM"
    c = json.loads(json.dumps(CFG))
    c.update(EVO["configs"][EVO["chosen"][base][fam]])
    return c


# ---------------------------------------------------------------- trabalhadores
def job_mec(a):
    inst, v, run, modo = a
    p = Q.get_problem("setpart", None, 0, inst)
    rng = np.random.default_rng([run, 0 if v == "af" else 1, int(inst.split(".")[0]), int(inst.split(".")[1]), 2025])
    t = time.time()
    r = V.qce_minimize_v5(p, rng, v, 1024, generations=10000, tol=1.0, fitness=modo)
    r.update(inst=inst, n=p.n, variant=v, run=run, mode=modo, secs=time.time() - t)
    return [r]


def job_fixo(a):
    fam, n, seed, inst, arm, bm, pontos, tag = a
    Q.set_cfg(cfg_braco(arm, fam))
    p = Q.get_problem(fam, n, seed, inst)
    budget = int(bm * 2 ** p.n)
    inst_id = Q.zlib.crc32(p.name.encode()) & 0x7FFFFFFF
    rng = np.random.default_rng([seed, p.n, Q.arm_id(arm), 256, inst_id, 11])
    rows = V.arm_fixed(arm, p, budget, 256, rng, [int(c * 2 ** p.n) for c in pontos])
    for r in rows:
        r.update(family=fam, inst=p.name, n=p.n, seed=seed, arm=arm, shots=256, tag=tag, bm=r["budget"] / 2 ** p.n)
    return rows


# ---------------------------------------------------------------- execucao
SESSAO = f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"


def executar(pasta, nome, func, jobs, chave, processos, limite_h):
    out = os.path.join(pasta, nome + ".csv")
    feito = set()
    if os.path.exists(out):
        d = pd.read_csv(out, dtype=str)
        feito = set(map(tuple, d[list(chave)].values.tolist()))
    todo = [j for j in jobs if tuple(str(x) for x in j[1]) not in feito]
    print(f"[{nome}] celulas {len(jobs)}, ja feitas {len(jobs) - len(todo)}, a rodar {len(todo)}, limite {limite_h} h")
    if not todo:
        return
    t0 = time.time()
    n = 0
    campos = None
    if os.path.exists(out):
        campos = list(pd.read_csv(out, nrows=0).columns)
    with get_context("spawn").Pool(processos) as pool:
        for rows in pool.imap_unordered(func, [j[0] for j in todo], chunksize=1):
            for r in rows:
                if campos is None:
                    campos = list(r)
                novo = not os.path.exists(out)
                with open(out, "a", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=campos, extrasaction="ignore")
                    if novo:
                        w.writeheader()
                    w.writerow(r)
            n += 1
            el = time.time() - t0
            print(f"\r[{nome}] {n}/{len(todo)}  decorrido {el / 3600:5.2f} h  falta ~{el / n * (len(todo) - n) / 3600:5.2f} h",
                  end="", flush=True)
            if el > limite_h * 3600:
                print(f"\n[{nome}] limite de {limite_h} h atingido; rodar de novo o mesmo comando continua de onde parou")
                pool.terminate()
                break
    print(f"\n[{nome}] fim da etapa em {(time.time() - t0) / 3600:.2f} h -> {out}")


def etapa_mecanismo(A):
    insts = sorted([k for k in Q.SP_TEXT if k.split(".")[0] in lista(A.tamanhos)],
                   key=lambda s: (int(s.split(".")[0]), int(s.split(".")[1])))
    runs = range(2 if TESTE else A.execucoes)
    if TESTE:
        insts = [i for i in insts if i.startswith("6.")][:1]
    J = [((i, v, r, m), (i, v, r, m)) for m in lista(A.modos) for i in insts for v in ("af", "apcd") for r in runs]
    ordem = lista(A.modos)
    J.sort(key=lambda j: (ordem.index(j[0][3]), -int(j[0][0].split(".")[0])))
    executar(A.pasta, "mecanismo", job_mec, J, ("inst", "variant", "run", "mode"), A.processos, A.limite_mecanismo)


def alvos(fam, n):
    if fam != "setpart":
        return [(n, None)]
    return [(None, k) for k in sorted(Q.SP_TEXT, key=lambda s: int(s.split(".")[1])) if k.split(".")[0] == str(n)]


def jobs_fixos(A, ns, fams, bracos, pontos_por_n, tag):
    J = []
    for fam in fams:
        sem = faixa(A.sementes_setpart if fam == "setpart" else A.sementes_conf)
        if TESTE:
            sem = sem[:1]
        for n in ns:
            if fam == "setpart" and n not in (12, 14):
                continue
            pts = pontos_por_n(n)
            for nn, inst in alvos(fam, n):
                if TESTE and inst is not None and not inst.endswith(".1"):
                    continue
                for s in sem:
                    for arm in bracos:
                        if "+CMA" in arm:   # the switch point depends on the total budget: one run per budget
                            for b in pts[-2:]:
                                J.append((fam, nn, s, inst, arm, b, [b], f"v5_{b:g}"))
                        else:
                            J.append((fam, nn, s, inst, arm, max(pts), pts, "v5"))
    out = []
    for j in J:
        fam, nn, s, inst, arm, bm, pts, tag2 = j
        nome = inst if fam == "setpart" else f"{fam}-n{nn}-s{s}"
        out.append((j, (fam, nome, s, arm, tag2)))
    custo = lambda j: j[0][5] * 4.0 ** ((j[0][1] or int(j[0][3].split(".")[0])) - 16)
    out.sort(key=lambda j: -custo(j))
    return out


def etapa_ablacao(A):
    ns = [int(x) for x in lista(A.ns_ablacao)]
    if TESTE:
        ns = [12]
    J = jobs_fixos(A, ns, ["maxcut3", "sk", "setpart"], lista(A.bracos),
                   lambda n: [1 / 16, 1 / 4, 1, 4] if not TESTE else [1 / 16, 1 / 4], "v5")
    executar(A.pasta, "ablacao", job_fixo, J, ("family", "inst", "seed", "arm", "tag"), A.processos, A.limite_ablacao)


def etapa_n18(A):
    J = jobs_fixos(A, [18], ["maxcut3", "sk"], lista(A.bracos_n18), lambda n: [1 / 16, 1 / 4, 1], "v5")
    if TESTE:
        return print("[n18] pulada no teste")
    executar(A.pasta, "n18", job_fixo, J, ("family", "inst", "seed", "arm", "tag"), A.processos, A.limite_n18)


def main():
    P = argparse.ArgumentParser(description="Artigo 4, rodada v5 (resposta ao parecer da QIP)")
    P.add_argument("--pasta", required=True)
    P.add_argument("--processos", type=int, default=os.cpu_count())
    P.add_argument("--etapas", default="mecanismo,ablacao,n18")
    P.add_argument("--tamanhos", default="6,8,10")
    P.add_argument("--execucoes", type=int, default=30)
    P.add_argument("--modos", default=",".join(MODOS))
    P.add_argument("--sementes-conf", default="25-49")
    P.add_argument("--sementes-setpart", default="25-34")
    P.add_argument("--ns-ablacao", default="12,14,16")
    P.add_argument("--bracos", default=",".join(BRACOS))
    P.add_argument("--bracos-n18", default="Q-EVO-WARM-ANG,Q-FIX-CMA-RAMP")
    P.add_argument("--limite-mecanismo", type=float, default=3.5)
    P.add_argument("--limite-ablacao", type=float, default=2.0)
    P.add_argument("--limite-n18", type=float, default=4.0)
    A = P.parse_args()
    os.makedirs(A.pasta, exist_ok=True)
    print(f"Artigo 4 v5 | configuracao {CONGELADA['sha256'][:16]} | motor {EVO['sha256'][:16]} | {A.processos} processos | pasta {A.pasta}")
    fun = {"mecanismo": etapa_mecanismo, "ablacao": etapa_ablacao, "n18": etapa_n18}
    for e in lista(A.etapas):
        fun[e](A)
    print("Fim. Compacte a pasta de resultados inteira e envie.")


if __name__ == "__main__":
    main()
