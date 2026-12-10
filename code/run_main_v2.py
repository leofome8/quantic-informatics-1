"""Artigo 4 - rodada v2 no computador local (Windows, Linux ou Mac), em paralelo.

Faz as mesmas quatro etapas do notebook artigo4_v2_confirmatoria.ipynb, com os mesmos
CSVs, as mesmas chaves e a mesma configuracao congelada. Retoma de onde o Colab parou:
basta que a pasta de saida contenha os CSVs ja gravados.

Uso basico (dentro desta pasta):
    python rodar_artigo4.py --pasta "G:\\Meu Drive\\qas_audit_v2" --processos 24
"""
import os

# um processo por nucleo; sem isso cada processo abre varias threads de BLAS e os 24 nucleos brigam entre si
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
import qas_core2 as Q  # noqa: E402

Q.load_sp_dir(os.path.join(AQUI, "instancias"))
CONGELADA = json.load(open(os.path.join(AQUI, "frozen_config.json")))
CFG = CONGELADA["cfg"]
assert hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest() == CONGELADA["sha256"], \
    "a configuracao congelada foi alterada"

CHAVE = ["family", "inst", "seed", "arm", "shots", "tag"]
CAMPOS = ["family", "inst", "n", "seed", "arm", "shots", "tag", "budget", "used", "final_ratio", "hit_samples",
          "hit_over_2n", "n_opt", "secs", "r@0.015625", "r@0.0625", "r@0.25", "r@1", "r@4", "r@16",
          "max_prob", "p_opt", "exp_ratio", "S_half", "n_2q", "n_params"]
SP_CONF = {"12", "14", "20"}  # 6.x, 8.x e 10.x foram usadas na calibracao
PARAR_NO_OTIMO = True


def faixa(s):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def lista(s):
    return [x.strip() for x in str(s).split(",") if x.strip()]


# ---------------------------------------------------------------- trabalhadores (nivel de modulo: exigencia do Windows)

def job_grade(a):
    fam, n, seed, arm, sh, bm, inst, cfg, tag = a
    return Q.run_cell(fam, n, seed, arm, sh, bm, stop_at_opt=PARAR_NO_OTIMO, cfg=cfg, inst=inst, tag=tag)


def job_qce(a):
    inst, v, run, fit = a
    p = Q.get_problem("setpart", None, 0, inst)
    rng = np.random.default_rng([run, 0 if v == "af" else 1, int(inst.split(".")[0]), int(inst.split(".")[1]), 2025])
    t = time.time()
    tr, g = Q.qce_minimize(p, rng, v, 1024, generations=10000, tol=1.0, fitness=fit)
    return dict(inst=inst, variant=v, run=run, fitness=fit, gens=len(tr), final=tr[-1], ref=-p.f_max,
                len=len(g), secs=time.time() - t)


# ---------------------------------------------------------------- trava e execucao

SESSAO = f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"


def pegar_trava(pasta, nome):
    trava = os.path.join(pasta, nome + ".lock")
    if os.path.exists(trava):
        idade = time.time() - os.path.getmtime(trava)
        dono = open(trava).read().strip()
        if idade < 900 and dono != SESSAO:
            sys.exit(f"\nOutra sessao ({dono}) gravou em '{nome}' ha {idade:.0f} s. Pare a outra sessao (por exemplo o Colab) "
                     f"ou espere 15 minutos. Nada foi executado, para nao duplicar linhas.")
    with open(trava, "w") as fh:
        fh.write(SESSAO)
    return trava


def executar(pasta, nome, func, jobs, campos, processos):
    if not jobs:
        print(f"[{nome}] nada a rodar")
        return
    trava = pegar_trava(pasta, nome)
    out = os.path.join(pasta, nome + ".csv")
    t0 = time.time()
    feitos = 0
    try:
        with get_context("spawn").Pool(processos) as pool:
            for row in pool.imap_unordered(func, jobs, chunksize=1):
                novo = not os.path.exists(out)
                with open(out, "a", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=campos or list(row), extrasaction="ignore")
                    if novo:
                        w.writeheader()
                    w.writerow(row)
                with open(trava, "w") as fh:
                    fh.write(SESSAO)
                feitos += 1
                el = time.time() - t0
                resta = el / feitos * (len(jobs) - feitos)
                print(f"\r[{nome}] {feitos}/{len(jobs)}  decorrido {el / 3600:5.2f} h  falta ~{resta / 3600:5.2f} h", end="", flush=True)
    finally:
        try:
            os.remove(trava)
        except FileNotFoundError:
            pass
    print(f"\n[{nome}] concluida em {(time.time() - t0) / 3600:.2f} h -> {out}")


def ja_feitos_grade(pasta, nome):
    out = os.path.join(pasta, nome + ".csv")
    if not os.path.exists(out):
        return set()
    d = pd.read_csv(out, dtype={"tag": str, "inst": str}).fillna({"tag": ""})
    return set(map(tuple, d[CHAVE].astype(str).values.tolist()))


def chave(j):
    fam, n, seed, arm, sh, bm, inst, cfg, tag = j
    nome_inst = inst if fam == "setpart" else f"{fam}-n{n}-s{seed}"
    return (fam, nome_inst, str(seed), arm, str(sh if arm.startswith("Q-") else 1), tag)


def jobs_grade(fam, ns_, seeds, arms, shots_, bm, cfg=None, tag=""):
    cfg = CFG if cfg is None else cfg
    out = []
    for n in ns_:
        if fam == "setpart":
            if str(n) not in SP_CONF:
                continue
            alvos = [(None, k) for k in sorted(Q.SP_TEXT) if k.split(".")[0] == str(n)]
        else:
            alvos = [(n, None)]
        for nn, inst in alvos:
            for s in seeds:
                for a in arms:
                    for sh in (shots_ if a.startswith("Q-") else [1]):
                        out.append((fam, nn, s, a, sh, bm, inst, cfg, tag))
    return out


# ---------------------------------------------------------------- etapas

def etapa_reproducao(A):
    out = os.path.join(A.pasta, "reproducao_qce.csv")
    feito = set()
    if os.path.exists(out):
        for r in csv.DictReader(open(out)):
            feito.add((r["inst"], r["variant"], int(r["run"]), r["fitness"]))
    tam = lista(A.tamanhos_reproducao)
    insts = sorted([k for k in Q.SP_TEXT if k.split(".")[0] in tam], key=lambda s: (int(s.split(".")[0]), int(s.split(".")[1])))
    jobs = [(i, v, r, f) for f in lista(A.modos_reproducao) for i in insts for v in ["af", "apcd"]
            for r in range(A.execucoes_reproducao) if (i, v, r, f) not in feito]
    jobs.sort(key=lambda j: -int(j[0].split(".")[0]))  # as mais caras primeiro, para equilibrar os nucleos
    print(f"[reproducao_qce] ja feitas {len(feito)}, a rodar {len(jobs)}")
    executar(A.pasta, "reproducao_qce", job_qce, jobs, None, A.processos)


def etapa_confirmatoria(A):
    J = []
    for fam in lista(A.familias):
        sem = faixa(A.sementes_setpart if fam == "setpart" else A.sementes_conf)
        J += jobs_grade(fam, [int(x) for x in lista(A.ns_conf)], sem, Q.ARMS, [int(x) for x in lista(A.shots)], A.orcamento)
    feito = ja_feitos_grade(A.pasta, "confirmatoria")
    todo = [j for j in J if chave(j) not in feito]
    print(f"[confirmatoria] celulas {len(J)}, ja feitas {len(J) - len(todo)}, a rodar {len(todo)}")
    todo.sort(key=lambda j: -(j[1] or int(j[6].split(".")[0])))
    executar(A.pasta, "confirmatoria", job_grade, todo, CAMPOS, A.processos)


def etapa_grande(A):
    J = []
    ng = [int(x) for x in lista(A.ns_grande)]
    for fam in lista(A.familias):
        sem = faixa(A.sementes_setpart if fam == "setpart" else A.sementes_conf)
        J += jobs_grade(fam, ng, sem, lista(A.bracos_grande), [int(x) for x in lista(A.shots)], A.orcamento_grande)
        k = A.sementes_setpart_grande_caros if fam == "setpart" else A.sementes_grande_caros
        J += jobs_grade(fam, ng, sem[:k], lista(A.bracos_grande_caros), [int(x) for x in lista(A.shots_grande_caros)],
                        A.orcamento_grande_caros)
    feito = ja_feitos_grade(A.pasta, "n_grande")
    todo = [j for j in J if chave(j) not in feito]
    print(f"[n_grande] celulas {len(J)}, ja feitas {len(J) - len(todo)}, a rodar {len(todo)}")
    todo.sort(key=lambda j: -(j[1] or int(j[6].split(".")[0])))
    executar(A.pasta, "n_grande", job_grade, todo, CAMPOS, A.processos)


def etapa_ablacao(A):
    J = []
    sem = faixa(A.sementes_ablacao)
    alfas = [float(x) for x in lista(A.ablacao_alfa)]
    fams = lista(A.familias)
    for mu in [int(x) for x in lista(A.ablacao_mu)]:
        for lam in [int(x) for x in lista(A.ablacao_lambda)]:
            for al in alfas:
                cfg = dict(CFG)
                cfg.update({"mu": mu, "lam": lam, "alpha": al})
                tag = f"mu={mu};lam={lam};alpha={al}"
                arms = ["Q-EVO-QAOA", "Q-EVO-WARM", "Q-EVO-FREE"] + (["C-EVO"] if al == alfas[0] else [])
                for fam in fams:
                    if fam == "setpart":
                        for k in sorted(Q.SP_TEXT):
                            if k.split(".")[0] == "10":
                                for s in sem[:3]:
                                    for a in arms:
                                        J.append((fam, None, s, a, 64 if a.startswith("Q-") else 1, A.orcamento, k, cfg,
                                                  tag if a.startswith("Q-") else f"mu={mu};lam={lam}"))
                    else:
                        J += [(f, n_, s, a, sh, bm, i, c, (t if a.startswith("Q-") else f"mu={mu};lam={lam}"))
                              for (f, n_, s, a, sh, bm, i, c, t) in jobs_grade(fam, [12, 14], sem, arms, [64], A.orcamento, cfg, tag)]
    for fam in fams:
        if fam == "setpart":
            J += [(fam, None, s, "Q-FIX-RAMP", 64, A.orcamento, k, CFG, "ref") for k in sorted(Q.SP_TEXT)
                  if k.split(".")[0] == "10" for s in sem[:3]]
        else:
            J += jobs_grade(fam, [12, 14], sem, ["Q-FIX-RAMP"], [64], A.orcamento, CFG, "ref")
    J = list({(j[0], j[1], j[2], j[3], j[4], j[6], j[8]): j for j in J}.values())
    feito = ja_feitos_grade(A.pasta, "ablacao")
    todo = [j for j in J if chave(j) not in feito]
    print(f"[ablacao] celulas {len(J)}, ja feitas {len(J) - len(todo)}, a rodar {len(todo)}")
    executar(A.pasta, "ablacao", job_grade, todo, CAMPOS, A.processos)


def checar_reproducao(A):
    """Compara as execucoes da etapa 1 com a rodada de referencia feita antes de congelar a configuracao."""
    out = os.path.join(A.pasta, "reproducao_qce.csv")
    if not os.path.exists(out):
        return
    a = pd.read_csv(out, dtype={"inst": str}).drop_duplicates(["inst", "variant", "run", "fitness"])
    b = pd.read_csv(os.path.join(AQUI, "repro_referencia.csv"), dtype={"inst": str}).drop_duplicates(["inst", "variant", "run", "fitness"])
    m = a.merge(b, on=["inst", "variant", "run", "fitness"], suffixes=("", "_ref"))
    iguais = int((np.isclose(m.final, m.final_ref) & (m.gens == m.gens_ref)).sum())
    print(f"[verificacao] {iguais} de {len(m)} execucoes identicas a rodada de referencia")


def main():
    P = argparse.ArgumentParser(description="Artigo 4, rodada v2 em paralelo no computador local")
    P.add_argument("--pasta", required=True, help="pasta dos CSVs (a mesma do Drive, para continuar o Colab)")
    P.add_argument("--processos", type=int, default=os.cpu_count())
    P.add_argument("--etapas", default="reproducao,confirmatoria,grande,ablacao")
    P.add_argument("--tamanhos-reproducao", default="6,8,10,12,14")
    P.add_argument("--execucoes-reproducao", type=int, default=30)
    P.add_argument("--modos-reproducao", default="qiskit_seed50,sampled")
    P.add_argument("--familias", default="maxcut3,sk,setpart")
    P.add_argument("--ns-conf", default="10,12,14,16")
    P.add_argument("--sementes-conf", default="25-49")
    P.add_argument("--sementes-setpart", default="25-34")
    P.add_argument("--shots", default="64,256")
    P.add_argument("--orcamento", type=float, default=16)
    P.add_argument("--ns-grande", default="18,20")
    P.add_argument("--bracos-grande", default="Q-FIX-RAMP,Q-FIX-CMA,Q-EVO-QAOA,Q-EVO-WARM,C-EVO,C-GA,C-SA,C-TABU,C-UNIF")
    P.add_argument("--orcamento-grande", type=float, default=4)
    P.add_argument("--bracos-grande-caros", default="Q-EVO-FREE,Q-QCE-AF,Q-QCE-APCD,Q-RAND-QAOA,Q-RAND-FREE")
    P.add_argument("--sementes-grande-caros", type=int, default=5)
    P.add_argument("--sementes-setpart-grande-caros", type=int, default=1)
    P.add_argument("--shots-grande-caros", default="256")
    P.add_argument("--orcamento-grande-caros", type=float, default=1)
    P.add_argument("--ablacao-mu", default="4,8,16")
    P.add_argument("--ablacao-lambda", default="4,8,16")
    P.add_argument("--ablacao-alfa", default="0.05,0.1,0.25")
    P.add_argument("--sementes-ablacao", default="200-209")
    A = P.parse_args()
    os.makedirs(A.pasta, exist_ok=True)
    print(f"Artigo 4 v2 | configuracao {CONGELADA['sha256'][:16]} | {A.processos} processos | pasta {A.pasta}")
    etapas = lista(A.etapas)
    if "reproducao" in etapas:
        etapa_reproducao(A)
        checar_reproducao(A)
    if "confirmatoria" in etapas:
        etapa_confirmatoria(A)
    if "grande" in etapas:
        etapa_grande(A)
    if "ablacao" in etapas:
        etapa_ablacao(A)
    print("Fim. Para as tabelas e figuras, abra o notebook no Colab com as quatro etapas desmarcadas e rode tudo.")


if __name__ == "__main__":
    main()
