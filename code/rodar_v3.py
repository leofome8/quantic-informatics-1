"""Artigo 4 - rodada v3 (resposta ao parecer da QMI), em paralelo no computador local.

Etapas, na ordem em que rodam:
  calibracao_evo     M8  : 12 configuracoes do motor evolutivo para Q-EVO-QAOA, Q-EVO-WARM e Q-EVO-FREE,
                           mesmo protocolo da calibracao congelada (mesmas instancias, 64 shots, criterio mediana)
  confirmatoria_evo  M8  : os tres bracos Q-EVO de novo no conjunto confirmatorio, com a configuracao escolhida
  orcamento_fixo     M13 : orcamento fixo, SEM parar no otimo; guarda p(otimo) e razao de aproximacao do circuito final
  reproducao_tol     T10 : reproducao do QCE com a tolerancia padrao do codigo publicado (tol = 0,01)

Uso (dentro desta pasta):
    python rodar_v3.py --pasta C:\\artigo4\\v3 --processos 24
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

Q.load_sp_dir(os.path.join(AQUI, "instancias"))
CONGELADA = json.load(open(os.path.join(AQUI, "frozen_config.json")))
CFG = CONGELADA["cfg"]
assert hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest() == CONGELADA["sha256"], \
    "a configuracao congelada foi alterada"

CHAVE = ["family", "inst", "seed", "arm", "shots", "tag"]
CAMPOS = ["family", "inst", "n", "seed", "arm", "shots", "tag", "budget", "used", "final_ratio", "hit_samples",
          "hit_over_2n", "n_opt", "secs", "r@0.015625", "r@0.0625", "r@0.25", "r@1", "r@4", "r@16",
          "max_prob", "p_opt", "exp_ratio", "S_half", "n_2q", "n_params"]
SP_CONF = {"12", "14", "20"}
EVO = ["Q-EVO-QAOA", "Q-EVO-WARM", "Q-EVO-FREE"]
FAMS = ["maxcut3", "sk", "setpart"]


def faixa(s):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def lista(s):
    return [x.strip() for x in str(s).split(",") if x.strip()]


# ---------------------------------------------------------------- as 12 configuracoes do motor evolutivo
def configs_evo():
    """Configuracao 0 = a usada na v2. As outras 11 sorteadas, sem repeticao, de uma grade fixa com semente fixa,
    como na calibracao dos heuristicos classicos."""
    grade = [(mu, lam, al, tr, ms) for mu in (4, 8, 16) for lam in (4, 8, 16, 32) for al in (0.05, 0.1, 0.25, 0.5)
             for tr in (2, 3, 4) for ms in (0.5, 1.0, 2.0)]
    base = (8, 8, 0.1, 2, 1.0)
    grade.remove(base)
    r = np.random.default_rng(20261202)
    escolha = [base] + [grade[i] for i in r.choice(len(grade), 11, replace=False)]
    return [dict(mu=a, lam=b, alpha=c, tourn=d, mut_scale=e) for a, b, c, d, e in escolha]


def cfg_com(evo):
    c = json.loads(json.dumps(CFG))
    c.update(evo)
    return c


# ---------------------------------------------------------------- trabalhadores
def job_grade(a):
    fam, n, seed, arm, sh, bm, inst, cfg, tag, parar = a
    return Q.run_cell(fam, n, seed, arm, sh, bm, stop_at_opt=parar, cfg=cfg, inst=inst, tag=tag)


def job_qce(a):
    inst, v, run, fit, tol = a
    p = Q.get_problem("setpart", None, 0, inst)
    rng = np.random.default_rng([run, 0 if v == "af" else 1, int(inst.split(".")[0]), int(inst.split(".")[1]), 2025])
    t = time.time()
    tr, g = Q.qce_minimize(p, rng, v, 1024, generations=10000, tol=tol, fitness=fit)
    return dict(inst=inst, variant=v, run=run, fitness=fit, tol=tol, gens=len(tr), final=tr[-1], ref=-p.f_max,
                len=len(g), secs=time.time() - t)


# ---------------------------------------------------------------- trava e execucao
SESSAO = f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"


def pegar_trava(pasta, nome):
    trava = os.path.join(pasta, nome + ".lock")
    if os.path.exists(trava):
        idade = time.time() - os.path.getmtime(trava)
        dono = open(trava).read().strip()
        if idade < 900 and dono != SESSAO:
            sys.exit(f"\nOutra sessao ({dono}) gravou em '{nome}' ha {idade:.0f} s. Pare a outra sessao ou espere 15 minutos.")
    with open(trava, "w") as fh:
        fh.write(SESSAO)
    return trava


def executar(pasta, nome, func, jobs, campos, processos, limite_h=None):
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
                if limite_h and el > limite_h * 3600:
                    print(f"\n[{nome}] limite de {limite_h} h atingido: as celulas restantes ficam para outra rodada")
                    break
                resta = el / feitos * (len(jobs) - feitos)
                print(f"\r[{nome}] {feitos}/{len(jobs)}  decorrido {el / 3600:5.2f} h  falta ~{resta / 3600:5.2f} h", end="", flush=True)
    finally:
        try:
            os.remove(trava)
        except FileNotFoundError:
            pass
    print(f"\n[{nome}] concluida em {(time.time() - t0) / 3600:.2f} h -> {out}")


def ja_feitos(pasta, nome):
    out = os.path.join(pasta, nome + ".csv")
    if not os.path.exists(out):
        return set()
    d = pd.read_csv(out, dtype={"tag": str, "inst": str}).fillna({"tag": ""})
    return set(map(tuple, d[CHAVE].astype(str).values.tolist()))


def chave(j):
    fam, n, seed, arm, sh, bm, inst, cfg, tag, parar = j
    nome_inst = inst if fam == "setpart" else f"{fam}-n{n}-s{seed}"
    return (fam, nome_inst, str(seed), arm, str(sh if arm.startswith("Q-") else 1), tag)


def alvos(fam, n, conf=True):
    if fam != "setpart":
        return [(n, None)]
    if conf and str(n) not in SP_CONF:
        return []
    return [(None, k) for k in sorted(Q.SP_TEXT, key=lambda s: int(s.split(".")[1])) if k.split(".")[0] == str(n)]


TESTE = os.environ.get("ARTIGO4_TESTE") == "1"


def _no_teste(j):
    fam, n, seed, arm, sh, bm, inst, cfg, tag, parar = j
    tam = n if n is not None else int(inst.split(".")[0])
    return seed in (25, 100) and tam <= 12 and (inst is None or inst.split(".")[1] == "1") and sh == 64 if parar else \
        seed == 25 and tam <= 10 and (inst is None or inst.split(".")[1] == "1")


def rodar(A, nome, J, limite_h=None, prioridade=None):
    J = list({chave(j): j for j in J}.values())
    if TESTE:
        J = [j for j in J if _no_teste(j)]
    feito = ja_feitos(A.pasta, nome)
    todo = [j for j in J if chave(j) not in feito]
    print(f"[{nome}] celulas {len(J)}, ja feitas {len(J) - len(todo)}, a rodar {len(todo)}")
    custo = lambda j: j[5] * 4.0 ** ((j[1] or int(j[6].split(".")[0])) - 16)
    todo.sort(key=lambda j: ((prioridade(j) if prioridade else 0), -custo(j)))
    executar(A.pasta, nome, job_grade, todo, CAMPOS, A.processos, limite_h)


# ---------------------------------------------------------------- etapas
def etapa_calibracao(A):
    """Mesmo protocolo da calibracao congelada: maxcut3/sk N=12,14 sementes 100-109; setpart 8.x e 10.x sementes 100-102;
    64 shots; orcamento 16*2^N; parar no otimo; criterio mediana de amostras ate o otimo / 2^N."""
    J = []
    for k, evo in enumerate(configs_evo()):
        cfg = cfg_com(evo)
        for fam in FAMS:
            if fam == "setpart":
                cel = [(None, i, s) for n in (8, 10) for _, i in alvos(fam, n, conf=False) for s in range(100, 103)]
            else:
                cel = [(n, None, s) for n in (12, 14) for s in range(100, 110)]
            for n, inst, s in cel:
                for arm in EVO:
                    J.append((fam, n, s, arm, 64, 16, inst, cfg, f"evo{k}", True))
    rodar(A, "calibracao_evo", J)
    escolher(A)


def escolher(A):
    out = os.path.join(A.pasta, "calibracao_evo.csv")
    d = pd.read_csv(out, dtype={"tag": str, "inst": str}).drop_duplicates(CHAVE)
    d["t"] = d.hit_over_2n.astype(float).fillna(np.inf)
    cfgs = configs_evo()
    escolha, tabela = {}, []
    for (arm, fam), g in d.groupby(["arm", "family"]):
        res = []
        for k in range(len(cfgs)):
            t = g[g.tag == f"evo{k}"].t.values
            if len(t) == 0:
                continue
            fin = np.log2(np.where(np.isfinite(t), t, 64.0))
            res.append((float(np.median(t)), float(np.mean(fin)), k, len(t)))
        if len({r[3] for r in res}) != 1 or len(res) != len(cfgs):
            sys.exit(f"calibracao incompleta para {arm}/{fam}; rode a etapa de novo")
        res.sort()
        escolha.setdefault(arm, {})[fam] = res[0][2]
        for med, ml, k, nn in res:
            tabela.append(dict(arm=arm, family=fam, config=k, **cfgs[k], median=med, mean_log2=ml, runs=nn, chosen=k == res[0][2]))
    pd.DataFrame(tabela).to_csv(os.path.join(A.pasta, "calibracao_evo_resumo.csv"), index=False)
    corpo = {"configs": cfgs, "chosen": escolha, "base_sha256": CONGELADA["sha256"],
             "protocol": "12 configurations per arm (config 0 = v2 engine); maxcut3/sk N=12,14 seeds 100-109; setpart 8.x,10.x "
                         "seeds 100-102; 64 shots; budget 16*2^N; stop at optimum; criterion median samples-to-optimum/2^N, "
                         "ties broken by mean log2 (censored = 64)"}
    corpo["sha256"] = hashlib.sha256(json.dumps({"configs": cfgs, "chosen": escolha}, sort_keys=True).encode()).hexdigest()
    corpo["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(corpo, open(os.path.join(A.pasta, "evo_config.json"), "w"), indent=1)
    print(f"[calibracao_evo] escolha congelada em evo_config.json ({corpo['sha256'][:16]}): {escolha}")


def evo_cfg(A, arm, fam):
    f = os.path.join(A.pasta, "evo_config.json")
    if not os.path.exists(f):
        sys.exit("evo_config.json nao existe: rode antes a etapa calibracao_evo")
    E = json.load(open(f))
    assert hashlib.sha256(json.dumps({"configs": E["configs"], "chosen": E["chosen"]}, sort_keys=True).encode()).hexdigest() == E["sha256"], \
        "evo_config.json foi alterado"
    return cfg_com(E["configs"][E["chosen"][arm][fam]])


def etapa_confirmatoria_evo(A):
    """Os tres bracos Q-EVO com a configuracao calibrada, nas mesmas celulas da v2 (confirmatoria e N grande)."""
    J = []
    for fam in FAMS:
        sem = faixa(A.sementes_setpart if fam == "setpart" else A.sementes_conf)
        for arm in EVO:
            cfg = evo_cfg(A, arm, fam)
            for n in (10, 12, 14, 16):
                for nn, inst in alvos(fam, n):
                    for s in sem:
                        for sh in (64, 256):
                            J.append((fam, nn, s, arm, sh, 16, inst, cfg, "evo_tuned", True))
            for n in (18, 20):
                caro = arm == "Q-EVO-FREE"
                ss = sem[:(1 if fam == "setpart" else 5)] if caro else sem
                for nn, inst in alvos(fam, n):
                    for s in ss:
                        for sh in ((256,) if caro else (64, 256)):
                            J.append((fam, nn, s, arm, sh, 1 if caro else 4, inst, cfg, "evo_tuned", True))
    rodar(A, "confirmatoria_evo", J)


def etapa_orcamento_fixo(A):
    """Sem parar no otimo. Cada orcamento e uma rodada propria, mas com a mesma semente o fluxo aleatorio e o mesmo,
    entao a rodada de orcamento menor e o comeco exato da rodada maior."""
    J = []
    arms = lista(A.bracos_fixos)
    for fam in FAMS:
        sem = faixa(A.sementes_setpart if fam == "setpart" else A.sementes_conf)
        for n in [int(x) for x in lista(A.ns_fixos)]:
            bms = [float(eval(x)) for x in lista(A.orcamentos_fixos if n <= 16 else A.orcamentos_fixos_grandes)]
            for nn, inst in alvos(fam, n):
                for s in sem:
                    for arm in arms:
                        cfg = evo_cfg(A, arm, fam) if arm in EVO else CFG
                        for bm in bms:
                            J.append((fam, nn, s, arm, int(A.shots_fixos), bm, inst, cfg, f"fixo{bm:g}", False))
    def prioridade(j):
        n = j[1] or int(j[6].split(".")[0])
        if n >= 18:
            return 2
        return 1 if (n == 16 and j[5] > 1) else 0
    rodar(A, "orcamento_fixo", J, A.limite_horas_fixo, prioridade)


def etapa_reproducao_tol(A):
    out = os.path.join(A.pasta, "reproducao_qce_tol.csv")
    feito = set()
    if os.path.exists(out):
        for r in csv.DictReader(open(out)):
            feito.add((r["inst"], r["variant"], int(r["run"]), r["fitness"], float(r["tol"])))
    tam = lista(A.tamanhos_reproducao)
    insts = sorted([k for k in Q.SP_TEXT if k.split(".")[0] in tam], key=lambda s: (int(s.split(".")[0]), int(s.split(".")[1])))
    tol = float(A.tol_reproducao)
    jobs = [(i, v, r, f, tol) for f in lista(A.modos_reproducao) for i in insts for v in ["af", "apcd"]
            for r in range(A.execucoes_reproducao) if (i, v, r, f, tol) not in feito]
    modos = lista(A.modos_reproducao)
    jobs.sort(key=lambda j: (modos.index(j[3]), -int(j[0].split(".")[0])))
    print(f"[reproducao_qce_tol] ja feitas {len(feito)}, a rodar {len(jobs)}")
    executar(A.pasta, "reproducao_qce_tol", job_qce, jobs, None, A.processos, A.limite_horas_reproducao)


def main():
    P = argparse.ArgumentParser(description="Artigo 4, rodada v3 (resposta ao parecer)")
    P.add_argument("--pasta", required=True, help="pasta onde os CSVs da v3 serao gravados")
    P.add_argument("--processos", type=int, default=os.cpu_count())
    P.add_argument("--etapas", default="calibracao_evo,confirmatoria_evo,reproducao_tol,orcamento_fixo")
    P.add_argument("--sementes-conf", default="25-49")
    P.add_argument("--sementes-setpart", default="25-34")
    P.add_argument("--ns-fixos", default="10,12,14,16,18")
    P.add_argument("--bracos-fixos", default="Q-FIX-RAMP,Q-FIX-CMA,Q-EVO-QAOA,Q-EVO-WARM,Q-EVO-FREE,Q-QCE-AF,Q-QCE-APCD,Q-RAND-QAOA")
    P.add_argument("--orcamentos-fixos", default="1/16,1/4,1,4", help="orcamentos em unidades de 2^N, para N <= 16")
    P.add_argument("--orcamentos-fixos-grandes", default="1/16,1/4", help="orcamentos em unidades de 2^N, para N = 18 e 20")
    P.add_argument("--shots-fixos", default="256")
    P.add_argument("--tamanhos-reproducao", default="6,8,10")
    P.add_argument("--execucoes-reproducao", type=int, default=30)
    P.add_argument("--modos-reproducao", default="qiskit_seed50,sampled")
    P.add_argument("--tol-reproducao", default="0.01")
    P.add_argument("--limite-horas-reproducao", type=float, default=2.5, help="para de lancar celulas depois deste tempo")
    P.add_argument("--limite-horas-fixo", type=float, default=7.0, help="para de lancar celulas depois deste tempo")
    A = P.parse_args()
    os.makedirs(A.pasta, exist_ok=True)
    print(f"Artigo 4 v3 | configuracao base {CONGELADA['sha256'][:16]} | {A.processos} processos | pasta {A.pasta}")
    et = lista(A.etapas)
    fun = {"calibracao_evo": etapa_calibracao, "confirmatoria_evo": etapa_confirmatoria_evo,
           "reproducao_tol": etapa_reproducao_tol, "orcamento_fixo": etapa_orcamento_fixo}
    for e in et:
        fun[e](A)
    print("Fim. Compacte a pasta inteira (CSVs e evo_config.json) e envie.")


if __name__ == "__main__":
    main()
