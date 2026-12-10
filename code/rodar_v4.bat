@echo off
REM Artigo 4 - rodada v4 (ate ~10 h). Rode a partir da pasta artigo4_v4.
REM Etapa A: codigo original do QCE (ambiente qce, qiskit 1.1.2), teto de 5 h
call conda activate qce
python qce_original.py --pasta C:\artigo4\v4 --processos 24 --limite-horas 5
REM Etapa B: orcamento fixo em N = 18 e 20 para rampa, CMA-ES e evolucao a partir da rampa (ambiente base), teto total de 5 h
call conda activate base
pushd %USERPROFILE%\Downloads\artigo4_v3
python rodar_v3.py --pasta C:\artigo4\v3 --processos 24 --etapas orcamento_fixo --ns-fixos 18 --bracos-fixos Q-FIX-RAMP,Q-FIX-CMA,Q-EVO-WARM --orcamentos-fixos-grandes 1 --limite-horas-fixo 1.5
python rodar_v3.py --pasta C:\artigo4\v3 --processos 24 --etapas orcamento_fixo --ns-fixos 18 --bracos-fixos Q-FIX-RAMP,Q-FIX-CMA,Q-EVO-WARM --orcamentos-fixos-grandes 4 --limite-horas-fixo 2
python rodar_v3.py --pasta C:\artigo4\v3 --processos 24 --etapas orcamento_fixo --ns-fixos 20 --bracos-fixos Q-FIX-RAMP,Q-FIX-CMA,Q-EVO-WARM --orcamentos-fixos-grandes 1/16,1/4 --limite-horas-fixo 1.5
popd
echo Fim. Compacte C:\artigo4\v4 e o arquivo C:\artigo4\v3\orcamento_fixo.csv e envie.
