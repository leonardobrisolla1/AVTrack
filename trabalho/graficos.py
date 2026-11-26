# Monta a tabela de resultados e o gráfico precisão x FPS do E2
#
# Uso: python trabalho/graficos.py
#   gera resultados/tabela.csv e resultados/e2_precisao_fps.png

import json
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

PASTA_RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'resultados')

VARIANTES = ['baseline', 'e1_gate_desligado', 'e2_beta_0.55', 'e2_beta_0.6', 'e2_beta_0.7',
             'e2_beta_0.8', 'e2_beta_0.9', 'e3_fixo', 'e4_vit', 'e4_eva']

# junta métricas (avaliar.py) com FPS e parâmetros (medir_fps.py)
linhas = []
for nome in VARIANTES:
    caminho = os.path.join(PASTA_RES, nome + '.json')
    if not os.path.exists(caminho):
        continue
    r = json.load(open(caminho))
    linha = {'variante': nome, 'beta': r['beta'], 'precisao': round(r['precisao'], 1),
             'sucesso': round(r['sucesso'], 1), 'blocos_ativos': round(r['blocos_ativos'], 2)}
    caminho_fps = os.path.join(PASTA_RES, f'fps_{nome}.json')
    if os.path.exists(caminho_fps):
        f = json.load(open(caminho_fps))
        linha['fps'] = round(f['fps'], 1)
        linha['parametros_M'] = round(f['parametros_M'], 2)
    linhas.append(linha)

tabela = pd.DataFrame(linhas)
tabela.to_csv(os.path.join(PASTA_RES, 'tabela.csv'), index=False)
print(tabela.to_string(index=False))

# gráfico do E2: cada ponto é um valor de beta (precisa do FPS medido pelo medir_fps.py)
if 'fps' not in tabela:
    sys.exit('rode o medir_fps.py antes de gerar o gráfico')
e2 = tabela[tabela['variante'].str.startswith(('baseline', 'e2_'))].sort_values('beta')
plt.figure(figsize=(3.4, 2.4))
plt.plot(e2['fps'], e2['precisao'], '-o', color='#257de0')
for _, ponto in e2.iterrows():
    plt.annotate(f'β={ponto["beta"]}', (ponto['fps'], ponto['precisao']),
                 textcoords='offset points', xytext=(4, 4), fontsize=7)
plt.xlabel('FPS (GPU)')
plt.ylabel('Precisão (%)')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RES, 'e2_precisao_fps.png'), dpi=300)
print('\ngráfico salvo em resultados/e2_precisao_fps.png')
