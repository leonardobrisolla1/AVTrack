# Gera a tabela e os gráficos a partir dos JSONs em resultados/

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PASTA_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PASTA_REPO, 'trabalho'))
from metricas import centro, iou

PASTA_RES = os.path.join(PASTA_REPO, 'resultados')
PASTA_ANNO = os.path.join(PASTA_REPO, 'data', 'uav123_10fps_path', 'anno', 'UAV123_10fps')

VARIANTES = ['baseline', 'e1_gate_desligado', 'e2_beta_0.55', 'e2_beta_0.6', 'e2_beta_0.7',
             'e3_fixo', 'e4_vit', 'e4_eva']
ROTULOS = {'baseline': 'Baseline (DeiT)', 'e1_gate_desligado': 'E1 gate desligado',
           'e2_beta_0.55': 'E2 β=0,55', 'e2_beta_0.6': 'E2 β=0,6', 'e2_beta_0.7': 'E2 β=0,7',
           'e3_fixo': 'E3 corte fixo', 'e4_vit': 'E4 ViT', 'e4_eva': 'E4 EVA'}
ARTIGO = {'precisao': 83.2, 'sucesso': 65.8}  # AVTrack-DeiT na UAV123@10fps

# atributos da UAV123, na ordem dos arquivos anno/UAV123_10fps/att/*.txt
ATRIBUTOS = ['Mudança de escala', 'Mudança de proporção', 'Baixa resolução', 'Movimento rápido',
             'Oclusão total', 'Oclusão parcial', 'Fora de vista', 'Fundo confuso',
             'Mudança de iluminação', 'Mudança de ponto de vista', 'Movimento da câmera', 'Objeto similar']

AZUL, LARANJA, VERDE_AGUA, AMARELO, MAGENTA, VERDE = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17'
CINZA, TEXTO = '#9c9c9c', '#191919'

plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': CINZA, 'axes.grid': True, 'grid.alpha': 0.3,
                     'legend.frameon': False, 'savefig.dpi': 300})


def salvar(nome):
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_RES, nome), bbox_inches='tight')
    plt.close()
    print('salvo', 'resultados/' + nome)


# ---------- leitura ----------

res = {}
for nome in VARIANTES:
    caminho = os.path.join(PASTA_RES, nome + '.json')
    if os.path.exists(caminho):
        res[nome] = json.load(open(caminho))
    caminho_fps = os.path.join(PASTA_RES, f'fps_{nome}.json')
    if nome in res and os.path.exists(caminho_fps):
        res[nome].update(json.load(open(caminho_fps)))

if 'baseline' not in res:
    sys.exit('resultados/baseline.json não encontrado')

# ---------- tabela ----------

linhas = []
for nome, r in res.items():
    linhas.append({'variante': nome, 'beta': r['beta'], 'precisao': round(r['precisao'], 1),
                   'sucesso': round(r['sucesso'], 1), 'blocos_ativos': round(r['blocos_ativos'], 2),
                   'fps': round(r['fps'], 1) if 'fps' in r else None,
                   'parametros_M': round(r['parametros_M'], 2) if 'parametros_M' in r else None})
tabela = pd.DataFrame(linhas)
tabela.to_csv(os.path.join(PASTA_RES, 'tabela.csv'), index=False)
print(tabela.to_string(index=False), '\n')

# ---------- 1. precisão e sucesso de todas as variantes ----------

nomes = list(res)
y = np.arange(len(nomes))
plt.figure(figsize=(3.5, 2.8))
plt.barh(y - 0.2, [res[n]['precisao'] for n in nomes], 0.38, color=AZUL, label='Precisão')
plt.barh(y + 0.2, [res[n]['sucesso'] for n in nomes], 0.38, color=LARANJA, label='Sucesso (AUC)')
for i, n in enumerate(nomes):
    plt.text(res[n]['precisao'] + 0.5, i - 0.2, f"{res[n]['precisao']:.1f}", va='center', fontsize=6)
    plt.text(res[n]['sucesso'] + 0.5, i + 0.2, f"{res[n]['sucesso']:.1f}", va='center', fontsize=6)
plt.axvline(ARTIGO['precisao'], color=AZUL, ls='--', lw=0.8)
plt.axvline(ARTIGO['sucesso'], color=LARANJA, ls='--', lw=0.8)
plt.yticks(y, [ROTULOS[n] for n in nomes])
plt.gca().invert_yaxis()
plt.xlim(min(res[n]['sucesso'] for n in nomes) - 8, 92)
plt.xlabel('% (tracejado: valores do artigo)')
plt.legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=2)
salvar('precisao_sucesso.png')

# ---------- 2. precisão x custo ----------

# blocos por frame: só as variantes do gate (E3 e E4 ficam todas em ~9 blocos)
gate = sorted([n for n in res if n in ('baseline', 'e1_gate_desligado') or n.startswith('e2_')],
              key=lambda n: res[n]['blocos_ativos'])
fig, eixos = plt.subplots(1, 2 if 'fps' in res['baseline'] else 1, figsize=(7, 2.6), squeeze=False)
eixo = eixos[0][0]
eixo.plot([res[n]['blocos_ativos'] for n in gate], [res[n]['precisao'] for n in gate], '-o', color=AZUL,
          ms=5, lw=1.5, markeredgecolor='white')
for n in gate:
    eixo.annotate(ROTULOS[n], (res[n]['blocos_ativos'], res[n]['precisao']), textcoords='offset points',
                  xytext=(-4, 5), ha='right', fontsize=6)
eixo.set(xlabel='Blocos rodados por frame (de 12)', ylabel='Precisão (%)', xlim=(5, 12.5))

# FPS medido de todas as variantes
if 'fps' in res['baseline']:
    eixo = eixos[0][1]
    for n in res:
        eixo.scatter(res[n]['fps'], res[n]['precisao'], s=22, color=AZUL, edgecolor='white', lw=1)
        eixo.annotate(ROTULOS[n], (res[n]['fps'], res[n]['precisao']), textcoords='offset points',
                      xytext=(4, 3), fontsize=6)
    eixo.set(xlabel='FPS (GPU T4)', ylabel='Precisão (%)')
salvar('precisao_custo.png')

# ---------- 3. quais blocos rodam ----------

def uso_por_bloco(r):
    frames = [b for v in r['videos'].values() for b in v['blocos_rodados']]
    uso = np.zeros(12)
    for blocos in frames:
        uso[blocos] += 1
    return uso / len(frames) * 100

comparar = [(n, c) for n, c in [('baseline', AZUL), ('e2_beta_0.55', LARANJA), ('e2_beta_0.7', VERDE_AGUA)] if n in res]
largura = 0.8 / len(comparar)
plt.figure(figsize=(3.5, 2.2))
for k, (n, cor) in enumerate(comparar):
    plt.bar(np.arange(12) + (k - (len(comparar) - 1) / 2) * largura, uso_por_bloco(res[n]),
            largura * 0.9, color=cor, label=ROTULOS[n])
plt.xticks(range(12))
plt.xlabel('Bloco do ViT')
plt.ylabel('% dos frames em que rodou')
plt.legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=3)
salvar('uso_blocos.png')

# ---------- 4. distribuição de blocos rodados por frame ----------

plt.figure(figsize=(3.5, 2.2))
for n, cor in comparar:
    qtd = [len(b) for v in res[n]['videos'].values() for b in v['blocos_rodados']]
    contagem = np.bincount(qtd, minlength=13) / len(qtd) * 100
    plt.plot(range(13), contagem, '-o', color=cor, ms=3, lw=1.5, label=ROTULOS[n])
plt.xticks(range(13))
plt.xlabel('Blocos rodados no frame')
plt.ylabel('% dos frames')
plt.legend()
salvar('distribuicao_blocos.png')

# ---------- 5. diferença por vídeo em relação ao baseline ----------

outros = [n for n in ['e3_fixo', 'e2_beta_0.55'] if n in res]
fig, eixos = plt.subplots(1, len(outros), figsize=(7, 2.2), squeeze=False)
for eixo, n in zip(eixos[0], outros):
    delta = np.sort([res[n]['videos'][v]['sucesso'] - res['baseline']['videos'][v]['sucesso']
                     for v in res['baseline']['videos']])
    eixo.bar(range(len(delta)), delta, 1.0, color=np.where(delta >= 0, AZUL, LARANJA))
    eixo.axhline(0, color=TEXTO, lw=0.6)
    eixo.set_title(f'{ROTULOS[n]} − baseline (média {delta.mean():+.1f})', fontsize=7)
    eixo.set_xlabel('Vídeos (ordenados)')
    eixo.set_ylabel('Δ sucesso')
    eixo.set_xticks([])
salvar('diferenca_por_video.png')

# ---------- 6 e 7. curvas e atributos (precisam das anotações da UAV123) ----------

if not os.path.isdir(PASTA_ANNO):
    sys.exit(f'anotações não encontradas em {PASTA_ANNO}: pulando curvas e atributos')

gt = {v: np.loadtxt(os.path.join(PASTA_ANNO, v + '.txt'), delimiter=',') for v in res['baseline']['videos']}

limiares_erro = np.arange(0, 51)
limiares_iou = np.linspace(0, 1, 21)


def curvas(r):
    prec, suc = [], []
    for v, dados in r['videos'].items():
        pred, g = np.array(dados['caixas'], dtype=float), gt[v]
        valido = (g[:, 2] > 0) & (g[:, 3] > 0) & ~np.isnan(g).any(axis=1)
        erro = np.linalg.norm(centro(pred) - centro(g), axis=1)[valido]
        ious = iou(pred, g)[valido]
        prec.append([np.mean(erro <= t) * 100 for t in limiares_erro])
        suc.append([np.mean(ious > t) * 100 for t in limiares_iou])
    return np.mean(prec, axis=0), np.mean(suc, axis=0)


series = [(n, c) for n, c in [('baseline', AZUL), ('e1_gate_desligado', LARANJA), ('e3_fixo', VERDE_AGUA),
                              ('e2_beta_0.55', AMARELO), ('e4_vit', MAGENTA), ('e4_eva', VERDE)] if n in res]
fig, (ax_p, ax_s) = plt.subplots(1, 2, figsize=(7, 2.6))
for n, cor in series:
    prec, suc = curvas(res[n])
    ax_p.plot(limiares_erro, prec, color=cor, lw=1.5, label=f"{ROTULOS[n]} [{res[n]['precisao']:.1f}]")
    ax_s.plot(limiares_iou, suc, color=cor, lw=1.5, label=f"{ROTULOS[n]} [{res[n]['sucesso']:.1f}]")
ax_p.axvline(20, color=CINZA, ls='--', lw=0.8)
ax_p.set(xlabel='Limiar do erro do centro (px)', ylabel='Precisão (%)', title='Curva de precisão')
ax_s.set(xlabel='Limiar de IoU', ylabel='Taxa de sucesso (%)', title='Curva de sucesso')
ax_p.legend(loc='lower right', fontsize=6)
ax_s.legend(loc='lower left', fontsize=6)
salvar('curvas_precisao_sucesso.png')

# sucesso médio por atributo do vídeo (DeiT x ViT x EVA)
att = {v: np.loadtxt(os.path.join(PASTA_ANNO, 'att', v + '.txt'), delimiter=',') for v in gt}
backbones = [(n, c) for n, c in [('baseline', AZUL), ('e4_vit', LARANJA), ('e4_eva', VERDE_AGUA)] if n in res]
y = np.arange(len(ATRIBUTOS))
largura = 0.8 / len(backbones)
valores = []
plt.figure(figsize=(3.5, 3.6))
for k, (n, cor) in enumerate(backbones):
    por_atributo = [np.mean([res[n]['videos'][v]['sucesso'] for v in gt if att[v][a] == 1])
                    for a in range(len(ATRIBUTOS))]
    plt.barh(y + (k - (len(backbones) - 1) / 2) * largura, por_atributo, largura * 0.9, color=cor, label=ROTULOS[n])
    valores += por_atributo
qtd = [int(sum(att[v][a] for v in gt)) for a in range(len(ATRIBUTOS))]
plt.yticks(y, [f'{nome} ({q})' for nome, q in zip(ATRIBUTOS, qtd)])
plt.gca().invert_yaxis()
plt.xlim(min(valores) - 5, None)
plt.xlabel('Sucesso (AUC, %); entre parênteses, nº de vídeos')
plt.legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=3)
salvar('sucesso_por_atributo.png')
