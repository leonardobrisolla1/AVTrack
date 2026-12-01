import argparse
import json
import os
import sys

import numpy as np

PASTA_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PASTA_REPO, 'trabalho'))
from metricas import centro, iou

PASTA_ANNO = os.path.join(PASTA_REPO, 'data', 'uav123_10fps_path', 'anno', 'UAV123_10fps')

VARIANTES = ['baseline', 'e2_beta_0.55', 'e2_beta_0.6', 'e2_beta_0.7']
VIDEOS_FPS = 5
FRAMES_FPS = 150


def uso_por_bloco(r):
    frames = [b for v in r['videos'].values() for b in v['blocos_rodados']]
    uso = np.zeros(12)
    for blocos in frames:
        uso[blocos] += 1
    return uso / len(frames) * 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pasta', default=os.path.join(PASTA_REPO, 'resultados'))
    args = parser.parse_args()

    res = {}
    for nome in VARIANTES:
        caminho = os.path.join(args.pasta, nome + '.json')
        if os.path.exists(caminho):
            with open(caminho) as f:
                res[nome] = json.load(f)
    if 'baseline' not in res:
        sys.exit(f'{args.pasta}/baseline.json não encontrado')

    base = res['baseline']
    videos = list(base['videos'])
    saida = {}

    print('===== Baseline com frames sem anotação contados como erro =====')
    precisoes, sucessos, sem_gt, total = [], [], 0, 0
    for v in videos:
        gt = np.loadtxt(os.path.join(PASTA_ANNO, v + '.txt'), delimiter=',')
        pred = np.array(base['videos'][v]['caixas'], dtype=float)
        valido = (gt[:, 2] > 0) & (gt[:, 3] > 0) & ~np.isnan(gt).any(axis=1)
        sem_gt += int(np.sum(~valido))
        total += len(valido)
        erro = np.where(valido, np.linalg.norm(centro(pred) - centro(gt), axis=1), np.inf)
        ious = np.where(valido, iou(pred, gt), -1)
        precisoes.append(np.mean(erro <= 20))
        sucessos.append(np.mean([np.mean(ious > t) for t in np.linspace(0, 1, 21)]))
    p, s = float(np.mean(precisoes) * 100), float(np.mean(sucessos) * 100)
    saida['protocolo_artigo'] = {'frames_sem_anotacao': sem_gt, 'frames': total, 'precisao': p, 'sucesso': s}
    print(f'frames sem anotação: {sem_gt} de {total} ({100 * sem_gt / total:.1f}%)')
    print(f'precisão {p:.1f}  sucesso {s:.1f}  (nossa métrica: {base["precisao"]:.1f} / {base["sucesso"]:.1f})')

    print('\n===== Uso de cada bloco (% dos frames) =====')
    saida['uso_por_bloco'] = {}
    for nome in ['baseline', 'e2_beta_0.55', 'e2_beta_0.6', 'e2_beta_0.7']:
        if nome in res:
            uso = uso_por_bloco(res[nome])
            saida['uso_por_bloco'][nome] = uso.round(1).tolist()
            print(f'{nome:14s} {" ".join(f"{u:5.1f}" for u in uso)}')

    print(f'\n===== Área das caixas nos {VIDEOS_FPS} vídeos da medição de FPS (frames 1 a {FRAMES_FPS - 1}) =====')
    videos_fps = sorted(videos)[:VIDEOS_FPS]

    def caixas_fps(r):
        return np.concatenate([np.array(r['videos'][v]['caixas'][1:FRAMES_FPS], dtype=float) for v in videos_fps])

    area_base = np.mean(np.prod(caixas_fps(base)[:, 2:], axis=1))
    saida['area_caixas_fps'] = {}
    for nome in ['e2_beta_0.55', 'e2_beta_0.6', 'e2_beta_0.7']:
        if nome in res:
            c = caixas_fps(res[nome])
            razao = float(np.mean(np.prod(c[:, 2:], axis=1)) / area_base)
            saida['area_caixas_fps'][nome] = {'razao_area': razao, 'largura_max': float(c[:, 2].max())}
            print(f'{nome:14s} área média {razao:5.1f}× a do baseline; largura máxima {c[:, 2].max():.0f} px')

    destino = os.path.join(args.pasta, 'analises_extras.json')
    with open(destino, 'w') as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)
    print(f'\nsalvo {destino}')


if __name__ == '__main__':
    main()
