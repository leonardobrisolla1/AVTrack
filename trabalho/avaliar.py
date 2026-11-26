# Roda uma variante do AVTrack na UAV123@10fps e salva o resultado em resultados/<nome>.json
#
# Exemplos:
#   python trabalho/avaliar.py --nome baseline
#   python trabalho/avaliar.py --nome e1_gate_desligado --modo desligado
#   python trabalho/avaliar.py --nome e2_beta_0.7 --beta 0.7
#   python trabalho/avaliar.py --nome e3_fixo --modo fixo --blocos 0,1,2,5,6
#   python trabalho/avaliar.py --nome e4_vit --config vit_tiny_patch16_224

import argparse
import json
import os
import sys

import cv2
import numpy as np

# deixa o Python achar a pasta lib/ do repositório
PASTA_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PASTA_REPO)
sys.path.insert(0, os.path.join(PASTA_REPO, 'trabalho'))

from lib.test.parameter.avtrack import parameters
from lib.test.tracker.avtrack import AVTrack
from lib.test.evaluation import get_dataset
from metricas import avaliar_video

BASE = 'uav123_10fps'   # base de teste (o artigo reporta 83,2 / 65,8 para o AVTrack-DeiT)


def ler_imagem(caminho):
    # o tracker espera a imagem em RGB (o OpenCV lê em BGR)
    return cv2.cvtColor(cv2.imread(caminho), cv2.COLOR_BGR2RGB)


def criar_tracker(config, modo, beta, blocos):
    # carrega o yaml da variante e troca os parâmetros do gate
    params = parameters(config)
    params.cfg.MODEL.BACKBONE.GATE_MODO = modo
    params.cfg.MODEL.BACKBONE.GATE_BETA = beta
    params.cfg.MODEL.BACKBONE.GATE_BLOCOS_FIXOS = blocos
    params.debug = 0
    return AVTrack(params, BASE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nome', required=True, help='nome da variante (vira o nome do arquivo)')
    parser.add_argument('--config', default='deit_tiny_patch16_224', help='yaml em experiments/avtrack/')
    parser.add_argument('--modo', default='aprendido', choices=['aprendido', 'desligado', 'fixo'])
    parser.add_argument('--beta', type=float, default=0.5, help='limiar do gate')
    parser.add_argument('--blocos', default='', help='blocos do modo fixo, ex.: 0,1,2,5')
    args = parser.parse_args()

    blocos = [int(b) for b in args.blocos.split(',')] if args.blocos else []
    tracker = criar_tracker(args.config, args.modo, args.beta, blocos)
    backbone = tracker.network.backbone

    videos = {}
    for seq in get_dataset(BASE):
        gt = np.array(seq.ground_truth_rect, dtype=float)

        # frame 0: o tracker recebe a caixa verdadeira do alvo
        tracker.initialize(ler_imagem(seq.frames[0]), {'init_bbox': list(gt[0])})
        caixas = [list(gt[0])]
        blocos_rodados = []

        for frame in seq.frames[1:]:
            saida = tracker.track(ler_imagem(frame))
            caixas.append(saida['target_bbox'])
            blocos_rodados.append(list(backbone.blocos_rodados))  # quais blocos rodaram neste frame

        precisao, sucesso = avaliar_video(caixas, gt)
        videos[seq.name] = {'precisao': precisao, 'sucesso': sucesso,
                            'caixas': caixas, 'blocos_rodados': blocos_rodados}
        print(f'{seq.name}: precisão {precisao:.1f}  sucesso {sucesso:.1f}')

    # média sobre os vídeos (cada vídeo tem o mesmo peso)
    todos_frames = [b for v in videos.values() for b in v['blocos_rodados']]
    resultado = {
        'nome': args.nome,
        'config': args.config,
        'modo': args.modo,
        'beta': args.beta,
        'blocos_fixos': blocos,
        'precisao': float(np.mean([v['precisao'] for v in videos.values()])),
        'sucesso': float(np.mean([v['sucesso'] for v in videos.values()])),
        'blocos_ativos': float(np.mean([len(b) for b in todos_frames])),
        'videos': videos,
    }

    os.makedirs(os.path.join(PASTA_REPO, 'resultados'), exist_ok=True)
    with open(os.path.join(PASTA_REPO, 'resultados', args.nome + '.json'), 'w') as f:
        json.dump(resultado, f)

    print(f'\n{args.nome}: precisão {resultado["precisao"]:.1f} | sucesso {resultado["sucesso"]:.1f} | '
          f'blocos ativos por frame {resultado["blocos_ativos"]:.2f}')


if __name__ == '__main__':
    main()
