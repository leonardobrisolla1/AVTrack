# Mede FPS e número de parâmetros de uma variante (na GPU)
#
# As imagens são lidas antes de medir (a leitura do disco não entra no tempo),
# os primeiros frames são aquecimento e a medição é repetida 3 vezes.
#
# Exemplos:
#   python trabalho/medir_fps.py --nome baseline
#   python trabalho/medir_fps.py --nome e1_gate_desligado --modo desligado

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

PASTA_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PASTA_REPO)
sys.path.insert(0, os.path.join(PASTA_REPO, 'trabalho'))

from lib.test.evaluation import get_dataset
from avaliar import BASE, criar_tracker, ler_imagem

NUM_VIDEOS = 5      # mede nos 5 primeiros vídeos da base (os mesmos para todas as variantes)
NUM_FRAMES = 150    # frames por vídeo
AQUECIMENTO = 10    # frames iniciais que não contam
RODADAS = 3

parser = argparse.ArgumentParser()
parser.add_argument('--nome', required=True)
parser.add_argument('--config', default='deit_tiny_patch16_224')
parser.add_argument('--modo', default='aprendido', choices=['aprendido', 'desligado', 'fixo'])
parser.add_argument('--beta', type=float, default=0.5)
parser.add_argument('--blocos', default='')
args = parser.parse_args()

blocos = [int(b) for b in args.blocos.split(',')] if args.blocos else []
tracker = criar_tracker(args.config, args.modo, args.beta, blocos)

# parâmetros usados na inferência: backbone + cabeça
# (a rede da perda de informação mútua só é usada no treino)
rede = tracker.network
parametros = sum(p.numel() for p in rede.backbone.parameters()) + sum(p.numel() for p in rede.box_head.parameters())

videos = []
for seq in sorted(get_dataset(BASE), key=lambda s: s.name)[:NUM_VIDEOS]:
    imagens = [ler_imagem(f) for f in seq.frames[:NUM_FRAMES]]
    videos.append((imagens, list(seq.ground_truth_rect[0])))

fps_rodadas = []
for rodada in range(RODADAS):
    tempo, frames = 0.0, 0
    for imagens, caixa_inicial in videos:
        tracker.initialize(imagens[0], {'init_bbox': caixa_inicial})
        for i in range(1, len(imagens)):
            torch.cuda.synchronize()   # espera a GPU terminar para o tempo ser o real
            inicio = time.time()
            tracker.track(imagens[i])
            torch.cuda.synchronize()
            if i > AQUECIMENTO:
                tempo += time.time() - inicio
                frames += 1
    fps_rodadas.append(frames / tempo)

resultado = {'nome': args.nome, 'gpu': torch.cuda.get_device_name(0),
             'fps': float(np.mean(fps_rodadas)), 'parametros_M': parametros / 1e6}

os.makedirs(os.path.join(PASTA_REPO, 'resultados'), exist_ok=True)
with open(os.path.join(PASTA_REPO, 'resultados', f'fps_{args.nome}.json'), 'w') as f:
    json.dump(resultado, f)

print(f'{args.nome}: {resultado["fps"]:.1f} FPS | {resultado["parametros_M"]:.2f} M parâmetros')
