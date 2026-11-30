# E3: o corte fixo roda sempre os k blocos mais usados no baseline (k = média de blocos ativos)

import json
import sys

import numpy as np

with open(sys.argv[1]) as f:
    resultado = json.load(f)

frames = [b for v in resultado['videos'].values() for b in v['blocos_rodados']]

uso = np.zeros(12)
for blocos in frames:
    for b in blocos:
        uso[b] += 1
uso = uso / len(frames) * 100

for b in range(12):
    print(f'bloco {b:2d}: rodou em {uso[b]:5.1f}% dos frames')

k = int(round(resultado['blocos_ativos']))
mais_usados = sorted(np.argsort(-uso)[:k].tolist())

print(f'\nk = {k} blocos. Corte fixo: {mais_usados}')
print(','.join(str(b) for b in mais_usados))
