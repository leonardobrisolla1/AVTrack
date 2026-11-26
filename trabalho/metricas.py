# Métricas: precisão e sucesso (AUC)
# As caixas estão no formato [x, y, largura, altura]

import numpy as np


def centro(caixas):
    # centro de cada caixa = canto superior esquerdo + metade do tamanho
    return caixas[:, :2] + caixas[:, 2:] / 2


def iou(pred, gt):
    # IoU = área da interseção / área da união, frame a frame
    x1 = np.maximum(pred[:, 0], gt[:, 0])
    y1 = np.maximum(pred[:, 1], gt[:, 1])
    x2 = np.minimum(pred[:, 0] + pred[:, 2], gt[:, 0] + gt[:, 2])
    y2 = np.minimum(pred[:, 1] + pred[:, 3], gt[:, 1] + gt[:, 3])

    intersecao = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    uniao = pred[:, 2] * pred[:, 3] + gt[:, 2] * gt[:, 3] - intersecao
    return intersecao / np.maximum(uniao, 1e-9)


def avaliar_video(pred, gt):
    pred = np.array(pred, dtype=float)
    gt = np.array(gt, dtype=float)

    # frames sem anotação válida são ignorados
    valido = (gt[:, 2] > 0) & (gt[:, 3] > 0) & ~np.isnan(gt).any(axis=1)

    erro_centro = np.linalg.norm(centro(pred) - centro(gt), axis=1)
    ious = iou(pred, gt)

    # precisão: % de frames com erro do centro de até 20 pixels
    precisao = np.mean(erro_centro[valido] <= 20) * 100

    # sucesso: % de frames com IoU acima de cada limiar (0 a 1); a média é a área sob a curva
    limiares = np.linspace(0, 1, 21)
    sucesso = np.mean([np.mean(ious[valido] > t) for t in limiares]) * 100

    return float(precisao), float(sucesso)
