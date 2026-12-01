# AVTrack — fork para o Trabalho Final (Aprendizado de Máquina Profundo, UFSM)

Fork de [wuyou3474/AVTrack](https://github.com/wuyou3474/AVTrack) (ICML 2024, *Learning Adaptive and View-Invariant Vision Transformer for Real-Time UAV Tracking*). Este fork analisa o papel do **Activation Module (AM)** por troca de módulos, usando os pesos oficiais, **sem retreinar**, na base **UAV123@10fps**.

O README original do repositório continua abaixo, a partir da seção "Repositório original".

## O que foi modificado em relação ao original

| Arquivo | Modificação |
|---|---|
| `lib/config/avtrack/config.py` | 3 parâmetros novos do gate: `GATE_MODO` (`aprendido`, `desligado`, `fixo`), `GATE_BETA` (limiar, original 0,5) e `GATE_BLOCOS_FIXOS` |
| `lib/models/avtrack/avtrack.py` | passa os parâmetros do gate da configuração para o backbone |
| `lib/models/avtrack/vision_transformer.py` | `forward_features`: no teste, a decisão do gate depende do modo escolhido; registra em `blocos_rodados` quais blocos rodaram em cada frame. O treino não foi alterado |
| `lib/models/avtrack/eva.py` | mesma lógica do gate para o backbone EVA |
| `lib/test/tracker/avtrack.py` | `weights_only=False` ao carregar o checkpoint (necessário no PyTorch ≥ 2.6) |
| `trabalho/` | **novos** scripts e notebook (abaixo) |

As alterações no código dos autores estão marcadas com o comentário `MODIFICADO`.

### Pasta `trabalho/`

| Arquivo | Função |
|---|---|
| `avaliar.py` | roda uma variante na UAV123@10fps e salva `resultados/<nome>.json` (precisão, sucesso, caixas e blocos ativos por frame) |
| `metricas.py` | precisão (erro de centro ≤ 20 px) e sucesso (AUC do IoU, 21 limiares); implementação própria, média por vídeo |
| `escolher_blocos.py` | escolhe os blocos do corte fixo (E3) a partir do baseline |
| `medir_fps.py` | mede FPS (5 vídeos × 150 frames, 10 de aquecimento, 3 rodadas, com sincronização da GPU) e parâmetros |
| `graficos.py` | gera a tabela e o gráfico precisão × FPS |
| `AVTrack_trabalho_final.ipynb` | notebook do Colab que executa tudo |

## Como executar

**Opção recomendada: notebook no Google Colab (GPU).** Abra `trabalho/AVTrack_trabalho_final.ipynb` e execute as células em ordem. Ele instala as dependências, baixa os pesos oficiais e a base de dados e roda todos os experimentos, gravando os resultados no Google Drive (pasta `AVTrack_resultados`).

**Execução manual** (a partir da raiz do repositório, com GPU):

```bash
pip install timm==0.9.10 easydict lmdb visdom jpeg4py gdown

# pesos oficiais (DeiT; ViT e EVA estão nos IDs do notebook)
mkdir -p output/checkpoints/train/avtrack/deit_tiny_patch16_224
gdown 1hd50FNJANKH6zGNMWrk-f8rVUci6EB2F -O output/checkpoints/train/avtrack/deit_tiny_patch16_224/AVTrack_ep0300.pth.tar

# base UAV123@10fps (~4,7 GB): baixe o link oficial da KAUST (ver notebook)
# e deixe em data/uav123_10fps_path
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir ./output

# experimentos
python trabalho/avaliar.py --nome baseline
python trabalho/avaliar.py --nome e1_gate_desligado --modo desligado
python trabalho/avaliar.py --nome e2_beta_0.6 --beta 0.6
python trabalho/escolher_blocos.py resultados/baseline.json      # última linha = lista de blocos
python trabalho/avaliar.py --nome e3_fixo --modo fixo --blocos 0,1,2,5,6,7,8,9,10
python trabalho/avaliar.py --nome e4_vit --config vit_tiny_patch16_224

# custo (FPS e parâmetros) e tabela
python trabalho/medir_fps.py --nome baseline
python trabalho/graficos.py
```

O EVA exige também o peso do ImageNet em `~/.cache/torch/hub/checkpoints` (comando no notebook).

## Experimentos

- **E1:** AM desligado (os 12 blocos rodam).
- **E2:** limiar β do gate (0,55; 0,6; 0,7; original 0,5).
- **E3:** gate aprendido substituído por corte fixo dos k blocos mais usados.
- **E4:** backbone DeiT × ViT × EVA.

## Resultados (UAV123@10fps, Tesla T4)

| Variante | Prec. | Suc. | Blocos/frame | FPS* |
|---|---|---|---|---|
| Baseline (DeiT) | 84,6 | 68,0 | 9,03 | 88,8 |
| E1 gate desligado | 84,7 | 67,8 | 12,00 | 80,2 |
| E3 corte fixo | 85,3 | 68,6 | 9,00 | 92,6 |
| E2 β=0,55 | 68,2 | 53,4 | 6,47 | 115,1 |
| E2 β=0,6 | 65,5 | 51,8 | 6,24 | 63,2 |
| E2 β=0,7 | 60,5 | 47,8 | 5,90 | 57,2 |
| E4 ViT | 82,8 | 66,5 | 9,00 | 84,9 |
| E4 EVA | 81,3 | 65,4 | 8,94 | 84,9 |

\*Os FPS de E2 não são confiáveis (variantes com menos blocos aparecem mais lentas que o modelo completo); o tempo inclui o pré-processamento em CPU.

## Limitações

- Nenhuma troca envolve retreinamento: são ablações na inferência sobre os pesos oficiais. A perda de informação mútua (VIR) só atua no treino e não foi ablada.
- Métricas implementadas por nós (`metricas.py`); o baseline fica acima do artigo (83,2 / 65,8) e a causa não foi verificada.
- Os blocos do E3 foram escolhidos a partir da própria base de teste.
- As diferenças entre baseline, E1 e E3 estão dentro do erro-padrão por vídeo.

---

# Repositório original

# AVTrack & AVTrack-MD
The official implementation for the **ICML 2024** paper [ [**Learning Adaptive and View-Invariant Vision Transformer for Real-Time UAV Tracking**](https://openreview.net/pdf?id=eaNLvrP8n1)] and its **extendsion paper (TCSVT 2025)** [ [**Learning an Adaptive and View-Invariant Vision Transformer for Real-Time UAV Tracking**](https://arxiv.org/pdf/2412.20002)]

[Models & Raw Results](https://pan.baidu.com/s/1sAGbZxIHfw0ahdpKVeqhIg?pwd=avtr) Baidu Driver: avtr [Models & Raw Results](https://drive.google.com/drive/folders/1dUi_7bSEpYgMQOPCvPZG7FKDyFz9oLh0?usp=sharing) Google Driver

##  Methodology

<p align="center">
  <img width="85%" src="assets/AVTrack.png" alt="AVTrack"/>
</p>

## Usage
### Installation
Create and activate a conda environment:
```
conda create -n AVTrack python=3.8
conda activate AVTrack
```

Install the required packages:
```
pip install -r requirements.txt
```

## Data Preparation
Put the tracking datasets in ./data. It should look like:
   ```
   ${PROJECT_ROOT}
    -- data
        -- lasot
            |-- airplane
            |-- basketball
            |-- bear
            ...
        -- got10k
            |-- test
            |-- train
            |-- val
        -- coco
            |-- annotations
            |-- images
        -- trackingnet
            |-- TRAIN_0
            |-- TRAIN_1
            ...
            |-- TRAIN_11
            |-- TEST
        -- dtb70
            |-- Animal1
            |-- Animal2
            ...
            |-- Yacht4
            |-- Zebra     
         -- uavdt
            |-- anno
            |-- sequences
         -- visdrone2018
            |-- annotations
            |-- sequences   
         -- uav123
            |-- anno
            |-- data_seq
         -- uav123@10fps
            |-- anno
            |-- data_seq            
   ```

### Path Setting
Run the following command to set paths:
```
cd <PATH_of_AVTrack>
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir ./output
```
You can also modify paths by these two files:
```
./lib/train/admin/local.py  # paths for training
./lib/test/evaluation/local.py  # paths for testing
```

### Training
Download pre-trained [DeiT-Tiny weights](https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth), [Eva02-Tiny weights](https://huggingface.co/Yuxin-CV/EVA-02/resolve/main/eva02/pt/eva02_Ti_pt_in21k_p14.pt) , and [ViT-Tiny weights](https://storage.googleapis.com/vit_models/augreg/Ti_16-i21k-300ep-lr_0.001-aug_none-wd_0.03-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.03-res_224.npz)  and put it under `$USER_ROOT$/.cache/torch/hub/checkpoints/. 
```
# Training AVTrack-DeiT
python tracking/train.py --script avtrack --config deit_tiny_patch16_224  --save_dir ./output --mode single

# Training AVTrack-MD-DeiT
# You need to download the AVTrack-DeiT, AVTrack-ViT, and AVTrack-Eva models and place them under the directory $PROJECT_ROOT$/teacher_model/.
python tracking/train.py --script avtrack --config deit_tiny_distilled_patch16_224  --save_dir ./output --mode single
```


### Testing
Download the model weights from [Google Drive](https://drive.google.com/drive/folders/1dUi_7bSEpYgMQOPCvPZG7FKDyFz9oLh0?usp=sharing) or [BaiduNetDisk](https://pan.baidu.com/s/1sAGbZxIHfw0ahdpKVeqhIg?pwd=avtr)

Put the downloaded weights on `<PATH_of_AVTrack>/output/checkpoints/train/avtrack/deit_tiny_patch16_224`

Change the corresponding values of `lib/test/evaluation/local.py` to the actual benchmark saving paths

 Testing examples:
- UAVDT
```
python tracking/test.py avtrack deit_tiny_patch16_224 --dataset uavdt --threads 4 --num_gpus 1
python tracking/analysis_results.py # need to modify tracker configs and names
```
- VisDrone2018
```
python tracking/test.py avtrack deit_tiny_patch16_224 --dataset visdrone2018 --threads 4 --num_gpus 1
python tracking/analysis_results.py # need to modify tracker configs and names
```
- DTB70 / UAV123 /UAV123@10fps .....

### Test FLOPs, and Params.

```
# Profiling AVTrack-DeiT
python tracking/profile_model.py --script avtrack --config deit_tiny_patch16_224

# Profiling AVTrack-MD-DeiT
python tracking/profile_model.py --script avtrack --config deit_tiny_distilled_patch16_224
```


## Acknowledgment
* This repo is based on [OSTrack](https://github.com/botaoye/OSTrack) and [PyTracking](https://github.com/visionml/pytracking) library which are excellent works and help us to quickly implement our ideas.

* We use the implementation of the DeiT, Eva02, and ViT from the [Timm](https://github.com/rwightman/pytorch-image-models) repo. 

## Presentation Demo

[![Demo](assets/presentation.png)](https://www.youtube.com/watch?v=N5nW1pWblZw)


## Citation
If our work is useful for your research, please consider citing:
```Bibtex
@inproceedings{lilearning,
  title={Learning Adaptive and View-Invariant Vision Transformer for Real-Time UAV Tracking},
  author={Li, Yongxin and Liu, Mengyuan and Wu, You and Wang, Xucheng and Yang, Xiangyang and Li, Shuiwang},
  booktitle={Forty-first International Conference on Machine Learning}
}
```

```Bibtex
@article{wu2025learning,
  title={Learning an Adaptive and View-Invariant Vision Transformer for Real-Time UAV Tracking},
  author={Wu, You and Li, Yongxin and Liu, Mengyuan and Wang, Xucheng and Yang, Xiangyang and Ye, Hengzhou and Zeng, Dan and Zhao, Qijun and Li, Shuiwang},
  journal={IEEE TCSVT},
  year={2025}
}
```
