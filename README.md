# Delimitação de talhões com IA: puro × fine-tuning × do zero

Comparação de três formas de obter um modelo que delimita talhões de cana em ortofotos de drone,
todas a partir do **Delineate Anything** (YOLO11x-seg, 62 M de parâmetros, uma classe: talhão):

1. **Puro**: pesos públicos (`DelineateAnythingv2.pt`, Hugging Face `MykolaL/DelineateAnything`), sem treino.
2. **Fine-tuning**: pesos públicos ajustados com os nossos dados.
3. **Do zero**: mesma arquitetura, pesos aleatórios, treinada só com os nossos dados.

## Resultados

**Validação** (54 recortes de 512 px de uma faixa separada da área de treino), precisão das máscaras:

| | mAP50 | mAP50-95 | Treino |
|---|---|---|---|
| Puro | 0,884 | 0,725 | – |
| Fine-tuning | **0,976** | **0,856** | 77 épocas, ≈ 17 min |
| Do zero | 0,950 | 0,784 | 300 épocas, ≈ 1 h 28 min |

Ressalva: é a mesma fazenda do treino, então o número tende a ser otimista.

**Teste em área nunca vista** (5 talhões com gabarito, ortofoto a 0,25 m, pipeline oficial do
Delineate Anything com os três pesos), IoU por talhão:

| Talhão | Puro | Fine-tuning | Do zero |
|---|---|---|---|
| 1 | 0,40 | **1,00** | 0,99 |
| 2 | 0,36 | **1,00** | **1,00** |
| 3 | 0,15 | **0,99** | 0,31 (7 pedaços) |
| 4 | 0,22 | 0,26 (juntou com o 5) | 0,50 (vazou) |
| 5 | 0,30 | 0,57 (juntou com o 4) | **0,99** |
| **Média** | 0,28 | 0,76 | 0,76 |
| Área coberta | 88% | **99,8%** | 86% |

O fine-tuning comete um erro (junta dois vizinhos); o do zero erra dois talhões e de forma mais
grave. Todas as rodadas usam a ortofoto a 0,25 m.

IoU = área em comum ÷ área total (1 = encaixe perfeito), usando o melhor polígono previsto para
cada talhão do gabarito.

## Dados de treino

Uma ortofoto de drone reamostrada para 0,25 m (≈ 102 ha de imagem válida), com 34 talhões
desenhados à mão (94,3 ha; de 0,2 a 16 ha). A faixa leste (30% da largura) ficou separada para
validação. Recortes de 512 × 512 px com 50% de sobreposição: 189 de treino e 54 de validação.
GPU: RTX 4060 Laptop 8 GB.

## Estrutura

- `src/finetune/`: `preparar_dataset.py` (corta a ortofoto em recortes e gera os rótulos YOLO),
  `treinar.py` (fine-tuning), `inferir.py` (inferência em janela deslizante),
  `avaliar_poligonos.py` (IoU por talhão), `comum.py`.
- `src/treino_zero/treinar_do_zero.py`: treino do zero (mesma arquitetura, pesos aleatórios).
- `src/apresentacao/figuras.py`: figuras e overlays da apresentação.
- `configs/finetune/`: definição do dataset. `configs/delineate-anything/`: pipeline oficial na área de teste.
- `gabarito/`: talhões desenhados à mão (treino: 34; teste: 5).
- `resultados/validacao/`: curvas de treino (`results.png`), métricas e parâmetros de cada treino.
- `resultados/teste_area_nova/`: métricas por talhão, mapa e polígonos gerados por cada modelo (0,25 m).
- `figuras/`: overlays usados na apresentação.

Não versionados (grandes demais): as ortofotos (`data/`), os pesos treinados (`runs/`, ≈ 120 MB
cada) e o código do Delineate Anything (`vendor/`).

## Como rodar

1. Clone o Delineate Anything em `vendor/Delineate-Anything`
   (https://github.com/Lavreniuk/Delineate-Anything).
2. Crie uma venv em `venv/` com `pip install -r requirements.txt` (ou aponte `FT_VENV` para outra).
   O pipeline oficial do Delineate Anything precisa de GDAL: usamos uma venv sobre o Python do
   QGIS 3.40 (`DELANY_VENV`, ver comentários em `run-delany.bat`).
3. Coloque a ortofoto de treino em `data/images/treino/ortofoto_treino_0p25m.tif` e a de teste em
   `data/images/SantaEmilia025/`.

```
run-ft.bat src\finetune\preparar_dataset.py configs\finetune\dataset_jap_t512.yaml
run-ft.bat src\finetune\treinar.py data\interim\finetune\jap_t512\dataset.yaml --nome jap_t512_completo
run-ft.bat src\treino_zero\treinar_do_zero.py data\interim\finetune\jap_t512\dataset.yaml
run-delany.bat vendor\Delineate-Anything\delineate.py -b configs\delineate-anything\batch_SantaEmilia025_ajustado.yaml
run-ft.bat src\finetune\avaliar_poligonos.py --gabarito <talhões> --pred nome=saida.gpkg --saida pasta
```
