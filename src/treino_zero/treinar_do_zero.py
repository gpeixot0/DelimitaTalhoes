#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Treino DO ZERO de um YOLO11-seg para delimitar talhoes: mesma arquitetura do Delineate
Anything, mas com pesos aleatorios, sem aproveitar nada do pre-treino.

    run-ft.bat src\\treino_zero\\treinar_do_zero.py data\\interim\\finetune\\jap_t512\\dataset.yaml

Para que serve: e o grupo de CONTROLE do fine-tuning. Comparando, na mesma validacao,
  - o peso original do Delineate Anything (sem treino),
  - o fine-tuning (src/finetune/treinar.py),
  - este treino do zero,
da para medir quanto do resultado vem do pre-treino em 22,9 milhoes de talhoes e quanto
vem dos nossos 34. A expectativa (CONTEXTO.md, secao 5.4) e que do zero fique bem abaixo.

Usa o MESMO dataset do fine-tuning (gerado por src/finetune/preparar_dataset.py) e o
MESMO aumento de dados, para que a unica diferenca seja o ponto de partida.

Diferencas em relacao ao fine-tuning, e por que
-----------------------------------------------
- Pesos iniciais aleatorios (arquitetura lida de yolo11<tamanho>-seg.yaml, que vem
  dentro do ultralytics; nada e baixado).
- Nada congelado: nao ha o que preservar.
- Otimizador SGD com lr0 = 0,01 e aquecimento padrao do ultralytics (inclusive
  warmup_bias_lr = 0,1). E a receita de treino do zero do YOLO; os cuidados do
  fine-tuning (lr baixa, vieses sem aquecimento) existem para nao estragar um peso bom,
  e aqui nao ha peso bom.
- Mais epocas (300) e mais paciencia (60): partindo do nada, a curva demora a subir.
- --modelo escolhe o tamanho. O padrao e x (o mesmo do Delineate Anything), para a
  comparacao ser justa; com tao pouco dado, um modelo menor (s ou m) pode ir melhor.

Saidas: runs/treino_zero/<nome>/ (pesos, curvas) e resultado.json com a nota final.
"""
import argparse
import json
import os
import sys

PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def caminho(p):
    return p if os.path.isabs(p) else os.path.join(PROJETO, p)


def main():
    ap = argparse.ArgumentParser(description="Treino do zero (sem pre-treino) do YOLO11-seg.")
    ap.add_argument("dados", help="dataset.yaml gerado por src/finetune/preparar_dataset.py")
    ap.add_argument("--modelo", default="x", choices=["n", "s", "m", "l", "x"],
                    help="tamanho do YOLO11-seg (x = o mesmo do Delineate Anything)")
    ap.add_argument("--imgsz", type=int, default=None, help="padrao = tile do dataset")
    ap.add_argument("--epocas", type=int, default=300)
    ap.add_argument("--paciencia", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--nbs", type=int, default=64, help="lote nominal (acumulacao)")
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--cache", default="disk", choices=["disk", "ram", "nao"])
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--nome", default=None, help="nome da rodada em runs/treino_zero/")
    ap.add_argument("--continuar", default=None, metavar="LAST_PT",
                    help="retoma um treino interrompido a partir do seu weights/last.pt, "
                         "com os mesmos argumentos e otimizador de quando parou")
    a = ap.parse_args()

    import yaml
    from ultralytics import YOLO

    dados = caminho(a.dados)
    if not os.path.exists(dados):
        sys.exit(f"[erro] dataset nao encontrado: {dados}")
    with open(dados, encoding="utf-8") as fh:
        ds = yaml.safe_load(fh)
    imgsz = a.imgsz or int(ds.get("tile", 512))
    nome = a.nome or f"{os.path.basename(os.path.dirname(dados))}_zero_{a.modelo}"
    pasta = os.path.join(PROJETO, "runs", "treino_zero")
    arquitetura = f"yolo11{a.modelo}-seg.yaml"
    print(f"arquitetura: {arquitetura} (pesos aleatorios)\ndataset: {dados}\n"
          f"imgsz: {imgsz}  rodada: {nome}")

    if a.continuar:
        ultimo = caminho(a.continuar)
        if not os.path.exists(ultimo):
            sys.exit(f"[erro] nao encontrei {ultimo}")
        print(f"retomando de {ultimo}")
        modelo = YOLO(ultimo)
        modelo.train(resume=True)
    else:
        modelo = YOLO(arquitetura, task="segment")
        modelo.train(**argumentos_treino(a, dados, imgsz, pasta, nome))
    saida = str(modelo.trainer.save_dir)
    nome = os.path.basename(saida)
    avaliar_final(saida, dados, imgsz, a, pasta, nome, arquitetura)


def argumentos_treino(a, dados, imgsz, pasta, nome):
    return dict(
        data=dados, imgsz=imgsz, epochs=a.epocas, patience=a.paciencia,
        batch=a.batch, nbs=a.nbs, workers=a.workers, device=a.device,
        pretrained=False, freeze=None,
        optimizer="SGD", lr0=a.lr0, lrf=0.01, momentum=0.937, cos_lr=True,
        warmup_epochs=3, weight_decay=5e-4,
        # aumento de dados: IGUAL ao do fine-tuning, para comparar so o ponto de partida
        mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0,
        fliplr=0.5, flipud=0.5, degrees=0.0, translate=0.1, scale=0.25,
        hsv_h=0.01, hsv_s=0.4, hsv_v=0.3,
        overlap_mask=True, mask_ratio=4,
        amp=True, cache=(False if a.cache == "nao" else a.cache), seed=0,
        deterministic=False, project=pasta, name=nome, exist_ok=False,
        plots=True, verbose=True,
    )


def avaliar_final(saida, dados, imgsz, a, pasta, nome, arquitetura):
    from ultralytics import YOLO
    best = os.path.join(saida, "weights", "best.pt")

    print("\n== Avaliacao do melhor peso (validacao)")
    r = YOLO(best).val(data=dados, imgsz=imgsz, batch=a.batch, device=a.device,
                       split="val", workers=a.workers, plots=False, verbose=False,
                       project=pasta, name=f"val_{nome}", exist_ok=True)
    res = {"arquitetura": arquitetura, "dataset": dados, "imgsz": imgsz,
           "mascara_mAP50": float(r.seg.map50), "mascara_mAP50_95": float(r.seg.map),
           "mascara_precisao": float(r.seg.mp), "mascara_revocacao": float(r.seg.mr),
           "caixa_mAP50": float(r.box.map50), "pesos": best, "args": vars(a)}
    with open(os.path.join(saida, "resultado.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"   do zero @ {imgsz}: mAP50(mascara)={res['mascara_mAP50']:.3f}  "
          f"mAP50-95={res['mascara_mAP50_95']:.3f}  P={res['mascara_precisao']:.3f}  "
          f"R={res['mascara_revocacao']:.3f}")
    print(f"\nPesos: {best}")


if __name__ == "__main__":
    main()
