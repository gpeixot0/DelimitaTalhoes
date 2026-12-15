#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fine-tuning do Delineate Anything (YOLO11x-seg, classe unica "field") sobre o dataset
montado pelo preparar_dataset.py.

    run-ft.bat src\\finetune\\treinar.py data\\interim\\finetune\\jap_t1024\\dataset.yaml

O que faz
---------
 1. LINHA DE BASE: avalia o peso original na validacao, antes de treinar. Duas vezes:
    no tamanho do recorte (1024) e reduzindo para 512, que e o que o pipeline do
    Delineate Anything faria com esse recorte. Sem isso nao ha como saber se o
    fine-tuning ajudou;
 2. TREINO partindo do peso original;
 3. AVALIACAO do melhor peso na mesma validacao, e uma tabela comparando os tres.

Escolhas, e por que
-------------------
- AdamW com lr0 baixa (1e-4) e cosseno ate lr0*lrf. O conjunto e pequeno (dezenas de
  recortes): a ideia e AJUSTAR o que o modelo ja sabe, nao reaprender.
- --congelar 10 congela o backbone do YOLO11 (camadas 0-9) e treina so pescoco e cabeca.
  Com pouco dado, isso reduz o risco de "decorar" a Japungu. Use 0 para treinar tudo
  quando houver mais fazendas.
- Mosaico DESLIGADO (o original tambem foi treinado assim): colar 4 recortes num so
  destruiria justamente o contexto de 256 m que o recorte de 1024 existe para dar.
- Espelhamento horizontal e vertical ligados; escala +-25% (o original usou 50%, mas
  aqui o GSD e fixo e conhecido); variacao leve de cor e brilho (luz e epoca do voo).
- warmup_bias_lr = 0. O padrao do ultralytics (0,1) aquece os vieses com taxa 1000x
  maior que lr0: bom para treino do zero, destrutivo para fine-tuning. No primeiro teste
  (2 epocas) a mascara do modelo foi a mAP 0,000 por causa disso.
- nbs (lote nominal) = 8. O ultralytics acumula gradiente ate nbs; com o padrao (64) e
  lote 2, seriam 32 passos por atualizacao -- com 40 recortes, UMA atualizacao por
  epoca. Com 8, sao 4 passos: ~10 atualizacoes por epoca.
- Lote 2 a 1024 px cabe na RTX 4060 de 8 GB com precisao mista (AMP).

Saidas: runs/finetune/<nome>/ (pesos em weights/best.pt e last.pt, curvas, exemplos)
e runs/finetune/<nome>/comparacao.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import PROJETO, caminho  # noqa: E402

PESOS_HF = {
    "small": "DelineateAnything-S.pt",
    "large": "DelineateAnything.pt",
    "large_v2": "DelineateAnythingv2.pt",
}


def resolver_pesos(p):
    if p in PESOS_HF:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id="MykolaL/DelineateAnything", filename=PESOS_HF[p])
    p = caminho(p)
    if not os.path.exists(p):
        sys.exit(f"[erro] pesos nao encontrados: {p}")
    return p


def avaliar(pesos, dados, imgsz, batch, device, rotulo, pasta, workers, nome):
    from ultralytics import YOLO
    m = YOLO(pesos)
    r = m.val(data=dados, imgsz=imgsz, batch=batch, device=device, split="val", workers=workers,
              plots=False, verbose=False, project=pasta, name=f"val_{nome}_{rotulo}",
              exist_ok=True)
    out = {"imgsz": imgsz,
           "mascara_mAP50": float(r.seg.map50), "mascara_mAP50_95": float(r.seg.map),
           "mascara_precisao": float(r.seg.mp), "mascara_revocacao": float(r.seg.mr),
           "caixa_mAP50": float(r.box.map50)}
    print(f"   {rotulo:28s} mAP50(mascara)={out['mascara_mAP50']:.3f}  "
          f"mAP50-95={out['mascara_mAP50_95']:.3f}  P={out['mascara_precisao']:.3f}  "
          f"R={out['mascara_revocacao']:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Fine-tuning do Delineate Anything.")
    ap.add_argument("dados", help="dataset.yaml gerado pelo preparar_dataset.py")
    ap.add_argument("--pesos", default="large_v2",
                    help="small | large | large_v2 (baixa do Hugging Face) ou caminho .pt")
    ap.add_argument("--imgsz", type=int, default=None,
                    help="tamanho de entrada; padrao = tile do dataset")
    ap.add_argument("--epocas", type=int, default=100)
    ap.add_argument("--paciencia", type=int, default=30,
                    help="para se a validacao nao melhorar por N epocas")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--nbs", type=int, default=8, help="lote nominal (acumulacao)")
    ap.add_argument("--lr0", type=float, default=1e-4)
    ap.add_argument("--lrf", type=float, default=0.1)
    ap.add_argument("--congelar", type=int, default=10,
                    help="congela as N primeiras camadas (10 = backbone; 0 = nada)")
    ap.add_argument("--workers", type=int, default=0,
                    help="processos de carga; 0 = no processo principal (mais estavel no Windows)")
    ap.add_argument("--cache", default="disk", choices=["disk", "ram", "nao"],
                    help="disk (padrao): grava os recortes decodificados ao lado das imagens; "
                         "ram e mais rapido, mas um treino com cache em RAM foi derrubado "
                         "por falta de memoria")
    ap.add_argument("--device", default="0")
    ap.add_argument("--nome", default=None, help="nome da rodada em runs/finetune/")
    ap.add_argument("--sem-base", action="store_true", help="pula a linha de base")
    a = ap.parse_args()

    import yaml
    dados = caminho(a.dados)
    with open(dados, encoding="utf-8") as fh:
        ds = yaml.safe_load(fh)
    imgsz = a.imgsz or int(ds.get("tile", 1024))
    nome = a.nome or f"{os.path.basename(os.path.dirname(dados))}_f{a.congelar}_lr{a.lr0:g}"
    pasta = os.path.join(PROJETO, "runs", "finetune")
    pesos = resolver_pesos(a.pesos)
    print(f"pesos iniciais: {pesos}\ndataset: {dados}\nimgsz: {imgsz}  rodada: {nome}")

    comp = {"pesos_iniciais": pesos, "dataset": dados, "args": vars(a)}

    if not a.sem_base:
        print("\n== Linha de base (peso original, sem treino)")
        comp["base_imgsz"] = avaliar(pesos, dados, imgsz, a.batch, a.device,
                                     f"original @ {imgsz}", pasta, a.workers, nome)
        if imgsz != 512:
            comp["base_512"] = avaliar(pesos, dados, 512, a.batch, a.device,
                                       "original @ 512 (como no DA)", pasta, a.workers, nome)

    print("\n== Treino")
    from ultralytics import YOLO
    modelo = YOLO(pesos)
    modelo.train(
        data=dados, imgsz=imgsz, epochs=a.epocas, patience=a.paciencia,
        batch=a.batch, nbs=a.nbs, workers=a.workers, device=a.device,
        optimizer="AdamW", lr0=a.lr0, lrf=a.lrf, cos_lr=True,
        warmup_epochs=3, warmup_bias_lr=0.0, weight_decay=5e-4, freeze=a.congelar or None,
        # aumento de dados
        mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0,
        fliplr=0.5, flipud=0.5, degrees=0.0, translate=0.1, scale=0.25,
        hsv_h=0.01, hsv_s=0.4, hsv_v=0.3,
        # mascaras
        overlap_mask=True, mask_ratio=4,
        amp=True, cache=(False if a.cache == "nao" else a.cache), seed=0, deterministic=False,
        project=pasta, name=nome, exist_ok=False, plots=True, verbose=True,
    )
    saida = str(modelo.trainer.save_dir)
    best = os.path.join(saida, "weights", "best.pt")

    print("\n== Avaliacao do melhor peso")
    comp["ajustado"] = avaliar(best, dados, imgsz, a.batch, a.device,
                               f"ajustado @ {imgsz}", pasta, a.workers, nome)
    comp["pesos_ajustados"] = best

    with open(os.path.join(saida, "comparacao.json"), "w", encoding="utf-8") as fh:
        json.dump(comp, fh, ensure_ascii=False, indent=1)

    print("\n== Resumo (validacao, mascara)")
    print(f"   {'':30s}{'mAP50':>8s}{'mAP50-95':>10s}")
    for k, rot in (("base_512", "original @ 512 (como no DA)"),
                   ("base_imgsz", f"original @ {imgsz}"),
                   ("ajustado", f"ajustado @ {imgsz}")):
        if k in comp:
            print(f"   {rot:30s}{comp[k]['mascara_mAP50']:8.3f}{comp[k]['mascara_mAP50_95']:10.3f}")
    print(f"\nPesos ajustados: {best}")


if __name__ == "__main__":
    main()
