#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Compara delimitacoes de varios modelos com um gabarito, talhao a talhao.

    run-ft.bat src\\finetune\\avaliar_poligonos.py --gabarito T1.geojson T4.geojson ...
        --pred original=a.gpkg ajustado=b.gpkg zero=c.gpkg --saida pasta

Feito para gabarito PARCIAL: so os talhoes do gabarito entram na conta. Poligono do
modelo que cai em talhao sem gabarito e simplesmente ignorado (nao vira falso
positivo), porque nao ha como saber se ele esta certo.

Por talhao do gabarito:
  iou        IoU com o MELHOR poligono previsto (1 = identico). Mede se o modelo
             entregou aquele talhao como UM poligono com a borda certa;
  cobertura  fracao do talhao coberta pela uniao de todos os poligonos previstos
             (independe de fragmentacao);
  pedacos    quantos poligonos previstos tem mais da metade da propria area dentro do
             talhao (1 = inteiro; 2+ = o modelo partiu o talhao);
  vazamento  area prevista fora do talhao, pelos poligonos que o tocam com mais da
             metade da area, relativa a area do talhao (borda "engordada" para dentro
             do carreador ou da mata).

Saidas em --saida: por_talhao.csv, resumo.csv e mapa.png (um painel por modelo).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import caminho  # noqa: E402


def ler_gabarito(paths):
    import geopandas as gpd
    import pandas as pd
    partes = []
    for p in paths:
        g = gpd.read_file(caminho(p))
        g["talhao"] = os.path.splitext(os.path.basename(p))[0] if len(g) == 1 else [
            f"{os.path.splitext(os.path.basename(p))[0]}_{i}" for i in range(len(g))]
        partes.append(g[["talhao", "geometry"]].to_crs(partes[0].crs if partes else g.crs))
    return gpd.GeoDataFrame(pd.concat(partes, ignore_index=True), crs=partes[0].crs)


def medir(gt, pred):
    linhas = []
    for nome, g in zip(gt["talhao"], gt.geometry):
        cand = pred[pred.intersects(g)]
        inter = cand.intersection(g).area
        dentro = cand[inter > 0.5 * cand.area]
        iou = max([g.intersection(p).area / g.union(p).area for p in cand.geometry] or [0])
        cob = cand.union_all().intersection(g).area / g.area if len(cand) else 0.0
        vaz = (dentro.area.sum() - dentro.intersection(g).area.sum()) / g.area if len(dentro) else 0.0
        linhas.append({"talhao": nome, "area_ha": round(g.area / 1e4, 2), "iou": round(iou, 3),
                       "cobertura": round(cob, 3), "pedacos": len(dentro),
                       "vazamento": round(vaz, 3)})
    return linhas


def mapa(gt, preds, saida_png, imagem=None, gsd=0.25):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0, y0, x1, y1 = gt.total_bounds
    m = 0.15 * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m

    fundo = None
    if imagem:
        from comum import Ortofoto
        from rasterio.windows import from_bounds
        with Ortofoto(caminho(imagem), gsd) as o:
            from shapely.geometry import box
            import geopandas as gpd
            b = gpd.GeoSeries([box(x0, y0, x1, y1)], crs=gt.crs).to_crs(o.crs).total_bounds
            w = from_bounds(*b, transform=o.transform).round_offsets().round_lengths()
            f = max(1, int(max(w.width, w.height) // 1500))
            rgb = o.ds.read(o.bandas_rgb, window=w, boundless=False,
                            out_shape=(3, max(1, int(w.height) // f), max(1, int(w.width) // f)))
            fundo = (np.transpose(rgb, (1, 2, 0)), (b[0], b[2], b[1], b[3]))

    n = len(preds)
    fig, axs = plt.subplots(1, n, figsize=(6 * n, 6.5))
    axs = np.atleast_1d(axs)
    for ax, (nome, pred) in zip(axs, preds.items()):
        if fundo is not None:
            ax.imshow(fundo[0], extent=fundo[1])
        p = pred.cx[x0:x1, y0:y1]
        p.plot(ax=ax, facecolor="#1f77b4", alpha=0.35, edgecolor="white", linewidth=0.8)
        gt.boundary.plot(ax=ax, color="yellow", linewidth=1.8)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_title(nome)
        ax.set_axis_off()
    fig.suptitle("amarelo = gabarito; azul = previsto pelo modelo", fontsize=10)
    fig.savefig(saida_png, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Avalia delimitacoes contra gabarito, por talhao.")
    ap.add_argument("--gabarito", nargs="+", required=True, help="arquivos do gabarito")
    ap.add_argument("--pred", nargs="+", required=True, metavar="NOME=ARQUIVO",
                    help="delimitacoes a comparar, cada uma como nome=arquivo")
    ap.add_argument("--saida", required=True, help="pasta de saida")
    ap.add_argument("--imagem", default=None, help="ortofoto para o fundo do mapa")
    a = ap.parse_args()

    import geopandas as gpd
    import pandas as pd

    gt = ler_gabarito(a.gabarito)
    gt = gt.to_crs(gt.estimate_utm_crs()) if not gt.crs.is_projected else gt
    preds, todas = {}, []
    for item in a.pred:
        nome, arq = item.split("=", 1)
        p = gpd.read_file(caminho(arq)).to_crs(gt.crs)
        p = p[~p.is_empty].reset_index(drop=True)
        preds[nome] = p
        for l in medir(gt, p):
            todas.append({"modelo": nome, **l})

    saida = caminho(a.saida)
    os.makedirs(saida, exist_ok=True)
    df = pd.DataFrame(todas)
    df.to_csv(os.path.join(saida, "por_talhao.csv"), index=False)
    res = df.groupby("modelo", sort=False).agg(
        iou_medio=("iou", "mean"), iou_mediana=("iou", "median"),
        iou_acima_0_9=("iou", lambda s: int((s > 0.9).sum())),
        cobertura_media=("cobertura", "mean"), pedacos_medio=("pedacos", "mean"),
        vazamento_medio=("vazamento", "mean")).round(3)
    res.insert(0, "talhoes", len(gt))
    res.to_csv(os.path.join(saida, "resumo.csv"))

    pd.set_option("display.width", 160)
    print("== Por talhao")
    print(df.pivot(index="talhao", columns="modelo", values="iou")[list(preds)].to_string())
    print("\n== Pedacos por talhao")
    print(df.pivot(index="talhao", columns="modelo", values="pedacos")[list(preds)].to_string())
    print("\n== Resumo")
    print(res.to_string())
    mapa(gt, preds, os.path.join(saida, "mapa.png"), a.imagem)
    print(f"\nSaidas: {saida}")


if __name__ == "__main__":
    main()
