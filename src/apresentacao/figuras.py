#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Figuras da apresentacao "modelo puro x fine-tuning x do zero".

    run-ft.bat src\\apresentacao\\figuras.py base          # capa, problema, grade, validacao
    run-ft.bat src\\apresentacao\\figuras.py teste --pred puro=a.gpkg ajustado=b.gpkg zero=c.gpkg

Saida em data/interim/apresentacao/. Cores fixas por modelo em toda a apresentacao:
cinza = puro, azul = fine-tuning, laranja = do zero; gabarito = branco tracejado.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "finetune"))
from comum import Ortofoto, caminho  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

SAIDA = caminho("data/interim/apresentacao")
DL = "gabarito/teste"

JAP_IMG = "data/images/treino/ortofoto_treino_0p25m.tif"
JAP_GT = "gabarito/treino/Jap.simp.gpkg"
TESTE_IMG = "data/images/SantaEmilia025/SantaEmilia-Ortophoto-2_0p25m.tif"
TESTE_GT = [DL + f"/Santa-Emilia-{t}.geojson" for t in ("T1", "T4", "T14", "T15", "T16-T17")]
DATASET = "data/interim/finetune/jap_t512"
PESOS = {
    "puro": None,  # resolvido em pesos_puro()
    "ajustado": "runs/finetune/jap_t512_completo/weights/best.pt",
    "zero": "runs/treino_zero/jap_t512_zero_x/weights/best.pt",
}
COR = {"puro": "#9AA19D", "ajustado": "#3C82D2", "zero": "#E8893A"}
TINTAS = ["#F2D16B", "#7FD1B9", "#E58FB6", "#A3C4F3", "#C3E88D", "#F4A27A", "#B8A1E8"]


def salvar(fig, nome):
    os.makedirs(SAIDA, exist_ok=True)
    p = os.path.join(SAIDA, nome)
    fig.savefig(p, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("ok", p)


def fundo(img, bounds, gsd, crs):
    """RGB da ortofoto no retangulo bounds (no crs dado), e o extent para imshow."""
    import geopandas as gpd
    from rasterio.windows import from_bounds
    from shapely.geometry import box
    with Ortofoto(caminho(img), gsd) as o:
        b = gpd.GeoSeries([box(*bounds)], crs=crs).to_crs(o.crs).total_bounds
        from rasterio.windows import Window, bounds as wbounds
        w = from_bounds(*b, transform=o.transform).round_offsets().round_lengths()
        w = w.intersection(Window(0, 0, o.width, o.height))
        rgb = o.ds.read(o.bandas_rgb, window=w)
        if o.banda_alpha:
            a = o.ds.read(o.banda_alpha, window=w)
            rgb = np.where(a[None] > 0, rgb, 24)
        x0, y0, x1, y1 = wbounds(w, o.transform)
        return np.transpose(rgb, (1, 2, 0)), (x0, x1, y0, y1)


def figura(w_px, h_px, cor="#14241F"):
    fig = plt.figure(figsize=(w_px / 100, h_px / 100), facecolor=cor)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return fig, ax


def enquadrar(ax, bounds, w_px, h_px):
    """Ajusta bounds ao aspecto da figura, centrado."""
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0, y1 - y0
    if w / h > w_px / h_px:
        h = w * h_px / w_px
    else:
        w = h * w_px / h_px
    b = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    ax.set_xlim(b[0], b[2])
    ax.set_ylim(b[1], b[3])
    return b


def gabarito(gt, ax, lw=2.4):
    gt.boundary.plot(ax=ax, color="#FBFBF8", linewidth=lw, linestyle=(0, (5, 3)))


def previsto(pred, ax, cor, lw=2.6):
    for i, g in enumerate(pred.geometry):
        gs = [g] if g.geom_type == "Polygon" else list(g.geoms)
        for p in gs:
            x, y = p.exterior.xy
            ax.fill(x, y, color=TINTAS[i % len(TINTAS)], alpha=0.28, linewidth=0)
            ax.plot(x, y, color=cor, linewidth=lw)


# ------------------------------------------------------------------ base

def ler_jap():
    import geopandas as gpd
    gt = gpd.read_file(JAP_GT)
    with Ortofoto(caminho(JAP_IMG), 2.0) as o:
        crs = o.crs
    return gt.to_crs(crs), crs


def capa_e_problema():
    gt, crs = ler_jap()
    # janela 16:9 em volta do grupo de talhoes mais denso
    # centro da fazenda, um pouco a oeste, longe das bordas pretas do voo
    c = gt.union_all().centroid
    cx, cy = c.x + 40, c.y + 40
    W, H = 1000.0, 1000.0 * 9 / 16
    b = (cx - W / 2, cy - H / 2, cx + W / 2, cy + H / 2)
    rgb, ext = fundo(JAP_IMG, b, 0.75, crs)

    fig, ax = figura(1920, 1080)
    ax.imshow(rgb, extent=ext)
    enquadrar(ax, b, 1920, 1080)
    salvar(fig, "capa.jpg")

    for nome, com in (("problema_cru.jpg", False), ("problema_gabarito.jpg", True)):
        fig, ax = figura(1000, 720)
        ax.imshow(rgb, extent=ext)
        if com:
            gt.boundary.plot(ax=ax, color="#F2D16B", linewidth=3)
        enquadrar(ax, (cx - 380, cy - 274, cx + 380, cy + 274), 1000, 720)
        salvar(fig, nome)


def grade():
    gt, crs = ler_jap()
    idx = json.load(open(caminho(DATASET + "/indice.json")))
    b = gt.total_bounds
    m = 60
    rgb, ext = fundo(JAP_IMG, (b[0] - m, b[1] - m, b[2] + m, b[3] + m), 2.0, crs)
    fig, ax = figura(1100, 760, "#14241F")
    ax.imshow(rgb, extent=ext)
    gt.boundary.plot(ax=ax, color="#F2D16B", linewidth=1.2)
    import geopandas as gpd
    from shapely.geometry import box
    caixas = {"train": [], "val": []}
    for t in idx:
        a, _, x0, _, e, y0 = t["transform"]
        caixas[t["split"]].append(box(x0, y0 + t["tile"] * e, x0 + t["tile"] * a, y0))
    for s, cor in (("train", "#FBFBF8"), ("val", "#E8893A")):
        g = gpd.GeoSeries(caixas[s], crs=crs)
        if s == "val":
            gpd.GeoSeries([g.union_all()], crs=crs).plot(ax=ax, color=cor, alpha=0.38, lw=0)
            gpd.GeoSeries([g.union_all()], crs=crs).boundary.plot(ax=ax, color=cor, lw=2.5)
        else:
            gpd.GeoSeries([g.union_all()], crs=crs).boundary.plot(ax=ax, color=cor, lw=2.5)
    enquadrar(ax, (b[0] - m, b[1] - m, b[2] + m, b[3] + m), 1100, 760)
    salvar(fig, "grade.jpg")


def pesos_puro():
    from huggingface_hub import hf_hub_download
    return hf_hub_download("MykolaL/DelineateAnything", "DelineateAnythingv2.pt")


def validacao():
    """Um recorte da validacao com o gabarito e a previsao de cada modelo."""
    import cv2
    from ultralytics import YOLO
    idx = json.load(open(caminho(DATASET + "/indice.json")))
    val = [t for t in idx if t["split"] == "val"]
    t = max(val, key=lambda t: (t["instancias"], t["frac_valida"]))
    png = caminho(f"{DATASET}/images/val/{t['arquivo']}")
    img = cv2.imread(png)  # BGR, como no treino
    rgb = img[:, :, ::-1]
    lbl = caminho(f"{DATASET}/labels/val/{os.path.splitext(t['arquivo'])[0]}.txt")
    gts = []
    for linha in open(lbl):
        v = np.array(linha.split()[1:], float).reshape(-1, 2) * t["tile"]
        gts.append(v)
    print("recorte", t["arquivo"], "instancias", t["instancias"])
    for nome, p in PESOS.items():
        p = p and caminho(p) or pesos_puro()
        r = YOLO(p).predict(png, imgsz=512, conf=0.15, retina_masks=True, verbose=False)[0]
        fig, ax = figura(560, 560)
        ax.imshow(rgb, extent=(0, 512, 512, 0))
        if r.masks is not None:
            for i, poly in enumerate(r.masks.xy):
                if len(poly) < 3:
                    continue
                ax.fill(poly[:, 0], poly[:, 1], color=TINTAS[i % len(TINTAS)], alpha=0.28, lw=0)
                ax.plot(np.r_[poly[:, 0], poly[0, 0]], np.r_[poly[:, 1], poly[0, 1]],
                        color=COR[nome], lw=3)
        for v in gts:
            ax.plot(np.r_[v[:, 0], v[0, 0]], np.r_[v[:, 1], v[0, 1]], color="#FBFBF8",
                    lw=2.4, ls=(0, (5, 3)))
        ax.set_xlim(0, 512)
        ax.set_ylim(512, 0)
        salvar(fig, f"val_{nome}.jpg")
    fig, ax = figura(560, 560)
    ax.imshow(rgb, extent=(0, 512, 512, 0))
    ax.set_xlim(0, 512)
    ax.set_ylim(512, 0)
    salvar(fig, "val_cru.jpg")


# ------------------------------------------------------------------ teste

def ler_teste():
    import geopandas as gpd
    import pandas as pd
    partes = [gpd.read_file(p) for p in TESTE_GT]
    crs = "EPSG:31985"
    gt = gpd.GeoDataFrame(pd.concat([p.to_crs(crs) for p in partes], ignore_index=True), crs=crs)
    gt["n"] = range(1, len(gt) + 1)
    return gt, crs


def iou_por_talhao(gt, pred):
    out = []
    for g in gt.geometry:
        c = pred[pred.intersects(g)]
        out.append(max([g.intersection(p).area / g.union(p).area for p in c.geometry] or [0]))
    return out


def teste(preds):
    import geopandas as gpd
    gt, crs = ler_teste()
    preds = {k: gpd.read_file(caminho(v)).to_crs(crs) for k, v in preds.items()}
    b = gt.total_bounds
    m = 0.12 * max(b[2] - b[0], b[3] - b[1])
    geral = (b[0] - m, b[1] - m, b[2] + m, b[3] + m)
    rgb, ext = fundo(TESTE_IMG, geral, 0.5, crs)
    tab = {}
    for nome, pred in preds.items():
        ious = iou_por_talhao(gt, pred)
        tab[nome] = [round(i, 3) for i in ious]
        fig, ax = figura(760, 760)
        ax.imshow(rgb, extent=ext)
        bb = enquadrar(ax, geral, 760, 760)
        previsto(pred.cx[bb[0]:bb[2], bb[1]:bb[3]], ax, COR[nome])
        gabarito(gt, ax)
        for (n, g), i in zip(zip(gt["n"], gt.geometry), ious):
            p = g.representative_point()
            ax.text(p.x, p.y, f"{n}\n{i:.2f}".replace(".", ","), ha="center", va="center",
                    fontsize=15, fontweight="bold", color="#14241F", linespacing=1.0,
                    bbox=dict(boxstyle="round,pad=0.3", fc="#FBFBF8", ec="none", alpha=0.9))
        ax.set_xlim(bb[0], bb[2])
        ax.set_ylim(bb[1], bb[3])
        salvar(fig, f"teste_{nome}.jpg")

    # zooms nos pontos criticos: talhoes 4+5 e talhao 3
    zooms = {"z45": gt[gt["n"].isin([4, 5])], "z3": gt[gt["n"] == 3]}
    for z, sel in zooms.items():
        zb = sel.total_bounds
        zm = 0.25 * max(zb[2] - zb[0], zb[3] - zb[1])
        zb = (zb[0] - zm, zb[1] - zm, zb[2] + zm, zb[3] + zm)
        zrgb, zext = fundo(TESTE_IMG, zb, 0.35, crs)
        for nome, pred in preds.items():
            fig, ax = figura(520, 400)
            ax.imshow(zrgb, extent=zext)
            bb = enquadrar(ax, zb, 520, 400)
            previsto(pred.cx[bb[0]:bb[2], bb[1]:bb[3]], ax, COR[nome], lw=3)
            gabarito(gt, ax, lw=2.6)
            ax.set_xlim(bb[0], bb[2])
            ax.set_ylim(bb[1], bb[3])
            salvar(fig, f"zoom_{z}_{nome}.jpg")
    json.dump(tab, open(os.path.join(SAIDA, "iou_teste.json"), "w"), indent=1)
    print(json.dumps(tab))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["base", "teste"])
    ap.add_argument("--pred", nargs="*", default=[], metavar="NOME=ARQUIVO")
    a = ap.parse_args()
    if a.etapa == "base":
        capa_e_problema()
        grade()
        validacao()
    else:
        teste(dict(p.split("=", 1) for p in a.pred))


if __name__ == "__main__":
    main()
