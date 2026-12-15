#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Monta o dataset de fine-tuning do Delineate Anything: recortes da ortofoto + contorno
dos talhoes no formato de segmentacao do YOLO (ultralytics).

    run-ft.bat src\\finetune\\preparar_dataset.py configs\\finetune\\dataset_jap.yaml

Para cada area do YAML:
 1. abre a ortofoto em CRS metrico, reamostrada para o GSD pedido (0,25 m);
 2. corta em recortes de `tile` px com `sobreposicao`, descartando os de pouca imagem;
 3. separa TREINO e VALIDACAO por faixa espacial (ver `validacao` no YAML). Recorte que
    cruza a fronteira da faixa e descartado: como os recortes se sobrepoem, um sorteio
    deixaria o mesmo pixel nos dois lados e a nota de validacao sairia inflada;
 4. recorta cada talhao do gabarito pelo quadrado do recorte e grava o contorno
    normalizado (classe 0). Pedaco menor que `min_area_m2` e ignorado. Recorte sem
    talhao tambem entra: ensina o que NAO e talhao;
 5. se houver `area_rotulada`, tudo fora dela vira preto (tratado como fora do voo),
    para que talhao sem gabarito nao seja ensinado como fundo.

Saidas, em `saida`:
  images/{train,val}/*.png     recortes RGB
  labels/{train,val}/*.txt     contornos YOLO
  dataset.yaml                 o que o treinar.py recebe
  indice.json                  georreferencia de cada recorte (para voltar ao mapa)
  conferencia_<area>.png       mapa: talhoes, recortes de treino (azul) e validacao
                               (laranja), recortes descartados (cinza)
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import Ortofoto, caminho, grade  # noqa: E402

NOME_CLASSE = "field"   # o mesmo nome do modelo original (uma classe so)


def carregar_rotulos(path, crs, area_path):
    import geopandas as gpd
    from shapely.validation import make_valid

    g = gpd.read_file(path).to_crs(crs)
    g["geometry"] = g.geometry.apply(make_valid)
    g = g.explode(index_parts=False)
    g = g[g.geom_type == "Polygon"].reset_index(drop=True)

    area = None
    if area_path:
        area = gpd.read_file(area_path).to_crs(crs).union_all()
        g["geometry"] = g.geometry.intersection(area)
        g = g.explode(index_parts=False)
        g = g[(g.geom_type == "Polygon") & (~g.is_empty)].reset_index(drop=True)
    return g[["geometry"]], area


def mascara_area(area, transform, tile):
    from rasterio.features import geometry_mask
    return geometry_mask([area], out_shape=(tile, tile), transform=transform, invert=True)


def lado_da_faixa(x, y, tile, W, H, val):
    """'val', 'train' ou None (cruza a fronteira) para o recorte em x, y."""
    eixo, lado, frac = val["eixo"], val["lado"], float(val["fracao"])
    a0, a1, total = (x, x + tile, W) if eixo == "x" else (y, y + tile, H)
    if lado == "fim":
        corte = total * (1 - frac)
        return "val" if a0 >= corte else ("train" if a1 <= corte else None)
    corte = total * frac
    return "val" if a1 <= corte else ("train" if a0 >= corte else None)


def contornos_yolo(talhoes, recorte_geom, inv, tile, min_area_m2, gsd):
    """Linhas 'classe x1 y1 x2 y2 ...' (normalizadas) dos talhoes dentro do recorte."""
    linhas = []
    idx = talhoes.sindex.query(recorte_geom, predicate="intersects")
    for geom in talhoes.geometry.iloc[idx]:
        parte = geom.intersection(recorte_geom)
        pecas = getattr(parte, "geoms", [parte])
        for p in pecas:
            if p.geom_type != "Polygon" or p.area < min_area_m2:
                continue
            p = p.simplify(gsd * 0.5, preserve_topology=True)
            # O formato YOLO nao tem buraco: so o anel externo. Os talhoes do gabarito
            # nao tem buracos (reboleira fica dentro do talhao, ver CONTEXTO.md).
            cols_rows = [inv * (cx, cy) for cx, cy in p.exterior.coords[:-1]]
            if len(cols_rows) < 3:
                continue
            xy = np.clip(np.array(cols_rows) / tile, 0, 1)
            linhas.append("0 " + " ".join(f"{v:.6f}" for v in xy.ravel()))
    return linhas


def conferencia(orto, talhoes, recortes, tile, val, saida_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    f = max(1, max(orto.width, orto.height) // 2000)
    w, h = max(1, orto.width // f), max(1, orto.height // f)
    rgb = orto.ds.read(orto.bandas_rgb, out_shape=(3, h, w))
    if orto.escala is not None:
        rgb = np.stack([np.clip(255 * (b - lo) / (hi - lo), 0, 255)
                        for b, (lo, hi) in zip(rgb, orto.escala)])
    rgb = np.transpose(rgb.astype("uint8"), (1, 2, 0))

    fig, ax = plt.subplots(figsize=(12, 12 * h / w))
    t = orto.transform
    ext = (t.c, t.c + orto.width * t.a, t.f + orto.height * t.e, t.f)
    ax.imshow(rgb, extent=ext)
    talhoes.boundary.plot(ax=ax, color="yellow", linewidth=1)

    cores = {"train": "#1f77b4", "val": "#ff7f0e", None: "#999999"}
    for x, y, lado in recortes:
        x0, y0 = t * (x, y + tile)
        ax.add_patch(Rectangle((x0, y0), tile * t.a, tile * abs(t.e), fill=False,
                               edgecolor=cores[lado], linewidth=0.8,
                               linestyle="-" if lado else ":"))
    eixo, lado_v, frac = val["eixo"], val["lado"], float(val["fracao"])
    if eixo == "x":
        cx = orto.width * ((1 - frac) if lado_v == "fim" else frac)
        ax.axvline((t * (cx, 0))[0], color="red", linewidth=2)
    else:
        cy = orto.height * ((1 - frac) if lado_v == "fim" else frac)
        ax.axhline((t * (0, cy))[1], color="red", linewidth=2)
    n = {k: sum(1 for *_, l in recortes if l == k) for k in ("train", "val", None)}
    ax.set_title(f"{os.path.basename(orto.path)} | {len(talhoes)} talhoes | recortes: "
                 f"{n['train']} treino (azul), {n['val']} validacao (laranja), "
                 f"{n[None]} descartados na fronteira (cinza)", fontsize=9)
    ax.set_axis_off()
    fig.savefig(saida_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", help="YAML do dataset (configs/finetune/*.yaml)")
    ap.add_argument("--sobrescrever", action="store_true",
                    help="apaga a pasta de saida, se ja existir")
    a = ap.parse_args()

    with open(caminho(a.config), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    saida = caminho(cfg["saida"])
    tile, gsd = int(cfg["tile"]), float(cfg["gsd"])
    passo = max(1, int(round(tile * (1 - float(cfg["sobreposicao"])))))
    min_valido, min_area = float(cfg["min_valido"]), float(cfg["min_area_m2"])
    val = cfg["validacao"]

    if os.path.exists(saida):
        if not a.sobrescrever:
            sys.exit(f"[erro] {saida} ja existe. Use --sobrescrever para refazer.")
        shutil.rmtree(saida)
    for s in ("train", "val"):
        os.makedirs(os.path.join(saida, "images", s))
        os.makedirs(os.path.join(saida, "labels", s))

    from shapely.geometry import box

    indice, total = [], {"train": [0, 0], "val": [0, 0]}
    for area_cfg in cfg["areas"]:
        nome = area_cfg["nome"]
        print(f"\n== {nome}")
        with Ortofoto(caminho(area_cfg["imagem"]), gsd) as orto:
            talhoes, area = carregar_rotulos(caminho(area_cfg["rotulos"]), orto.crs,
                                             caminho(area_cfg.get("area_rotulada")))
            print(f"   imagem {orto.width} x {orto.height} px a {gsd} m ({orto.crs}); "
                  f"{len(talhoes)} poligonos de gabarito")
            faixa = (orto.width if val["eixo"] == "x" else orto.height) * float(val["fracao"])
            if faixa < tile:
                print(f"   [aviso] a faixa de validacao ({faixa:.0f} px) e mais estreita que "
                      f"o recorte ({tile} px): nao vai sobrar recorte de validacao.")

            recortes = []
            for y in grade(orto.height, tile, passo):
                for x in grade(orto.width, tile, passo):
                    lado = lado_da_faixa(x, y, tile, orto.width, orto.height, val)
                    rgb, ok = orto.ler(x, y, tile)
                    t_rec = orto.transform_recorte(x, y)
                    if area is not None:
                        dentro = mascara_area(area, t_rec, tile)
                        rgb[~dentro], ok = 0, ok & dentro
                    frac_ok = float(ok.mean())
                    if frac_ok < min_valido:
                        continue
                    recortes.append((x, y, lado))
                    if lado is None:
                        continue

                    x0, y0 = t_rec * (0, 0)
                    x1, y1 = t_rec * (tile, tile)
                    geom = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                    linhas = contornos_yolo(talhoes, geom, ~t_rec, tile, min_area, gsd)

                    base = f"{nome}_y{y:05d}_x{x:05d}"
                    Image.fromarray(rgb).save(os.path.join(saida, "images", lado, base + ".png"))
                    with open(os.path.join(saida, "labels", lado, base + ".txt"), "w") as fh:
                        fh.write("\n".join(linhas) + ("\n" if linhas else ""))
                    total[lado][0] += 1
                    total[lado][1] += len(linhas)
                    indice.append({"arquivo": base + ".png", "area": nome, "split": lado,
                                   "x": x, "y": y, "tile": tile, "gsd": gsd,
                                   "transform": list(t_rec)[:6], "crs": orto.crs.to_wkt(),
                                   "frac_valida": round(frac_ok, 3),
                                   "instancias": len(linhas)})

            png = os.path.join(saida, f"conferencia_{nome}.png")
            conferencia(orto, talhoes, recortes, tile, val, png)
            n = {k: sum(1 for *_, l in recortes if l == k) for k in ("train", "val", None)}
            print(f"   recortes: {n['train']} treino, {n['val']} validacao, "
                  f"{n[None]} descartados na fronteira da faixa")
            print(f"   conferencia: {png}")

    with open(os.path.join(saida, "indice.json"), "w", encoding="utf-8") as fh:
        json.dump(indice, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(saida, "dataset.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump({"path": saida.replace("\\", "/"), "train": "images/train",
                        "val": "images/val", "names": {0: NOME_CLASSE},
                        "tile": tile, "gsd": gsd}, fh, allow_unicode=True, sort_keys=False)

    print(f"\nTotal: treino {total['train'][0]} recortes / {total['train'][1]} instancias; "
          f"validacao {total['val'][0]} recortes / {total['val'][1]} instancias")
    print(f"Dataset: {os.path.join(saida, 'dataset.yaml')}")
    if total["val"][0] == 0:
        print("[aviso] validacao vazia: aumente validacao.fracao no YAML.")


if __name__ == "__main__":
    main()
