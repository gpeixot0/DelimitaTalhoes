#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Delimita talhoes numa ortofoto com o modelo ajustado, em recortes de 1024 px.

    run-ft.bat src\\finetune\\inferir.py ortofoto.tif --pesos runs\\finetune\\<rodada>\\weights\\best.pt

Por que existe: o pipeline do Delineate Anything reduz todo recorte para 512 x 512
antes do modelo (DataLoaderCached.py:108), entao nao roda um modelo treinado a 1024.
Este script faz a parte essencial -- janela deslizante + juncao -- com o MESMO leitor
de recortes do treino (comum.Ortofoto).

Juncao entre recortes
---------------------
Com 50% de sobreposicao, cada ponto do terreno e visto por ate 4 recortes, e o mesmo
talhao aparece varias vezes. Cada deteccao e marcada como:
  - INTEIRA: nao chega a --margem-borda px da borda interna do recorte (borda que
    nao e a da imagem);
  - CORTADA: chega. O talhao continua fora do recorte. A margem nao pode ser 1-2 px:
    a mascara do modelo costuma parar alguns pixels antes da borda.
 1. Inteiras, da maior confianca para a menor: descarta a que tiver mais de
    --sobreposicao da propria area coberta por uma ja aceita.
 2. Cortadas que ja estao cobertas por uma inteira aceita sao descartadas.
 3. Cortadas restantes (talhao maior que o recorte, 256 m) se agrupam por sobreposicao
    e cada grupo vira a UNIAO das pecas.
 4. Sobreposicao residual entre o resultado e resolvida em favor da maior confianca.
Depois: remove buraco menor que --max-buraco-m2, descarta poligono menor que
--min-area-m2 e simplifica por Douglas-Peucker (--simplificar, em metros).

Saida: GeoPackage com id, confianca, cortado (1 = veio de uniao de pecas) e area_ha.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comum import Ortofoto, caminho, grade  # noqa: E402


def mascara_para_poligono(mask, transform):
    """Maior poligono da mascara binaria, em coordenadas do mapa."""
    from rasterio.features import shapes
    from shapely.geometry import shape
    pols = [shape(g) for g, v in shapes(mask.astype("uint8"), mask=mask, transform=transform)
            if v == 1]
    return max(pols, key=lambda p: p.area) if pols else None


def deteccoes(orto, modelo, tile, passo, conf, batch, half, min_valido, device, margem):
    """Roda o modelo na grade e devolve lista de (poligono, confianca, cortado)."""
    import cv2
    from shapely.geometry import box

    W, H = orto.width, orto.height
    pos = [(x, y) for y in grade(H, tile, passo) for x in grade(W, tile, passo)]
    saida, fila = [], []

    def processar(fila):
        imgs = [cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) for rgb, *_ in fila]
        res = modelo.predict(imgs, imgsz=tile, conf=conf, half=half, retina_masks=True,
                             device=device, verbose=False)
        for (rgb, ok, x, y), r in zip(fila, res):
            if r.masks is None or len(r.masks) == 0:
                continue
            t = orto.transform_recorte(x, y)
            m = margem  # px: a mascara do modelo para alguns px antes da borda
            borda_int = np.zeros((tile, tile), dtype=bool)
            if x > 0:
                borda_int[:, :m] = True
            if y > 0:
                borda_int[:m, :] = True
            if x + tile < W:
                borda_int[:, -m:] = True
            if y + tile < H:
                borda_int[-m:, :] = True
            masks = r.masks.data.cpu().numpy() > 0.5
            confs = r.boxes.conf.cpu().numpy()
            for mk, c in zip(masks, confs):
                mk &= ok  # nada fora da area valida do voo
                if mk.sum() < 64:
                    continue
                p = mascara_para_poligono(mk, t)
                if p is None:
                    continue
                saida.append((p.buffer(0), float(c), bool((mk & borda_int).any())))

    from tqdm import tqdm
    for x, y in tqdm(pos, desc="recortes"):
        rgb, ok = orto.ler(x, y, tile)
        if ok.mean() < min_valido:
            continue
        fila.append((rgb, ok, x, y))
        if len(fila) == batch:
            processar(fila)
            fila = []
    if fila:
        processar(fila)
    return saida


def juntar(dets, limiar):
    from shapely import STRtree
    from shapely.ops import unary_union

    inteiras = sorted([d for d in dets if not d[2]], key=lambda d: -d[1])
    cortadas = [d for d in dets if d[2]]

    aceitas = []
    for p, c, _ in inteiras:
        if any(p.intersection(q).area > limiar * p.area for q, *_ in aceitas):
            continue
        aceitas.append((p, c, 0))

    if aceitas:
        arv = STRtree([q for q, *_ in aceitas])
        resto = []
        for p, c, _ in cortadas:
            viz = arv.query(p)
            if any(p.intersection(aceitas[i][0]).area > limiar * p.area for i in viz):
                continue
            resto.append((p, c))
    else:
        resto = [(p, c) for p, c, _ in cortadas]

    # agrupa pecas cortadas por sobreposicao (uniao-busca)
    pai = list(range(len(resto)))

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    if resto:
        arv = STRtree([p for p, _ in resto])
        for i, (p, _) in enumerate(resto):
            for j in arv.query(p):
                if j <= i:
                    continue
                q = resto[j][0]
                if p.intersection(q).area > 0.3 * min(p.area, q.area):
                    pai[raiz(i)] = raiz(j)
    grupos = {}
    for i in range(len(resto)):
        grupos.setdefault(raiz(i), []).append(i)
    for idx in grupos.values():
        u = unary_union([resto[i][0] for i in idx])
        aceitas.append((u, max(resto[i][1] for i in idx), 1))

    # sobreposicao residual: quem tem mais confianca fica com a area
    aceitas.sort(key=lambda d: -d[1])
    final, ocupado = [], None
    for p, c, cort in aceitas:
        if ocupado is not None:
            p = p.difference(ocupado)
        if p.is_empty:
            continue
        final.append((p, c, cort))
        ocupado = p if ocupado is None else ocupado.union(p)
    return final


def limpar(p, max_buraco, tol):
    from shapely.geometry import MultiPolygon, Polygon
    pecas = getattr(p, "geoms", [p])
    out = []
    for q in pecas:
        if q.geom_type != "Polygon":
            continue
        furos = [h for h in q.interiors if Polygon(h).area >= max_buraco]
        q = Polygon(q.exterior, furos)
        if tol > 0:
            q = q.simplify(tol, preserve_topology=True)
        if not q.is_empty:
            out.append(q)
    if not out:
        return None
    return out[0] if len(out) == 1 else MultiPolygon(out)


def main():
    ap = argparse.ArgumentParser(description="Inferencia do modelo ajustado (recortes de 1024).")
    ap.add_argument("imagem")
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--saida", default=None,
                    help="GeoPackage de saida; padrao data/processed/<imagem>_ft.gpkg")
    ap.add_argument("--gsd", type=float, default=0.25)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--passo", type=float, default=0.5, help="fracao do tile entre recortes")
    ap.add_argument("--conf", type=float, default=0.15, help="confianca minima (DA: 0,15)")
    ap.add_argument("--sobreposicao", type=float, default=0.5,
                    help="fracao da area acima da qual duas deteccoes sao o mesmo talhao")
    ap.add_argument("--min-area-m2", type=float, default=1000)
    ap.add_argument("--max-buraco-m2", type=float, default=2000)
    ap.add_argument("--simplificar", type=float, default=1.0, help="tolerancia em metros")
    ap.add_argument("--min-valido", type=float, default=0.05)
    ap.add_argument("--margem-borda", type=int, default=16,
                    help="px da borda interna do recorte: mascara que chega a essa distancia "
                         "conta como CORTADA. Com 2 px, pedacos cortados passavam por inteiros")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    import geopandas as gpd
    from ultralytics import YOLO

    img = caminho(a.imagem)
    saida = caminho(a.saida) if a.saida else os.path.join(
        caminho("data/processed"), os.path.splitext(os.path.basename(img))[0] + "_ft.gpkg")
    modelo = YOLO(caminho(a.pesos))
    half = a.device != "cpu"

    with Ortofoto(img, a.gsd) as orto:
        print(f"imagem {orto.width} x {orto.height} px a {a.gsd} m ({orto.crs})")
        passo = max(1, int(round(a.tile * a.passo)))
        dets = deteccoes(orto, modelo, a.tile, passo, a.conf, a.batch, half,
                         a.min_valido, a.device, a.margem_borda)
        crs = orto.crs
    n_cort = sum(1 for d in dets if d[2])
    print(f"deteccoes brutas: {len(dets)} ({n_cort} cortadas na borda do recorte)")

    final = juntar(dets, a.sobreposicao)
    linhas = []
    for p, c, cort in final:
        p = limpar(p, a.max_buraco_m2, a.simplificar)
        if p is None or p.area < a.min_area_m2:
            continue
        linhas.append({"confianca": round(c, 3), "cortado": cort,
                       "area_ha": round(p.area / 1e4, 3), "geometry": p})
    g = gpd.GeoDataFrame(linhas, geometry="geometry", crs=crs)
    g.insert(0, "id", range(1, len(g) + 1))
    os.makedirs(os.path.dirname(saida), exist_ok=True)
    g.to_file(saida, layer="fields", driver="GPKG")
    print(f"{len(g)} talhoes, {g['area_ha'].sum():.1f} ha -> {saida}")


if __name__ == "__main__":
    main()
