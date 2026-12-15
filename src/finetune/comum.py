# -*- coding: utf-8 -*-
"""
Funcoes compartilhadas pelo preparo do dataset e pela inferencia do fine-tuning.

O ponto central e que o recorte visto no TREINO e o recorte visto na INFERENCIA saiam
exatamente do mesmo codigo: mesma reamostragem, mesma ordem de bandas, mesma regra de
pixel invalido. Qualquer diferenca aqui vira queda de desempenho silenciosa.

Convencoes
----------
- Imagem trabalhada sempre em CRS projetado (metros). Se a ortofoto vier em graus
  (EPSG:4326, caso das ortofotos originais do drone), ela e reprojetada para a zona UTM
  do seu centro.
- Reamostragem por MEDIA ao reduzir resolucao (5 cm -> 25 cm): o pixel de saida e a
  media do que ele cobre, sem serrilhado.
- Pixel invalido (fora do voo) vira preto puro (0,0,0), que e a mesma regra do
  Delineate Anything (nodata_value: [0, 0, 0] nas nossas configs).
- Os arrays saem em RGB. Quem grava PNG grava RGB; o ultralytics le o PNG com OpenCV e
  o modelo recebe BGR -- igual ao que o delineate.py entrega com bands: [3, 2, 1].
  Na inferencia, o array em memoria vai direto para o modelo, entao la ele precisa ser
  convertido para BGR antes (ver inferir.py).
"""
import os
import contextlib

import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from rasterio.windows import Window

PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def caminho(p):
    """Caminho relativo parte da raiz do projeto."""
    if p is None:
        return None
    return p if os.path.isabs(p) else os.path.join(PROJETO, p)


def crs_metrico(src):
    """CRS de trabalho: o proprio, se ja for projetado; senao a zona UTM do centro."""
    if src.crs is not None and src.crs.is_projected:
        return src.crs
    import geopandas as gpd
    from shapely.geometry import box
    centro = gpd.GeoSeries([box(*src.bounds).centroid], crs=src.crs)
    return centro.estimate_utm_crs()


class Ortofoto:
    """Ortofoto aberta ja no CRS metrico e na resolucao de trabalho.

    Atributos: ds (dataset rasterio, possivelmente um WarpedVRT), crs, transform,
    width, height, gsd.
    """

    def __init__(self, path, gsd):
        self.path = path
        self.gsd = float(gsd)
        self._pilha = contextlib.ExitStack()
        src = self._pilha.enter_context(rasterio.open(path))
        if src.crs is None:
            raise ValueError(f"{path}: raster sem sistema de coordenadas")

        dst_crs = crs_metrico(src)
        mesma_res = (src.crs == dst_crs
                     and abs(abs(src.transform.a) - self.gsd) < 1e-6
                     and abs(abs(src.transform.e) - self.gsd) < 1e-6)
        if mesma_res:
            self.ds = src
        else:
            t, w, h = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=self.gsd)
            self.ds = self._pilha.enter_context(WarpedVRT(
                src, crs=dst_crs, transform=t, width=w, height=h,
                resampling=Resampling.average))

        self.crs = self.ds.crs
        self.transform = self.ds.transform
        self.width, self.height = self.ds.width, self.ds.height

        # Bandas: localiza R, G, B e alpha pela interpretacao de cor; sem ela, 1-2-3(-4).
        ci = list(src.colorinterp)
        def achar(c, padrao):
            return ci.index(c) + 1 if c in ci else padrao
        self.bandas_rgb = [achar(ColorInterp.red, 1), achar(ColorInterp.green, 2),
                           achar(ColorInterp.blue, 3)]
        self.banda_alpha = achar(ColorInterp.alpha, None)
        self.nodata = src.nodata

        # Normalizacao para 0-255 quando a imagem nao for de 8 bits, como no
        # DataAnalyser do Delineate Anything: percentis 1 e 99 dos pixels > 0.
        self.escala = None
        if src.dtypes[self.bandas_rgb[0] - 1] != "uint8":
            f = max(1, max(self.width, self.height) // 2000)
            amostra = self.ds.read(self.bandas_rgb, out_shape=(
                3, max(1, self.height // f), max(1, self.width // f))).astype("float64")
            self.escala = []
            for b in amostra:
                v = b[b > 0]
                p1, p99 = np.percentile(v, (1, 99)) if v.size else (0, 1)
                self.escala.append((p1, max(p99, p1 + 1e-6)))

    def close(self):
        self._pilha.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def ler(self, x, y, tile):
        """Le o recorte [x, x+tile) x [y, y+tile) em pixels da imagem de trabalho.

        Devolve (rgb uint8 [tile, tile, 3], valido bool [tile, tile]). O que cair fora
        da imagem vem preto e invalido (recortes da borda).
        """
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + tile, self.width), min(y + tile, self.height)
        rgb = np.zeros((tile, tile, 3), dtype="uint8")
        valido = np.zeros((tile, tile), dtype=bool)
        if x1 <= x0 or y1 <= y0:
            return rgb, valido

        win = Window(x0, y0, x1 - x0, y1 - y0)
        dados = self.ds.read(self.bandas_rgb, window=win)
        if self.escala is None:
            parte = dados.astype("uint8")
        else:
            parte = np.empty(dados.shape, dtype="uint8")
            for i, (lo, hi) in enumerate(self.escala):
                parte[i] = np.clip(255 * (dados[i] - lo) / (hi - lo), 0, 255)

        ok = np.ones(parte.shape[1:], dtype=bool)
        if self.banda_alpha is not None:
            ok &= self.ds.read(self.banda_alpha, window=win) > 127
        elif self.nodata is not None:
            ok &= ~np.all(dados == self.nodata, axis=0)
        ok &= ~np.all(parte == 0, axis=0)  # preto puro = fora do voo

        parte = np.transpose(parte, (1, 2, 0)).copy()
        parte[~ok] = 0
        dy, dx = y0 - y, x0 - x
        rgb[dy:dy + parte.shape[0], dx:dx + parte.shape[1]] = parte
        valido[dy:dy + ok.shape[0], dx:dx + ok.shape[1]] = ok
        return rgb, valido

    def transform_recorte(self, x, y):
        """Transformacao afim (pixel do recorte -> metros) do recorte que comeca em x, y."""
        return self.transform * rasterio.Affine.translation(x, y)


def grade(tamanho, tile, passo):
    """Posicoes iniciais ao longo de um eixo. A ultima encosta na borda da imagem."""
    if tamanho <= tile:
        return [0]
    pos = list(range(0, tamanho - tile + 1, passo))
    if pos[-1] + tile < tamanho:
        pos.append(tamanho - tile)
    return pos
