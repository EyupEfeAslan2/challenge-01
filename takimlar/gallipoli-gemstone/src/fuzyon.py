"""Pozlu RGB-D kareleri ve sınıf haritalarından 3B semantik voksel harita ve 2B occupancy grid.

Voksel harita seyrek tutulur: sıralı int64 voksel anahtarları + (N, C) sınıf oyları. Her kare
vektörize işlenir (np.unique, searchsorted, np.add.at); Python döngüsü yoktur. 5 cm voksel ile
20x20x4 m'lik yoğun bir ızgara 150 MB'ı aşacağı için seyrek yapı seçildi (docs/kararlar.md).

Dünya çerçevesi odometrinin çerçevesidir (ilk kamera; y aşağı). Occupancy grid x-z düzlemindedir:
  - kazanan sınıfı zemin olan vokseller -> boş (254)
  - zemin üstünde [engel_alt, engel_ust] yüksekliğindeki diğer vokseller -> dolu (0)
  - bilinmeyen -> 205 (ROS map_server kuralı)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .ayarlar import RENKLER, SINIF_SAYISI, YOK_SAYILAN, ZEMIN
from .veri import IcParametreler

log = logging.getLogger(__name__)

_BIT = 19  # 3 x 19 = 57 bit; sınıf sayısıyla (x6) çarpım da int64 içinde kalır (±13 km @ 5 cm)
_KAYMA = 1 << (_BIT - 1)
_MASKE = (1 << _BIT) - 1
BOS, DOLU, BILINMEYEN = 254, 0, 205


def _paketle(ijk: np.ndarray) -> np.ndarray:
    k = ijk.astype(np.int64) + _KAYMA
    return (k[:, 0] << (2 * _BIT)) | (k[:, 1] << _BIT) | k[:, 2]


def _ac(anahtar: np.ndarray) -> np.ndarray:
    return np.stack([(anahtar >> (2 * _BIT)) & _MASKE, (anahtar >> _BIT) & _MASKE, anahtar & _MASKE], 1) - _KAYMA


@dataclass
class FuzyonAyar:
    voksel: float = 0.05  # metre
    adim_px: int = 4  # her kaçıncı piksel kullanılsın (640x480 -> 160x120 nokta)
    en_az_derinlik: float = 0.2
    en_fazla_derinlik: float = 4.0  # D435i derinlik gürültüsü uzakta hızla artıyor
    en_az_oy: int = 2  # bu kadar gözlemden az alan voksel haritada sayılmaz
    engel_alt: float = 0.10  # zeminden yükseklik, metre
    engel_ust: float = 1.80


class SemantikHarita:
    def __init__(self, ayar: FuzyonAyar | None = None) -> None:
        self.ayar = ayar or FuzyonAyar()
        self.anahtarlar = np.zeros(0, np.int64)  # sıralı
        self.oylar = np.zeros((0, SINIF_SAYISI), np.uint32)

    def __len__(self) -> int:
        return len(self.anahtarlar)

    # ------------------------------------------------------------------ füzyon

    def noktalar(self, derinlik_m: np.ndarray, sinif: np.ndarray, ic: IcParametreler, poz: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
        """Seyreltilmiş pikselleri dünya noktalarına çevirir: ((N,3), (N,) sınıf)."""
        a = self.ayar
        if sinif.shape != derinlik_m.shape:
            sinif = cv2.resize(sinif, (derinlik_m.shape[1], derinlik_m.shape[0]), interpolation=cv2.INTER_NEAREST)
        oran = derinlik_m.shape[1] / ic.genislik  # derinlik farklı çözünürlükteyse iç parametreleri ölçekle
        fx, fy, cx, cy = ic.fx * oran, ic.fy * oran, (ic.cx + 0.5) * oran - 0.5, (ic.cy + 0.5) * oran - 0.5
        v, u = np.mgrid[0:derinlik_m.shape[0]:a.adim_px, 0:derinlik_m.shape[1]:a.adim_px]
        z = derinlik_m[v, u]
        s = sinif[v, u]
        gecerli = (z > a.en_az_derinlik) & (z < a.en_fazla_derinlik) & (s != YOK_SAYILAN) & (s < SINIF_SAYISI)
        z, u, v, s = z[gecerli], u[gecerli], v[gecerli], s[gecerli]
        kamera = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], 1)
        dunya = kamera @ poz[:3, :3].T + poz[:3, 3]
        return dunya, s.astype(np.int64)

    def isle(self, derinlik_m: np.ndarray, sinif: np.ndarray, ic: IcParametreler, poz: np.ndarray) -> int:
        """Bir kareyi haritaya işler; işlenen nokta sayısını döndürür."""
        dunya, s = self.noktalar(derinlik_m, sinif, ic, poz)
        if len(s) == 0:
            return 0
        anahtar = _paketle(np.floor(dunya / self.ayar.voksel))
        # Aynı kare içinde (voksel, sınıf) çiftlerini say
        cift, sayi = np.unique(anahtar * SINIF_SAYISI + s, return_counts=True)
        a_yeni, s_yeni = cift // SINIF_SAYISI, cift % SINIF_SAYISI
        # Haritada olmayan voksel anahtarlarını ekle (sıralı kalacak şekilde)
        benzersiz = np.unique(a_yeni)
        konum = np.searchsorted(self.anahtarlar, benzersiz)
        var = (konum < len(self.anahtarlar)) & (self.anahtarlar[np.minimum(konum, len(self.anahtarlar) - 1)] == benzersiz) \
            if len(self.anahtarlar) else np.zeros(len(benzersiz), bool)
        yeni = benzersiz[~var]
        if len(yeni):
            yer = np.searchsorted(self.anahtarlar, yeni)
            self.anahtarlar = np.insert(self.anahtarlar, yer, yeni)
            self.oylar = np.insert(self.oylar, yer, 0, axis=0)
        satir = np.searchsorted(self.anahtarlar, a_yeni)
        np.add.at(self.oylar, (satir, s_yeni), sayi.astype(np.uint32))
        return int(len(s))

    # ------------------------------------------------------------------ çıktılar

    def vokseller(self) -> tuple[np.ndarray, np.ndarray]:
        """En az `en_az_oy` gözlemli voksellerin merkezleri (N,3) ve kazanan sınıfları (N,)."""
        toplam = self.oylar.sum(1)
        secili = toplam >= self.ayar.en_az_oy
        merkez = (_ac(self.anahtarlar[secili]) + 0.5) * self.ayar.voksel
        return merkez, np.argmax(self.oylar[secili], axis=1)

    def occupancy_grid(self) -> tuple[np.ndarray, dict]:
        """2B occupancy grid (uint8, satır = z, sütun = x) ve meta bilgisi (orijin, çözünürlük)."""
        a = self.ayar
        merkez, sinif = self.vokseller()
        if len(merkez) == 0:
            return np.full((1, 1), BILINMEYEN, np.uint8), {"cozunurluk_m": a.voksel, "orijin_xz_m": [0.0, 0.0]}
        zemin = sinif == ZEMIN
        if zemin.any():
            zemin_y = float(np.median(merkez[zemin, 1]))
        else:
            zemin_y = float(np.percentile(merkez[:, 1], 98))
            log.warning("Haritada zemin vokseli yok; zemin yüksekliği tahmin edildi (y=%.2f)", zemin_y)
        yukseklik = zemin_y - merkez[:, 1]  # y aşağı baktığı için
        engel = ~zemin & (yukseklik >= a.engel_alt) & (yukseklik <= a.engel_ust)

        ij = np.floor(merkez[:, [0, 2]] / a.voksel).astype(np.int64)
        en_kucuk = ij.min(0)
        ij -= en_kucuk
        boyut = ij.max(0) + 1
        grid = np.full((boyut[1], boyut[0]), BILINMEYEN, np.uint8)
        grid[ij[zemin, 1], ij[zemin, 0]] = BOS
        grid[ij[engel, 1], ij[engel, 0]] = DOLU  # dolu, boşu ezer
        meta = {
            "cozunurluk_m": a.voksel,
            "orijin_xz_m": [float(en_kucuk[0] * a.voksel), float(en_kucuk[1] * a.voksel)],
            "zemin_y_m": zemin_y,
            "eksenler": "sütun = dünya x, satır = dünya z (ilk kamera çerçevesi)",
            "degerler": {"bos": BOS, "dolu": DOLU, "bilinmeyen": BILINMEYEN},
        }
        return grid, meta

    def kaydet(self, dizin: Path, ad: str = "harita") -> None:
        """occupancy PNG + meta JSON + renkli voksel PLY yazar."""
        dizin.mkdir(parents=True, exist_ok=True)
        grid, meta = self.occupancy_grid()
        cv2.imwrite(str(dizin / f"{ad}_occupancy.png"), grid)
        (dizin / f"{ad}_occupancy.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        merkez, sinif = self.vokseller()
        ply_yaz(dizin / f"{ad}_vokseller.ply", merkez, RENKLER[sinif])


def ply_yaz(yol: Path, noktalar: np.ndarray, renkler: np.ndarray) -> None:
    """İkili (little-endian) PLY nokta bulutu yazar."""
    tip = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    veri = np.empty(len(noktalar), tip)
    veri["x"], veri["y"], veri["z"] = noktalar[:, 0], noktalar[:, 1], noktalar[:, 2]
    veri["r"], veri["g"], veri["b"] = renkler[:, 0], renkler[:, 1], renkler[:, 2]
    baslik = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(veri)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(yol, "wb") as dosya:
        dosya.write(baslik.encode("ascii"))
        dosya.write(veri.tobytes())
