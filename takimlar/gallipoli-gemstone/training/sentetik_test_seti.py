#!/usr/bin/env python3
"""GEÇİCİ sentetik test seti üretir (gerçek etiketli D435i verisi gelene kadar).

Şematik iç mekân sahneleri çizer: perspektifli zemin, duvarlar/tavan, kapı, mobilya kutuları,
eşya/engel ve basit bir insan silüeti (kişisel veri yok). Maskeler sınıf indeksli tek kanallı
8 bit PNG'dir; sınıf sınırlarında 2 piksellik bir şerit 255 (yok sayılan) yapılır.

Kullanım:
  python3 training/sentetik_test_seti.py --cikti test-seti --adet 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

SINIFLAR = ("zemin", "duvar_yapi", "kapi", "mobilya", "insan", "esya_engel")
ZEMIN, DUVAR, KAPI, MOBILYA, INSAN, ESYA = range(6)
G, Y = 640, 480


def _renk(rng: np.random.Generator, taban: tuple[int, int, int], oynama: int = 25) -> tuple[int, int, int]:
    return tuple(int(np.clip(c + rng.integers(-oynama, oynama + 1), 0, 255)) for c in taban)


def sahne_ciz(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(BGR görüntü, maske) üretir."""
    goruntu = np.zeros((Y, G, 3), np.uint8)
    maske = np.full((Y, G), DUVAR, np.uint8)

    # Duvar + tavan (duvar_yapi), hafif dikey renk geçişi
    duvar = np.array(_renk(rng, (190, 200, 205)), np.float32)
    gecis = np.linspace(0.85, 1.05, Y, dtype=np.float32)[:, None, None]
    goruntu[:] = np.clip(duvar * gecis, 0, 255).astype(np.uint8)

    # Zemin: ufuk çizgisinden aşağı perspektifli yamuk
    ufuk = int(rng.integers(220, 300))
    sol_ust, sag_ust = int(rng.integers(120, 220)), int(rng.integers(420, 520))
    zemin_tum = np.array([[0, ufuk + 40], [sol_ust, ufuk], [sag_ust, ufuk], [G - 1, ufuk + 40], [G - 1, Y - 1], [0, Y - 1]], np.int32)
    cv2.fillPoly(goruntu, [zemin_tum], _renk(rng, (90, 110, 140)))
    cv2.fillPoly(maske, [zemin_tum], ZEMIN)

    # Kapı: duvarda dikdörtgen, alt kenarı zemine yakın
    kx = int(rng.integers(40, G - 160))
    kg, ky = int(rng.integers(80, 120)), int(rng.integers(60, 110))
    cv2.rectangle(goruntu, (kx, ky), (kx + kg, ufuk + 30), _renk(rng, (40, 80, 120)), -1)
    cv2.rectangle(maske, (kx, ky), (kx + kg, ufuk + 30), KAPI, -1)
    cv2.circle(goruntu, (kx + kg - 12, (ky + ufuk) // 2 + 20), 4, (30, 200, 220), -1)

    # Mobilya: 1-3 kutu (masa/dolap), önden ve üstten iki yüz
    for _ in range(int(rng.integers(1, 4))):
        x, w = int(rng.integers(0, G - 150)), int(rng.integers(90, 200))
        alt = int(rng.integers(ufuk + 60, Y - 10))
        h = int(rng.integers(60, 160))
        renk = _renk(rng, (60, 90, 130), 40)
        cv2.rectangle(goruntu, (x, alt - h), (x + w, alt), renk, -1)
        ust = np.array([[x, alt - h], [x + w, alt - h], [x + w + 25, alt - h - 18], [x + 25, alt - h - 18]], np.int32)
        cv2.fillPoly(goruntu, [ust], tuple(min(255, c + 35) for c in renk))
        cv2.rectangle(maske, (x, alt - h), (x + w, alt), MOBILYA, -1)
        cv2.fillPoly(maske, [ust], MOBILYA)

    # Eşya/engel: zeminde birkaç küçük kutu/moloz parçası
    for _ in range(int(rng.integers(2, 5))):
        cx, cy = int(rng.integers(20, G - 20)), int(rng.integers(ufuk + 50, Y - 10))
        r = int(rng.integers(10, 30))
        noktalar = (np.array([cx, cy]) + rng.integers(-r, r + 1, (6, 2))).astype(np.int32)
        govde = cv2.convexHull(noktalar)
        cv2.fillPoly(goruntu, [govde], _renk(rng, (50, 50, 60), 40))
        cv2.fillPoly(maske, [govde], ESYA)

    # İnsan silüeti: baş + gövde + bacaklar (şematik)
    if rng.random() < 0.7:
        px = int(rng.integers(80, G - 80))
        ayak = int(rng.integers(ufuk + 80, Y - 5))
        boy = int(rng.integers(150, 230))
        renk = _renk(rng, (60, 60, 160), 50)
        bas = (px, ayak - boy + 14)
        cv2.circle(goruntu, bas, 14, (120, 150, 190), -1)
        cv2.circle(maske, bas, 14, INSAN, -1)
        govde = (px - 22, ayak - boy + 30, px + 22, ayak - boy // 2 + 10)
        cv2.rectangle(goruntu, govde[:2], govde[2:], renk, -1)
        cv2.rectangle(maske, govde[:2], govde[2:], INSAN, -1)
        for dx in (-14, 6):
            cv2.rectangle(goruntu, (px + dx, govde[3]), (px + dx + 8, ayak), (50, 40, 40), -1)
            cv2.rectangle(maske, (px + dx, govde[3]), (px + dx + 8, ayak), INSAN, -1)

    # Hafif gürültü ve bulanıklık (gerçekçi görünmesi için değil, aşırı keskin kenarlar olmasın diye)
    gurultu = rng.normal(0, 3, goruntu.shape).astype(np.int16)
    goruntu = np.clip(goruntu.astype(np.int16) + gurultu, 0, 255).astype(np.uint8)
    goruntu = cv2.GaussianBlur(goruntu, (3, 3), 0)

    # Sınıf sınırlarında 2 piksellik yok sayılan şerit
    kenar = cv2.morphologyEx(maske, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    maske[kenar] = 255
    return goruntu, maske


def main() -> None:
    a = argparse.ArgumentParser(description="GEÇİCİ sentetik segmentasyon test seti üretir.")
    a.add_argument("--cikti", type=Path, default=Path(__file__).resolve().parent.parent / "test-seti")
    a.add_argument("--adet", type=int, default=8)
    a.add_argument("--tohum", type=int, default=2026)
    ayarlar = a.parse_args()
    rng = np.random.default_rng(ayarlar.tohum)
    (ayarlar.cikti / "goruntuler").mkdir(parents=True, exist_ok=True)
    (ayarlar.cikti / "maskeler").mkdir(parents=True, exist_ok=True)
    (ayarlar.cikti / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
    for i in range(1, ayarlar.adet + 1):
        goruntu, maske = sahne_ciz(rng)
        ad = f"sentetik_{i:03d}"
        cv2.imwrite(str(ayarlar.cikti / "goruntuler" / f"{ad}.jpg"), goruntu, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(ayarlar.cikti / "maskeler" / f"{ad}.png"), maske)
    print(f"{ayarlar.adet} sentetik örnek yazıldı (GEÇİCİ): {ayarlar.cikti}")


if __name__ == "__main__":
    main()
