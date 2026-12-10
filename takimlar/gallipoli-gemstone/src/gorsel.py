"""Görselleştirme yardımcıları: sınıf haritasını renklendirme, bindirme, yan yana dizme."""

from __future__ import annotations

import cv2
import numpy as np

from .ayarlar import RENKLER, SINIF_SAYISI

_BGR = RENKLER[:, ::-1].copy()
_LUT = np.zeros((256, 3), np.uint8)  # 255 (yok sayılan) ve tanımsız değerler siyah
_LUT[:SINIF_SAYISI] = _BGR


def renklendir(harita: np.ndarray) -> np.ndarray:
    """HxW sınıf haritasından HxWx3 BGR renkli görüntü."""
    return _LUT[harita.astype(np.uint8)]


def bindir(goruntu: np.ndarray, harita: np.ndarray, alfa: float = 0.5) -> np.ndarray:
    """Renkli sınıf haritasını BGR görüntünün üzerine yarı saydam bindirir."""
    return cv2.addWeighted(goruntu, 1.0 - alfa, renklendir(harita), alfa, 0.0)


def yan_yana(*goruntuler: np.ndarray, yukseklik: int = 240) -> np.ndarray:
    """Görüntüleri aynı yüksekliğe getirip yatay birleştirir (gri olanlar BGR'ye çevrilir)."""
    parcalar = []
    for g in goruntuler:
        if g.ndim == 2:
            g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        genislik = max(1, round(g.shape[1] * yukseklik / g.shape[0]))
        parcalar.append(cv2.resize(g, (genislik, yukseklik), interpolation=cv2.INTER_NEAREST))
    return np.hstack(parcalar)
