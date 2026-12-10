"""Projenin her yerinde kullanılan sabitler: sınıflar, model arayüzü, renkler."""

from __future__ import annotations

from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
MODEL_DIZINI = TAKIM_DIZINI / "model"

# Sınıf sırası modelin çıkış indeksleriyle ve test-seti/siniflar.txt ile aynıdır.
SINIFLAR: tuple[str, ...] = ("zemin", "duvar_yapi", "kapi", "mobilya", "insan", "esya_engel")
SINIF_SAYISI = len(SINIFLAR)
YOK_SAYILAN = 255  # Maskede bu değeri taşıyan pikseller metriğe katılmaz.
ZEMIN = SINIFLAR.index("zemin")

# Model arayüzü (training/egitim_v1_nyu.ipynb ile aynı)
GIRIS_ADI = "giris"
GIRIS_Y, GIRIS_G = 256, 320  # yükseklik, genişlik
ORTALAMA = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet, 0-1 ölçeğinde
SAPMA = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Görselleştirme renkleri (RGB), defterdeki renklerle aynı
RENKLER = np.array(
    [[128, 64, 128], [70, 70, 70], [250, 170, 30], [0, 130, 180], [220, 20, 60], [107, 142, 35]],
    dtype=np.uint8,
)
