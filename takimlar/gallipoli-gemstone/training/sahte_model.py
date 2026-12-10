#!/usr/bin/env python3
"""YALNIZCA TEST İÇİN sahte segmentasyon modeli üretir.

Gerçek model (smp Unet + mobilenet_v2) hazır olana kadar tüm hattı denemek için, aynı arayüze sahip
ama yalnızca birkaç küçük Conv + Resize (+ ArgMax) katmanından oluşan, birkaç KB'lık bir ONNX
dosyası yazar. Ağırlıklar sabit tohumla rastgeledir; tahminleri anlamsızdır, metrik değeri hiçbir
şey ifade etmez.

Arayüz:
  argmax: giriş "giris" [1,3,256,320] float32 -> çıkış "sinif"  [1,1,256,320] int64
  logits: giriş "giris" [1,3,256,320] float32 -> çıkış "logits" [1,6,256,320] float32
Opset 11. Yalnızca `onnx` ve `numpy` gerekir (torch/smp gerekmez).

Kullanım:
  python3 training/sahte_model.py                       # model/sahte_seg_argmax.onnx
  python3 training/sahte_model.py --tur logits          # model/sahte_seg_logits.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

GIRIS_Y, GIRIS_G = 256, 320
SINIF_SAYISI = 6
OPSET = 11
MODEL_DIZINI = Path(__file__).resolve().parent.parent / "model"


def _conv(ad: str, giris: str, cikis: str, w: np.ndarray, b: np.ndarray, adim: int) -> tuple[list, list]:
    """Bir Conv düğümü ve ağırlık başlatıcıları döndürür (padding 'same' benzeri)."""
    k = w.shape[-1]
    dugum = helper.make_node(
        "Conv", [giris, f"{ad}_w", f"{ad}_b"], [cikis], name=ad,
        kernel_shape=[k, k], strides=[adim, adim], pads=[k // 2] * 4,
    )
    return [dugum], [numpy_helper.from_array(w, f"{ad}_w"), numpy_helper.from_array(b, f"{ad}_b")]


def sahte_model_kur(tur: str = "argmax", tohum: int = 0) -> onnx.ModelProto:
    """Sahte modeli bellekte kurar. tur: 'argmax' ya da 'logits'."""
    if tur not in ("argmax", "logits"):
        raise ValueError(f"bilinmeyen tür: {tur}")
    rng = np.random.default_rng(tohum)

    def agirlik(*sekil: int) -> np.ndarray:
        return (rng.standard_normal(sekil) * 0.5).astype(np.float32)

    dugumler: list = []
    baslaticilar: list = []
    # 3 -> 8 kanal, 1/2 çözünürlük
    d, b = _conv("conv1", "giris", "c1", agirlik(8, 3, 3, 3), agirlik(8), 2)
    dugumler += d + [helper.make_node("Relu", ["c1"], ["r1"], name="relu1")]
    baslaticilar += b
    # 8 -> 8 kanal, 1/4 çözünürlük
    d, b = _conv("conv2", "r1", "c2", agirlik(8, 8, 3, 3), agirlik(8), 2)
    dugumler += d + [helper.make_node("Relu", ["c2"], ["r2"], name="relu2")]
    baslaticilar += b
    # 8 -> 6 sınıf skoru (1x1)
    d, b = _conv("siniflayici", "r2", "skor_kucuk", agirlik(SINIF_SAYISI, 8, 1, 1), agirlik(SINIF_SAYISI), 1)
    dugumler += d
    baslaticilar += b
    # En yakın komşuyla 4 kat büyütme (opset 11 Resize: X, roi, scales)
    baslaticilar += [
        numpy_helper.from_array(np.array([], dtype=np.float32), "roi"),
        numpy_helper.from_array(np.array([1, 1, 4, 4], dtype=np.float32), "olcek"),
    ]
    skor_adi = "logits" if tur == "logits" else "skor"
    dugumler.append(helper.make_node(
        "Resize", ["skor_kucuk", "roi", "olcek"], [skor_adi], name="buyut",
        mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor",
    ))

    giris = helper.make_tensor_value_info("giris", TensorProto.FLOAT, [1, 3, GIRIS_Y, GIRIS_G])
    if tur == "argmax":
        dugumler.append(helper.make_node("ArgMax", ["skor"], ["sinif"], name="argmax", axis=1, keepdims=1))
        cikis = helper.make_tensor_value_info("sinif", TensorProto.INT64, [1, 1, GIRIS_Y, GIRIS_G])
    else:
        cikis = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, SINIF_SAYISI, GIRIS_Y, GIRIS_G])

    graf = helper.make_graph(dugumler, f"sahte_seg_{tur}", [giris], [cikis], baslaticilar)
    model = helper.make_model(
        graf, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="gallipoli-gemstone-sahte",
    )
    model.ir_version = 7  # opset 11 ile uyumlu, eski onnxruntime sürümleri de açabilsin
    model.doc_string = "YALNIZCA TEST İÇİN sahte model; ağırlıklar rastgele."
    onnx.checker.check_model(model)
    return model


def main() -> None:
    ayristirici = argparse.ArgumentParser(description="YALNIZCA TEST İÇİN sahte segmentasyon modeli üretir.")
    ayristirici.add_argument("--tur", choices=("argmax", "logits"), default="argmax")
    ayristirici.add_argument("--cikti", type=Path, help="varsayılan: model/sahte_seg_<tur>.onnx")
    ayristirici.add_argument("--tohum", type=int, default=0)
    ayarlar = ayristirici.parse_args()
    cikti = ayarlar.cikti or MODEL_DIZINI / f"sahte_seg_{ayarlar.tur}.onnx"
    cikti.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(sahte_model_kur(ayarlar.tur, ayarlar.tohum), cikti)
    print(f"Sahte model yazıldı (YALNIZCA TEST İÇİN): {cikti} ({cikti.stat().st_size} bayt)")


if __name__ == "__main__":
    main()
