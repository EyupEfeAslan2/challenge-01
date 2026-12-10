#!/usr/bin/env python3
"""ONNX modelini TIDL (C7x-MMA) için derler ve artifact klasörü üretir.

!! DENENMEDİ !! Bu betik bir x86 Ubuntu bilgisayarda, TI edgeai-tidl-tools'un SDK 11.0'a uyan
sürümü kurulu ve ortam değişkenleri (TIDL_TOOLS_PATH, SOC=am67a) ayarlıyken çalışacak şekilde,
edgeai-tidl-tools examples/osrt_python/ort örneklerindeki derleme akışına göre yazıldı. Proje
ekibinin kurulu bir edgeai-tidl-tools ortamında denenmesi ve seçeneklerin SDK 11.0 belgesiyle
karşılaştırılması gerekir (docs/kartta-dogrula.md).

Kalibrasyon için EĞİTİM verisinden görüntüler kullanın; test-seti/ kullanmayın.

  python3 training/tidl_derle.py --model model/seg_argmax.onnx \\
      --kalibrasyon /yol/egitim_goruntuleri --cikti model/tidl_artifacts

Çıkan klasör kartta model/tidl_artifacts/ altına konur (ya da HuggingFace'ten indir.txt ile iner);
src/segmentasyon.py bu klasörü bulursa TIDLExecutionProvider'ı kullanır.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.segmentasyon import Segmentasyon  # noqa: E402  (aynı ön işleme)


def main() -> int:
    a = argparse.ArgumentParser(description="ONNX -> TIDL artifact derlemesi (PC, edgeai-tidl-tools)")
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--kalibrasyon", type=Path, required=True, help="eğitim görüntüleri klasörü")
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--kare", type=int, default=20, help="kalibrasyon görüntüsü sayısı")
    a.add_argument("--yineleme", type=int, default=5, help="kalibrasyon yinelemesi")
    a.add_argument("--bit", type=int, choices=(8, 16), default=8, help="tensor_bits")
    a.add_argument("--reddet", default="", help="CPU'da kalacak işlem türleri, ör. 'ArgMax'")
    ayar = a.parse_args()

    araclar = os.environ.get("TIDL_TOOLS_PATH")
    if not araclar:
        print("HATA: TIDL_TOOLS_PATH tanımlı değil (edgeai-tidl-tools kurulumuna bakın)", file=sys.stderr)
        return 2
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        print("HATA: bu onnxruntime TIDLCompilationProvider içermiyor (TI'ın onnxruntime'ı gerekli)", file=sys.stderr)
        return 2

    ayar.cikti.mkdir(parents=True, exist_ok=True)
    secenekler = {
        "tidl_tools_path": araclar,
        "artifacts_folder": str(ayar.cikti),
        "tensor_bits": ayar.bit,
        "accuracy_level": 1,
        "debug_level": 0,
        "max_num_subgraphs": 16,
        "deny_list": ayar.reddet,
        "advanced_options:calibration_frames": ayar.kare,
        "advanced_options:calibration_iterations": ayar.yineleme,
    }
    goruntuler = sorted(p for p in ayar.kalibrasyon.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))[: ayar.kare]
    if len(goruntuler) < ayar.kare:
        print(f"UYARI: yalnızca {len(goruntuler)} kalibrasyon görüntüsü bulundu", file=sys.stderr)

    oturum = ort.InferenceSession(
        str(ayar.model), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[secenekler, {}], sess_options=ort.SessionOptions(),
    )
    giris = oturum.get_inputs()[0].name
    for yol in goruntuler:  # derleme, kalibrasyon kareleri çalıştırıldıkça yapılır
        oturum.run(None, {giris: Segmentasyon.on_isle(cv2.imread(str(yol), cv2.IMREAD_COLOR))})
    print(f"Artifact'lar yazıldı: {ayar.cikti} ({len(list(ayar.cikti.iterdir()))} dosya)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
