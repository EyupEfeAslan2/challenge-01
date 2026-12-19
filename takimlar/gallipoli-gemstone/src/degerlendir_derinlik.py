"""test-seti/ üzerinde derinlik modelini değerlendirir ve sonuc.json yazar.

    python3 -m src.degerlendir_derinlik --model model/<ad>.onnx --test-seti test-seti --cikti /tmp/cikti

Test seti: girdi/<ad>.png (8 bit RGB) ve aynı boyutta hedef/<ad>.png (16 bit, milimetre,
0 = ölçüm yok; D435i derinliği renge hizalanmış). Metrikler kare başına hesaplanıp ortalanır.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .ayarlar import MODEL_DIZINI
from .derinlik import TIDL, DerinlikTahmini, derinlik_metrikleri

log = logging.getLogger("degerlendir_derinlik")


def _renklendir(d: np.ndarray, en_fazla: float) -> np.ndarray:
    renk = cv2.applyColorMap((np.clip(d / en_fazla, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    renk[d <= 0] = 0
    return renk


def degerlendir(model: DerinlikTahmini, test_seti: Path, cikti: Path, isinma: int = 5,
                ornek_gorsel: int = 6, en_fazla: float = 10.0) -> dict:
    girdiler = sorted((test_seti / "girdi").glob("*.png"))
    if not girdiler:
        raise SystemExit(f"örnek yok: {test_seti / 'girdi'}")
    cikti.mkdir(parents=True, exist_ok=True)
    (cikti / "ornekler").mkdir(exist_ok=True)
    metrikler: list[dict[str, float]] = []
    gecikme: list[float] = []
    model_ms: list[float] = []
    for sira, yol in enumerate(girdiler):
        bgr = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        ham = cv2.imread(str(test_seti / "hedef" / yol.name), cv2.IMREAD_UNCHANGED)
        if bgr is None or ham is None:
            raise SystemExit(f"girdi ya da hedef okunamadı: {yol.name}")
        if ham.dtype != np.uint16 or ham.shape != bgr.shape[:2]:
            raise SystemExit(f"hedef 16 bit, tek kanallı ve girdiyle aynı boyutta olmalı: {yol.name}")
        gercek = ham.astype(np.float32) / 1000.0
        if sira == 0:
            for _ in range(isinma):  # ilk çağrılar yavaştır; süreye katılmaz
                model.tahmin(bgr)
        t0 = time.perf_counter()
        tensor = model.on_isle(bgr)
        t1 = time.perf_counter()
        ham_cikis = model.ham_cikarim(tensor)
        t2 = time.perf_counter()
        tahmin = model.son_isle(ham_cikis, bgr.shape[:2])
        t3 = time.perf_counter()
        gecikme.append((t3 - t0) * 1000)
        model_ms.append((t2 - t1) * 1000)
        m = derinlik_metrikleri(tahmin, gercek, en_fazla=en_fazla)
        if m is None:
            log.warning("%s: geçerli derinlik pikseli yok, metriğe katılmadı", yol.name)
        else:
            metrikler.append(m)
        if sira < ornek_gorsel:
            gorsel = np.hstack([bgr, _renklendir(gercek, en_fazla), _renklendir(tahmin, en_fazla)])
            cv2.imwrite(str(cikti / "ornekler" / f"{yol.stem}.jpg"), gorsel)
    if not metrikler:
        raise SystemExit("hiçbir örnekte geçerli derinlik yok")
    ort = {k: float(np.mean([m[k] for m in metrikler])) for k in metrikler[0]}
    ek = {k: round(v, 4) for k, v in ort.items() if k != "rmse_m"}
    ek["model_ort_ms"] = round(float(np.mean(model_ms)), 2)
    ek["tidl"] = 1.0 if model.saglayici == TIDL else 0.0
    return {
        "metrik_adi": "RMSE (m)",
        "metrik_degeri": round(ort["rmse_m"], 4),
        "fps": round(1000.0 / float(np.mean(gecikme)), 2),
        "gecikme_ort_ms": round(float(np.mean(gecikme)), 2),
        "gecikme_p95_ms": round(float(np.percentile(gecikme, 95)), 2),
        "ornek_sayisi": len(metrikler),
        "ek_metrikler": ek,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    a = argparse.ArgumentParser(description="Derinlik modeli değerlendirmesi")
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--test-seti", type=Path, required=True)
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--tidl-artifact", type=Path, default=MODEL_DIZINI / "tidl_artifacts")
    a.add_argument("--cpu", action="store_true", help="TIDL olsa bile yalnızca CPU kullan")
    a.add_argument("--en-fazla", type=float, default=10.0, help="metriğe katılan en büyük derinlik (m)")
    p = a.parse_args(argv)
    model = DerinlikTahmini(p.model, p.tidl_artifact, cpu_zorla=p.cpu)
    sonuc = degerlendir(model, p.test_seti, p.cikti, en_fazla=p.en_fazla)
    (p.cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info("%s", sonuc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
