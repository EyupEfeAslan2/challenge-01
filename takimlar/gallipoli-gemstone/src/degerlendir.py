"""test-seti/ üzerinde segmentasyonu çalıştırır, metrikleri hesaplar ve sonuc.json yazar.

degerlendir.sh tarafından çağrılır (takım klasöründen):
    python3 -m src.degerlendir --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI"

Ana metrik: mIoU (docs/kararlar.md). Ek olarak FPS, ortalama ve p95 gecikme (ön işleme + model +
son işleme; ısınma çıkarımları hariç), sınıf bazlı IoU ve piksel doğruluğu. test-seti/sekanslar/
varsa odometri ve ATE adımı da çalışır; yoksa sessizce atlanır.

pyrealsense2'ye bağımlı DEĞİLDİR; yalnızca kayıtlı dosyalarla çalışır.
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

from .ayarlar import SINIF_SAYISI, SINIFLAR, YOK_SAYILAN
from .gorsel import renklendir, yan_yana
from .metrikler import karisiklik_matrisi, miou, piksel_dogrulugu, sinif_iou
from .segmentasyon import TIDL, VARSAYILAN_ARTIFACT_DIZINI, Segmentasyon, varsayilan_model_bul
from .sekans import sekansi_isle
from .veri.kayit import KayitSekansi

log = logging.getLogger("degerlendir")
GORUNTU_UZANTILARI = (".png", ".jpg", ".jpeg")


def ornekleri_bul(test_seti: Path) -> list[tuple[str, Path, Path]]:
    """(stem, görüntü, maske) üçlüleri; maskesi olmayan görüntüler atlanır (uyarıyla)."""
    goruntuler = sorted(p for p in (test_seti / "goruntuler").iterdir() if p.suffix.lower() in GORUNTU_UZANTILARI)
    ornekler = []
    for g in goruntuler:
        m = test_seti / "maskeler" / f"{g.stem}.png"
        if m.is_file():
            ornekler.append((g.stem, g, m))
        else:
            log.warning("Maskesi olmayan görüntü atlandı: %s", g.name)
    return ornekler


def siniflari_denetle(test_seti: Path) -> None:
    yol = test_seti / "siniflar.txt"
    if not yol.is_file():
        log.warning("siniflar.txt yok; model sınıf sırası kullanılıyor: %s", ", ".join(SINIFLAR))
        return
    adlar = [s.strip() for s in yol.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]
    if tuple(adlar) != SINIFLAR:
        raise SystemExit(f"siniflar.txt ({adlar}) modelin sınıf sırasıyla ({list(SINIFLAR)}) aynı değil")


def segmentasyonu_degerlendir(
    seg: Segmentasyon, ornekler: list[tuple[str, Path, Path]], cikti: Path, isinma: int, ornek_gorsel: int
) -> dict:
    km = np.zeros((SINIF_SAYISI, SINIF_SAYISI), np.int64)
    gecikmeler: list[float] = []
    model_sureleri: list[float] = []
    gorsel_dizini = cikti / "ornekler"
    if ornek_gorsel:
        gorsel_dizini.mkdir(parents=True, exist_ok=True)

    # Isınma: ilk görüntüyle `isinma` kez, zamanlanmadan (TIDL/ORT ilk çağrılarda yavaştır).
    ilk = cv2.imread(str(ornekler[0][1]), cv2.IMREAD_COLOR)
    for _ in range(isinma):
        seg.tahmin(ilk)

    for sira, (stem, g_yol, m_yol) in enumerate(ornekler):
        goruntu = cv2.imread(str(g_yol), cv2.IMREAD_COLOR)
        maske = cv2.imread(str(m_yol), cv2.IMREAD_UNCHANGED)
        if goruntu is None or maske is None:
            raise SystemExit(f"okunamadı: {g_yol.name} ya da {m_yol.name}")
        if maske.ndim != 2:
            raise SystemExit(f"maske tek kanallı 8 bit PNG olmalı: {m_yol.name} şekli {maske.shape}")

        t0 = time.perf_counter()
        tensor = seg.on_isle(goruntu)
        t1 = time.perf_counter()
        cikis = seg.ham_cikarim(tensor)
        t2 = time.perf_counter()
        tahmin = seg.son_isle(cikis, goruntu.shape[:2])
        t3 = time.perf_counter()
        gecikmeler.append((t3 - t0) * 1000.0)
        model_sureleri.append((t2 - t1) * 1000.0)

        if tahmin.shape != maske.shape:
            log.warning("%s: maske boyutu %s görüntüden %s farklı; tahmin maskeye büyütüldü",
                        stem, maske.shape, tahmin.shape)
            tahmin = cv2.resize(tahmin, (maske.shape[1], maske.shape[0]), interpolation=cv2.INTER_NEAREST)
        km += karisiklik_matrisi(maske, tahmin, SINIF_SAYISI, YOK_SAYILAN)

        if sira < ornek_gorsel:
            cv2.imwrite(str(gorsel_dizini / f"{stem}.jpg"), yan_yana(goruntu, renklendir(maske), renklendir(tahmin)))

    gecikme = np.array(gecikmeler)
    iou = sinif_iou(km)
    ek = {f"iou_{ad}": round(float(v), 4) for ad, v in zip(SINIFLAR, iou) if not np.isnan(v)}
    ek["piksel_dogrulugu"] = round(piksel_dogrulugu(km), 4)
    ek["model_ort_ms"] = round(float(np.mean(model_sureleri)), 2)
    np.savetxt(cikti / "karisiklik_matrisi.csv", km, fmt="%d", delimiter=",", header=",".join(SINIFLAR))
    return {
        "miou": miou(km),
        "fps": 1000.0 / float(gecikme.mean()),
        "gecikme_ort_ms": float(gecikme.mean()),
        "gecikme_p95_ms": float(np.percentile(gecikme, 95)),
        "ornek_sayisi": len(ornekler),
        "ek": ek,
    }


def sekanslari_degerlendir(seg: Segmentasyon, sekans_dizini: Path, cikti: Path, adim: int) -> dict[str, float]:
    """test-seti/sekanslar/<ad>/ (src/kaydet.py biçimi) üzerinde odometri + füzyon (+ gt.txt varsa ATE)."""
    dizinler = sorted(d for d in sekans_dizini.iterdir() if (d / "kalibrasyon.json").is_file())
    if not dizinler:
        return {}
    ek: dict[str, float] = {}
    odo_ms, basari, ate_listesi = [], [], []
    for d in dizinler:
        s, _ = sekansi_isle(KayitSekansi(d, adim=adim), seg, cikti / "sekanslar", d.name)
        if not s.kare_sayisi:
            continue
        odo_ms += s.odometri_ms
        basari.append(s.basarili_kare / s.kare_sayisi)
        if s.ate_rmse_m is not None:
            ek[f"ate_rmse_m_{d.name}"] = round(s.ate_rmse_m, 4)
            ate_listesi.append(s.ate_rmse_m)
    if odo_ms:
        ek["odometri_ort_ms"] = round(float(np.mean(odo_ms)), 2)
        ek["odometri_basari_orani"] = round(float(np.mean(basari)), 4)
    if ate_listesi:
        ek["ate_rmse_m"] = round(float(np.mean(ate_listesi)), 4)
    return ek


def arguman_al(argv: list[str] | None = None) -> argparse.Namespace:
    a = argparse.ArgumentParser(description="test-seti/ üzerinde segmentasyon (ve varsa odometri) değerlendirmesi")
    a.add_argument("--test-seti", type=Path, required=True)
    a.add_argument("--cikti", type=Path, required=True, help="sonuc.json ve örnek görsellerin yazılacağı klasör")
    a.add_argument("--model", type=Path, help="varsayılan: model/seg_argmax.onnx, yoksa seg_logits, yoksa sahte model")
    a.add_argument("--tidl-artifact", type=Path, default=VARSAYILAN_ARTIFACT_DIZINI)
    a.add_argument("--cpu", action="store_true", help="TIDL olsa bile yalnızca CPU kullan")
    a.add_argument("--isinma", type=int, default=5, help="zamanlanmayan ısınma çıkarımı sayısı")
    a.add_argument("--ornek-gorsel", type=int, default=6, help="kaydedilecek örnek görsel sayısı")
    a.add_argument("--sekans-adim", type=int, default=1, help="sekanslarda her kaçıncı kare işlensin")
    return a.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    ayarlar = arguman_al(argv)
    ayarlar.cikti.mkdir(parents=True, exist_ok=True)

    if ayarlar.model:
        model_yolu, sahte = ayarlar.model, ayarlar.model.name.startswith("sahte_")
    else:
        model_yolu, sahte = varsayilan_model_bul()
    seg = Segmentasyon(model_yolu, tidl_artifact_dizini=ayarlar.tidl_artifact, cpu_zorla=ayarlar.cpu)
    log.info("Kullanılan sağlayıcı: %s", seg.saglayici)

    siniflari_denetle(ayarlar.test_seti)
    ornekler = ornekleri_bul(ayarlar.test_seti)
    if not ornekler:
        log.error("Değerlendirilecek örnek yok: %s", ayarlar.test_seti)
        return 1
    log.info("%d örnek değerlendiriliyor", len(ornekler))
    s = segmentasyonu_degerlendir(seg, ornekler, ayarlar.cikti, ayarlar.isinma, ayarlar.ornek_gorsel)

    ek = dict(s["ek"])
    ek["tidl"] = 1.0 if seg.saglayici == TIDL else 0.0
    if sahte:
        ek["sahte_model"] = 1.0
    sekans_dizini = ayarlar.test_seti / "sekanslar"
    if sekans_dizini.is_dir():  # yoksa sessizce atla
        ek.update(sekanslari_degerlendir(seg, sekans_dizini, ayarlar.cikti, ayarlar.sekans_adim))

    sonuc = {
        "metrik_adi": "mIoU (SAHTE MODEL)" if sahte else "mIoU",
        "metrik_degeri": round(s["miou"], 4),
        "fps": round(s["fps"], 2),
        "gecikme_ort_ms": round(s["gecikme_ort_ms"], 2),
        "gecikme_p95_ms": round(s["gecikme_p95_ms"], 2),
        "ornek_sayisi": s["ornek_sayisi"],
        "ek_metrikler": ek,
    }
    (ayarlar.cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info("%s = %.4f | %.1f FPS | gecikme ort %.1f ms, p95 %.1f ms",
             sonuc["metrik_adi"], sonuc["metrik_degeri"], sonuc["fps"], sonuc["gecikme_ort_ms"], sonuc["gecikme_p95_ms"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
