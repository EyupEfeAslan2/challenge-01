"""ONNX segmentasyon modelini onnxruntime ile çalıştıran sınıf.

Sağlayıcı sırası: TIDL artifact klasörü varsa ve onnxruntime TIDLExecutionProvider'ı sunuyorsa
TIDLExecutionProvider (desteklenmeyen katmanlar CPU'ya düşer), yoksa yalnızca CPUExecutionProvider.

Ön işleme (BGR->RGB, 320x256'ya küçültme, ImageNet normalizasyonu, NCHW) ve son işleme (sınıf
haritasını orijinal boyuta en yakın komşuyla büyütme) bu sınıftadır. İki model türünü de kabul eder:
  - seg_argmax: çıkış [1,1,H,W] int64 sınıf indeksi (ArgMax modelin içinde)
  - seg_logits: çıkış [1,C,H,W] float skor (ArgMax burada numpy ile yapılır)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .ayarlar import GIRIS_G, GIRIS_Y, MODEL_DIZINI, ORTALAMA, SAPMA

log = logging.getLogger(__name__)

TIDL = "TIDLExecutionProvider"
CPU = "CPUExecutionProvider"
VARSAYILAN_ARTIFACT_DIZINI = MODEL_DIZINI / "tidl_artifacts"
# Öncelik sırasıyla aranan model dosyaları. Sahte modeller YALNIZCA TEST İÇİNDİR.
GERCEK_MODELLER = ("seg_argmax.onnx", "seg_logits.onnx")
SAHTE_MODELLER = ("sahte_seg_argmax.onnx", "sahte_seg_logits.onnx")


def varsayilan_model_bul(model_dizini: Path = MODEL_DIZINI) -> tuple[Path, bool]:
    """Kullanılacak model dosyasını ve sahte olup olmadığını döndürür."""
    for ad in GERCEK_MODELLER:
        if (model_dizini / ad).is_file():
            return model_dizini / ad, False
    for ad in SAHTE_MODELLER:
        if (model_dizini / ad).is_file():
            log.warning("Gerçek model bulunamadı; SAHTE model kullanılıyor (YALNIZCA TEST): %s", ad)
            return model_dizini / ad, True
    raise FileNotFoundError(f"{model_dizini} altında model bulunamadı ({', '.join(GERCEK_MODELLER)})")


def _artifact_var_mi(dizin: Path | None) -> bool:
    return dizin is not None and dizin.is_dir() and any(dizin.iterdir())


class Segmentasyon:
    """Bir BGR görüntüden orijinal boyutta sınıf haritası (uint8) üretir."""

    def __init__(
        self,
        model_yolu: Path | str,
        tidl_artifact_dizini: Path | str | None = VARSAYILAN_ARTIFACT_DIZINI,
        cpu_zorla: bool = False,
        cpu_is_parcacigi: int | None = None,
    ) -> None:
        self.model_yolu = Path(model_yolu)
        artifact = Path(tidl_artifact_dizini) if tidl_artifact_dizini is not None else None

        oturum_ayari = ort.SessionOptions()
        oturum_ayari.log_severity_level = 3
        if cpu_is_parcacigi:
            oturum_ayari.intra_op_num_threads = cpu_is_parcacigi

        mevcut = ort.get_available_providers()
        if not cpu_zorla and TIDL in mevcut and _artifact_var_mi(artifact):
            # TI edgeai-tidl-tools örneklerindeki (examples/osrt_python/ort) kart üstü kullanım:
            # derlenmiş artifact klasörü verilir, TIDL'in desteklemediği katmanlar CPU'da çalışır.
            saglayicilar = [TIDL, CPU]
            secenekler = [{"artifacts_folder": str(artifact), "debug_level": int(os.environ.get("TIDL_DEBUG", "0"))}, {}]
        else:
            if not cpu_zorla and TIDL in mevcut:
                log.warning("TIDLExecutionProvider mevcut ama artifact klasörü yok/boş (%s); CPU kullanılacak", artifact)
            saglayicilar, secenekler = [CPU], [{}]

        self.oturum = ort.InferenceSession(
            str(self.model_yolu), sess_options=oturum_ayari, providers=saglayicilar, provider_options=secenekler
        )
        self.saglayicilar: list[str] = self.oturum.get_providers()
        self.saglayici: str = self.saglayicilar[0]
        log.info("Model yüklendi: %s | sağlayıcılar: %s", self.model_yolu.name, ", ".join(self.saglayicilar))

        giris = self.oturum.get_inputs()[0]
        self.giris_adi: str = giris.name
        sekil = list(giris.shape)
        if len(sekil) != 4 or sekil[1] != 3 or (isinstance(sekil[2], int) and (sekil[2], sekil[3]) != (GIRIS_Y, GIRIS_G)):
            raise ValueError(f"beklenmeyen giriş şekli {sekil}; beklenen [1, 3, {GIRIS_Y}, {GIRIS_G}]")
        self.cikis_adi: str = self.oturum.get_outputs()[0].name

    # ------------------------------------------------------------------ ön / son işleme

    @staticmethod
    def on_isle(goruntu: np.ndarray, bgr: bool = True) -> np.ndarray:
        """HxWx3 uint8 görüntüyü [1,3,256,320] float32 tensöre çevirir."""
        if goruntu.ndim != 3 or goruntu.shape[2] != 3:
            raise ValueError(f"HxWx3 görüntü bekleniyordu, gelen şekil {goruntu.shape}")
        kucuk = cv2.resize(goruntu, (GIRIS_G, GIRIS_Y), interpolation=cv2.INTER_LINEAR)
        if bgr:
            kucuk = cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB)
        x = (kucuk.astype(np.float32) * (1.0 / 255.0) - ORTALAMA) / SAPMA
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    @staticmethod
    def son_isle(cikis: np.ndarray, boyut: tuple[int, int] | None) -> np.ndarray:
        """Model çıkışını (boyut=(yükseklik, genişlik)) boyutunda uint8 sınıf haritasına çevirir."""
        if cikis.ndim != 4 or cikis.shape[0] != 1:
            raise ValueError(f"beklenmeyen çıkış şekli {cikis.shape}")
        if cikis.shape[1] == 1:
            sinif = cikis[0, 0]
        else:  # logits: ArgMax burada
            sinif = np.argmax(cikis[0], axis=0)
        sinif = sinif.astype(np.uint8)
        if boyut is not None and sinif.shape != tuple(boyut):
            sinif = cv2.resize(sinif, (boyut[1], boyut[0]), interpolation=cv2.INTER_NEAREST)
        return sinif

    # ------------------------------------------------------------------ çıkarım

    def ham_cikarim(self, tensor: np.ndarray) -> np.ndarray:
        """Ön işlenmiş tensörle yalnızca modeli çalıştırır."""
        return self.oturum.run([self.cikis_adi], {self.giris_adi: tensor})[0]

    def tahmin(self, goruntu: np.ndarray, bgr: bool = True, orijinal_boyut: bool = True) -> np.ndarray:
        """Görüntüden sınıf haritası üretir. orijinal_boyut=False ise 256x320 döner."""
        cikis = self.ham_cikarim(self.on_isle(goruntu, bgr=bgr))
        return self.son_isle(cikis, goruntu.shape[:2] if orijinal_boyut else None)
