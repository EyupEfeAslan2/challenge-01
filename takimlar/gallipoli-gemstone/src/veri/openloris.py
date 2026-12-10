"""OpenLORIS-Scene "package" biçimi için okuyucu (RGB, hizalanmış derinlik, iç parametreler, GT).

Lisans: OpenLORIS-Scene CC BY-ND 4.0'dır. Bu okuyucu veriyi DEĞİŞTİRMEDEN okur; her işlem bellekte
yapılır ve diske türetilmiş veri YAZILMAZ. Veri repoya ve test-seti/'ne konmaz.

Paket biçimi resmi sayfada ayrıntılı tanımlanmamıştır ("png/csv/yaml, TUM'a benzer"). Varsayılan
dosya adları aşağıdaki VARSAYIMLARDIR (docs/kararlar.md); gerçek klasör görülünce `OpenlorisAyar`
ile değiştirilebilir:

  <sekans>/
    color.txt            "zaman göreli_yol" satırları (TUM rgb.txt gibi), # yorum
    aligned_depth.txt    aynı biçim; renge hizalı 16 bit derinlik, değer / 1000 = metre (resmi SSS)
    color/, aligned_depth/   liste dosyası yoksa klasördeki dosyalar, adları zaman damgası sayılarak okunur
    groundtruth.txt      TUM: zaman tx ty tz qx qy qz qw (varsa; ayrı groundtruth.zip'ten de gelebilir)
    sensors.yaml         iç parametreler (OpenCV YAML ya da düz YAML; fx, fy, cx, cy anahtarları aranır)

Renk ve derinlik karelerinin zaman damgaları farklı olabilir; en yakın damgalar eşleştirilir.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ..geometri import tum_oku
from ..metrikler import zaman_eslestir
from . import IcParametreler, Kare

log = logging.getLogger(__name__)
_SAYI = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"


@dataclass
class OpenlorisAyar:
    renk_listesi: str = "color.txt"
    derinlik_listesi: str = "aligned_depth.txt"
    renk_klasoru: str = "color"
    derinlik_klasoru: str = "aligned_depth"
    gercek_yorunge: str = "groundtruth.txt"
    kalibrasyon: str = "sensors.yaml"
    # YAML'da birden çok kamera varsa renk kamerasının bölümünü bulmak için aranan anahtar sözcükler
    kalibrasyon_bolumu: tuple[str, ...] = ("d400_color", "color")
    derinlik_olcegi: float = 0.001
    en_fazla_zaman_farki: float = 0.02  # renk-derinlik eşleştirmesi, saniye
    ic: IcParametreler | None = None  # verilirse kalibrasyon dosyası okunmaz
    ek: dict = field(default_factory=dict)


def _liste_oku(sekans: Path, liste: str, klasor: str) -> tuple[np.ndarray, list[Path]]:
    """(zamanlar, dosya yolları); önce liste dosyası, yoksa klasör taraması."""
    liste_yolu = sekans / liste
    if liste_yolu.is_file():
        zamanlar, yollar = [], []
        for satir in liste_yolu.read_text(encoding="utf-8").splitlines():
            satir = satir.strip().replace(",", " ")
            if not satir or satir.startswith("#"):
                continue
            parcalar = satir.split()
            try:
                zaman = float(parcalar[0])
            except ValueError:  # csv başlık satırı
                continue
            zamanlar.append(zaman)
            yollar.append(sekans / parcalar[1])
        return np.array(zamanlar), yollar
    klasor_yolu = sekans / klasor
    if not klasor_yolu.is_dir():
        raise FileNotFoundError(f"{sekans}: ne {liste} ne de {klasor}/ bulundu")
    dosyalar = sorted(p for p in klasor_yolu.iterdir() if p.suffix.lower() in (".png", ".jpg"))
    zamanlar = np.array([float(p.stem) for p in dosyalar])
    sira = np.argsort(zamanlar)
    return zamanlar[sira], [dosyalar[i] for i in sira]


def _yaml_bolumu(metin: str, anahtarlar: tuple[str, ...]) -> str:
    """Anahtar sözcüklerden birini içeren ilk satırdan itibaren metni döndürür (yoksa tümü)."""
    satirlar = metin.splitlines()
    for anahtar in anahtarlar:
        for i, satir in enumerate(satirlar):
            if anahtar in satir.lower():
                return "\n".join(satirlar[i:])
    return metin


def kalibrasyon_oku(yol: Path, ayar: OpenlorisAyar) -> IcParametreler:
    """YAML'dan fx, fy, cx, cy, genişlik, yükseklik okur (pyyaml gerekmez; düzenli ifadeyle).

    Desteklenen biçimler: `fx: 615.0` anahtarları, ya da OpenCV/ROS tarzı `intrinsics: [fx, fy, cx, cy]`
    / `K: [fx, 0, cx, 0, fy, cy, 0, 0, 1]` ya da `data: [...]` 3x3 matris.
    """
    metin = _yaml_bolumu(yol.read_text(encoding="utf-8", errors="replace"), ayar.kalibrasyon_bolumu)

    def anahtar(ad: str) -> float | None:
        m = re.search(rf"\b{ad}\s*:\s*({_SAYI})", metin)
        return float(m.group(1)) if m else None

    fx, fy, cx, cy = (anahtar(a) for a in ("fx", "fy", "cx", "cy"))
    if None in (fx, fy, cx, cy):
        m = re.search(rf"intrinsics\s*:\s*\[\s*({_SAYI})\s*,\s*({_SAYI})\s*,\s*({_SAYI})\s*,\s*({_SAYI})", metin)
        if m:
            fx, fy, cx, cy = (float(v) for v in m.groups())
    if None in (fx, fy, cx, cy):
        m = re.search(rf"(?:\bK\b|data)\s*:\s*\[([^\]]+)\]", metin)
        if m:
            k = [float(v) for v in re.findall(_SAYI, m.group(1))]
            if len(k) >= 9:
                fx, cx, fy, cy = k[0], k[2], k[4], k[5]
    if None in (fx, fy, cx, cy):
        raise ValueError(f"{yol}: fx, fy, cx, cy okunamadı; OpenlorisAyar(ic=...) ile elle verin")
    genislik = anahtar("width") or anahtar("genislik") or 0
    yukseklik = anahtar("height") or anahtar("yukseklik") or 0
    return IcParametreler(fx, fy, cx, cy, int(genislik), int(yukseklik), ayar.derinlik_olcegi)


class OpenlorisSekans:
    """Bir OpenLORIS-Scene paket sekansını salt okunur olarak dolaşır."""

    def __init__(self, dizin: Path | str, ayar: OpenlorisAyar | None = None, adim: int = 1) -> None:
        self.dizin = Path(dizin)
        self.ayar = ayar or OpenlorisAyar()
        self.adim = max(1, adim)
        zr, renkler = _liste_oku(self.dizin, self.ayar.renk_listesi, self.ayar.renk_klasoru)
        zd, derinlikler = _liste_oku(self.dizin, self.ayar.derinlik_listesi, self.ayar.derinlik_klasoru)
        ciftler = zaman_eslestir(zr, zd, self.ayar.en_fazla_zaman_farki)
        if len(ciftler) < len(zr):
            log.info("%s: %d renk karesinin %d tanesi derinlikle eşleşti", self.dizin.name, len(zr), len(ciftler))
        ciftler = ciftler[:: self.adim]
        self._zamanlar = zr[ciftler[:, 0]]
        self._renkler = [renkler[i] for i in ciftler[:, 0]]
        self._derinlikler = [derinlikler[j] for j in ciftler[:, 1]]

        if self.ayar.ic is not None:
            self.ic = self.ayar.ic
        else:
            self.ic = kalibrasyon_oku(self.dizin / self.ayar.kalibrasyon, self.ayar)
        if (self.ic.genislik == 0 or self.ic.yukseklik == 0) and self._renkler:
            ilk = cv2.imread(str(self._renkler[0]), cv2.IMREAD_UNCHANGED)
            self.ic = IcParametreler(self.ic.fx, self.ic.fy, self.ic.cx, self.ic.cy, ilk.shape[1], ilk.shape[0],
                                     self.ic.derinlik_olcegi)

    def __len__(self) -> int:
        return len(self._zamanlar)

    def kareler(self) -> Iterator[Kare]:
        for zaman, r, d in zip(self._zamanlar, self._renkler, self._derinlikler):
            renk = cv2.imread(str(r), cv2.IMREAD_COLOR)
            ham = cv2.imread(str(d), cv2.IMREAD_UNCHANGED)
            if renk is None or ham is None:
                log.warning("Okunamayan kare atlandı: %s", r.name)
                continue
            yield Kare(float(zaman), renk, ham.astype(np.float32) * np.float32(self.ic.derinlik_olcegi), r.stem)

    def gercek_yorunge(self) -> tuple[np.ndarray, np.ndarray] | None:
        yol = self.dizin / self.ayar.gercek_yorunge
        return tum_oku(yol) if yol.is_file() else None
