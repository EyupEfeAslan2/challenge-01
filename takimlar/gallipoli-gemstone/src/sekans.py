"""Bir RGB-D sekansını uçtan uca işler: segmentasyon + odometri + füzyon (+ varsa ATE).

degerlendir.py (test-seti/sekanslar/) ve canli.py (kayıtlı klasör modu) bunu kullanır.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .fuzyon import FuzyonAyar, SemantikHarita
from .geometri import tum_yaz
from .metrikler import ate, zaman_eslestir
from .odometri import Odometri, OdometriAyar
from .segmentasyon import Segmentasyon
from .veri import Sekans

log = logging.getLogger(__name__)


@dataclass
class SekansSonucu:
    kare_sayisi: int = 0
    basarili_kare: int = 0
    odometri_ms: list[float] = field(default_factory=list)
    segmentasyon_ms: list[float] = field(default_factory=list)
    fuzyon_ms: list[float] = field(default_factory=list)
    zamanlar: list[float] = field(default_factory=list)
    pozlar: list[np.ndarray] = field(default_factory=list)
    ate_rmse_m: float | None = None
    ate_eslesen: int = 0


def sekansi_isle(
    sekans: Sekans, seg: Segmentasyon, cikti: Path | None, ad: str = "sekans",
    odometri_ayar: OdometriAyar | None = None, fuzyon_ayar: FuzyonAyar | None = None,
) -> tuple[SekansSonucu, SemantikHarita]:
    odo = Odometri(sekans.ic, odometri_ayar)
    harita = SemantikHarita(fuzyon_ayar)
    s = SekansSonucu()
    for kare in sekans.kareler():
        t0 = time.perf_counter()
        sinif = seg.tahmin(kare.renk)
        t1 = time.perf_counter()
        sonuc = odo.isle(kare.renk, kare.derinlik)
        t2 = time.perf_counter()
        if sonuc.basarili:
            harita.isle(kare.derinlik, sinif, sekans.ic, sonuc.poz)
        t3 = time.perf_counter()
        s.kare_sayisi += 1
        s.basarili_kare += int(sonuc.basarili)
        s.segmentasyon_ms.append((t1 - t0) * 1000)
        s.odometri_ms.append((t2 - t1) * 1000)
        s.fuzyon_ms.append((t3 - t2) * 1000)
        s.zamanlar.append(kare.zaman)
        s.pozlar.append(sonuc.poz)

    gt = sekans.gercek_yorunge()
    if gt is not None and s.kare_sayisi >= 3:
        zg, pg = gt
        ciftler = zaman_eslestir(np.array(s.zamanlar), zg, 0.02)
        if len(ciftler) >= 3:
            tahmin = np.array([s.pozlar[i][:3, 3] for i in ciftler[:, 0]])
            a = ate(tahmin, pg[ciftler[:, 1], :3])
            s.ate_rmse_m, s.ate_eslesen = a.rmse, a.eslesen
        else:
            log.warning("%s: GT ile yalnızca %d zaman damgası eşleşti; ATE hesaplanmadı", ad, len(ciftler))

    if cikti is not None and s.kare_sayisi:
        cikti.mkdir(parents=True, exist_ok=True)
        tum_yaz(cikti / f"{ad}_yorunge.txt", np.array(s.zamanlar), np.array(s.pozlar))
        harita.kaydet(cikti, ad)
    log.info("%s: %d kare, odometri başarı %%%.0f, %d voksel%s", ad, s.kare_sayisi,
             100 * s.basarili_kare / max(1, s.kare_sayisi), len(harita),
             f", ATE RMSE {s.ate_rmse_m:.3f} m" if s.ate_rmse_m is not None else "")
    return s, harita
