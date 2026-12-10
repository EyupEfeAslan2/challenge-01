"""Segmentasyon ve odometri metrikleri (yalnızca numpy).

Segmentasyon: karışıklık matrisi, sınıf bazlı IoU, mIoU, piksel doğruluğu.
  mIoU tanımı (docs/kararlar.md): yalnızca gerçek etikette en az bir pikseli bulunan sınıfların
  IoU ortalaması. Yok sayılan (255) pikseller hiçbir hesaba katılmaz.

Odometri: TUM zaman damgası eşleştirme, Umeyama hizalaması (varsayılan ölçeksiz, SE(3)) ve
  ATE RMSE (Sturm vd. 2012, TUM RGB-D benchmark tanımı). GPL lisanslı araçlar (evo vb.)
  kullanılmadan sıfırdan yazılmıştır.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometri import tum_oku

# --------------------------------------------------------------------------- segmentasyon


def karisiklik_matrisi(gercek: np.ndarray, tahmin: np.ndarray, sinif_sayisi: int, yok_sayilan: int = 255) -> np.ndarray:
    """(sinif_sayisi, sinif_sayisi) int64 matris; satır = gerçek sınıf, sütun = tahmin."""
    gercek = np.asarray(gercek)
    tahmin = np.asarray(tahmin)
    if gercek.shape != tahmin.shape:
        raise ValueError(f"maske {gercek.shape} ile tahmin {tahmin.shape} aynı boyutta olmalı")
    gecerli = gercek != yok_sayilan
    g = gercek[gecerli].astype(np.int64)
    t = tahmin[gecerli].astype(np.int64)
    if g.size and (g.min() < 0 or g.max() >= sinif_sayisi):
        raise ValueError(f"maskede geçersiz sınıf değeri var (0..{sinif_sayisi - 1} ya da {yok_sayilan} olmalı)")
    if t.size and (t.min() < 0 or t.max() >= sinif_sayisi):
        raise ValueError(f"tahminde geçersiz sınıf değeri var (0..{sinif_sayisi - 1} olmalı)")
    return np.bincount(g * sinif_sayisi + t, minlength=sinif_sayisi**2).reshape(sinif_sayisi, sinif_sayisi)


def sinif_iou(km: np.ndarray) -> np.ndarray:
    """Sınıf bazlı IoU. Gerçek etikette bulunmayan sınıflar NaN döner."""
    km = km.astype(np.float64)
    kesisim = np.diag(km)
    gercek_toplam = km.sum(axis=1)
    birlesim = gercek_toplam + km.sum(axis=0) - kesisim
    iou = np.divide(kesisim, birlesim, out=np.zeros_like(kesisim), where=birlesim > 0)
    iou[gercek_toplam == 0] = np.nan
    return iou


def miou(km: np.ndarray) -> float:
    """Gerçek etikette en az bir pikseli olan sınıfların IoU ortalaması (hiç yoksa 0)."""
    iou = sinif_iou(km)
    return float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else 0.0


def piksel_dogrulugu(km: np.ndarray) -> float:
    toplam = km.sum()
    return float(np.trace(km) / toplam) if toplam else 0.0


# --------------------------------------------------------------------------- odometri / ATE


def zaman_eslestir(zaman_a: np.ndarray, zaman_b: np.ndarray, en_fazla_fark: float = 0.02, ofset: float = 0.0) -> np.ndarray:
    """İki zaman dizisini eşleştirir; (M, 2) indeks çiftleri döndürür (a'ya göre sıralı).

    TUM associate.py mantığı: |a - (b + ofset)| < en_fazla_fark olan adaylar farka göre
    sıralanır ve her damga en fazla bir kez kullanılacak şekilde açgözlü seçilir. Aday olarak
    her damganın diğer dizideki en yakın iki komşusu alınır (vektörize).
    """
    a = np.asarray(zaman_a, dtype=np.float64)
    b = np.asarray(zaman_b, dtype=np.float64) + ofset
    if a.size == 0 or b.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    sira_b = np.argsort(b, kind="stable")
    b_sirali = b[sira_b]

    def komsular(sorgu: np.ndarray, hedef_sirali: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = np.searchsorted(hedef_sirali, sorgu)
        sol = np.clip(k - 1, 0, hedef_sirali.size - 1)
        sag = np.clip(k, 0, hedef_sirali.size - 1)
        return np.repeat(np.arange(sorgu.size), 2), np.stack([sol, sag], 1).ravel()

    ia, jb = komsular(a, b_sirali)  # a -> b adayları (b sıralı indeks)
    sira_a = np.argsort(a, kind="stable")
    jb2, ia2 = komsular(b_sirali, a[sira_a])  # b -> a adayları
    adaylar = np.unique(np.concatenate([np.stack([ia, jb], 1), np.stack([sira_a[ia2], jb2], 1)]), axis=0)
    fark = np.abs(a[adaylar[:, 0]] - b_sirali[adaylar[:, 1]])
    adaylar, fark = adaylar[fark < en_fazla_fark], fark[fark < en_fazla_fark]

    kullanilan_a = np.zeros(a.size, bool)
    kullanilan_b = np.zeros(b.size, bool)
    secilen = []
    for k in np.argsort(fark, kind="stable"):  # aday sayısı <= 4N; açgözlü seçim sıralı olmak zorunda
        i, j = adaylar[k]
        if not kullanilan_a[i] and not kullanilan_b[j]:
            kullanilan_a[i] = kullanilan_b[j] = True
            secilen.append((i, sira_b[j]))
    if not secilen:
        return np.zeros((0, 2), dtype=np.int64)
    secilen = np.array(secilen, dtype=np.int64)
    return secilen[np.argsort(secilen[:, 0])]


def umeyama_hizala(kaynak: np.ndarray, hedef: np.ndarray, olcekli: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """hedef ≈ s * R @ kaynak + t olacak (R, t, s) değerlerini bulur (Umeyama 1991).

    kaynak, hedef: (N, 3). olcekli=False iken s = 1 (SE(3) hizalama).
    """
    kaynak = np.asarray(kaynak, dtype=np.float64)
    hedef = np.asarray(hedef, dtype=np.float64)
    if kaynak.shape != hedef.shape or kaynak.ndim != 2 or kaynak.shape[1] != 3:
        raise ValueError("kaynak ve hedef (N, 3) boyutunda ve aynı şekilde olmalı")
    if kaynak.shape[0] < 3:
        raise ValueError("hizalama için en az 3 nokta gerekir")
    mu_k, mu_h = kaynak.mean(0), hedef.mean(0)
    k0, h0 = kaynak - mu_k, hedef - mu_h
    kovaryans = h0.T @ k0 / kaynak.shape[0]
    U, D, Vt = np.linalg.svd(kovaryans)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0  # yansımayı engelle
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / (k0**2).sum(1).mean()) if olcekli else 1.0
    t = mu_h - s * R @ mu_k
    return R, t, s


@dataclass
class AteSonucu:
    rmse: float
    ortalama: float
    medyan: float
    en_buyuk: float
    eslesen: int


def ate(tahmin_konum: np.ndarray, gercek_konum: np.ndarray, olcekli: bool = False) -> AteSonucu:
    """Eşleşmiş konumlar (N, 3) için hizalama sonrası mutlak yörünge hatası (metre)."""
    R, t, s = umeyama_hizala(tahmin_konum, gercek_konum, olcekli=olcekli)
    hizali = (s * (R @ np.asarray(tahmin_konum, np.float64).T)).T + t
    hata = np.linalg.norm(hizali - gercek_konum, axis=1)
    return AteSonucu(
        rmse=float(np.sqrt(np.mean(hata**2))), ortalama=float(hata.mean()), medyan=float(np.median(hata)),
        en_buyuk=float(hata.max()), eslesen=int(hata.size),
    )


def ate_dosyadan(gercek_yol: Path | str, tahmin_yol: Path | str, en_fazla_fark: float = 0.02) -> AteSonucu:
    """İki TUM dosyasından ATE: zaman eşleştirme + ölçeksiz Umeyama + RMSE."""
    zg, pg = tum_oku(gercek_yol)
    zt, pt = tum_oku(tahmin_yol)
    ciftler = zaman_eslestir(zt, zg, en_fazla_fark)
    if len(ciftler) < 3:
        raise ValueError(f"yalnızca {len(ciftler)} zaman damgası eşleşti; ATE için en az 3 gerekir")
    return ate(pt[ciftler[:, 0], :3], pg[ciftler[:, 1], :3])
