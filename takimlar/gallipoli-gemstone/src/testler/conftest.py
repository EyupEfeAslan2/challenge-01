"""pytest ayarları: takım klasörünü içe aktarma yoluna ekler ve sahte modelleri hazırlar."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TAKIM_DIZINI = Path(__file__).resolve().parents[2]
if str(TAKIM_DIZINI) not in sys.path:
    sys.path.insert(0, str(TAKIM_DIZINI))


@pytest.fixture(scope="session")
def sahte_modeller(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """YALNIZCA TEST İÇİN sahte argmax ve logits modellerini geçici klasöre yazar."""
    onnx = pytest.importorskip("onnx")
    sys.path.insert(0, str(TAKIM_DIZINI / "training"))
    from sahte_model import sahte_model_kur

    dizin = tmp_path_factory.mktemp("modeller")
    yollar = {}
    for tur in ("argmax", "logits"):
        yol = dizin / f"sahte_seg_{tur}.onnx"
        onnx.save(sahte_model_kur(tur), yol)
        yollar[tur] = yol
    return yollar
