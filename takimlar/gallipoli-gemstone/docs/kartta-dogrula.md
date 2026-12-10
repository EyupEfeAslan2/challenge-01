# Kartta doğrulanacaklar

Bilgisayarda (x86, Python 3.10, CPU) denenen her şey burada kartta yeniden denenmeli. Kartta
denenmemiş varsayımlar aşağıda sırayla listeleniyor; her adımın sonucu ve tarihi yanına yazılmalı.
Komutlar referans ortamda (T3 Gemstone OS Minimal v2026.1 + t3-gem-o1-edgeai 11.0) ve repo kök
dizininden çalıştırılır.

## 0. Ortam

```bash
cat /etc/os-release | grep PRETTY_NAME            # Ubuntu 22.04.x
dpkg-query -W t3-gem-o1-edgeai t3-onnxruntime arm-tidl-j722s
python3 --version                                 # 3.10.x
sudo su
source /opt/t3-edgeai-env                         # "SDK: 11_00_00"
```

## 1. Hazır paketler ve sürümleri

Varsayım: numpy ve onnxruntime referans ortamda hazır geliyor; `requirements.txt` bunları yazmıyor.

```bash
python3 -c "import numpy; print('numpy', numpy.__version__)"
python3 -c "import onnxruntime as o; print('ort', o.__version__, o.__file__); print(o.get_available_providers())"
python3 -c "import cv2; print('cv2', cv2.__version__, cv2.__file__)" || echo "opencv yok"
```

- [ ] `get_available_providers()` içinde `TIDLExecutionProvider` var.
- [ ] numpy sürümü `>= 1.21.2` (opencv-python-headless 4.10'un gereksinimi). Değilse pip numpy'yi
      venv'e yükseltir ve TI onnxruntime bozulabilir. Bu durumda opencv sürümü değiştirilmeli.
- [ ] Sistemde opencv varsa sürümü yazılmalı. Venv'deki opencv-python-headless'in onu gölgelemesi sorun
      değil, ama iki opencv'nin numpy ABI'si uyumlu olmalı.

## 2. pip wheel'leri (internet açık, kurulum aşaması)

```bash
cd takimlar/gallipoli-gemstone
python3 -m venv --system-site-packages --without-pip /tmp/gg-venv
/tmp/gg-venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
/tmp/gg-venv/bin/python -c "import cv2, numpy, onnxruntime as o; print(cv2.__version__, numpy.__version__, o.get_available_providers())"
```

- [ ] `opencv-python-headless==4.10.0.84` kaynak derlemesi olmadan, wheel olarak kuruldu
      (`cp37-abi3-manylinux_2_17_aarch64`).
- [ ] Kurulumdan sonra venv içinde de `TIDLExecutionProvider` görünüyor (onnxruntime gölgelenmedi).
- [ ] numpy sürümü kurulumdan önceki ile aynı (pip yükseltmedi).

Demo için:

```bash
/tmp/gg-venv/bin/python -m pip install -r requirements-demo.txt
/tmp/gg-venv/bin/python -c "import pyrealsense2 as rs; print(rs.__version__, len(rs.context().query_devices()))"
```

- [ ] `pyrealsense2==2.59.2.11152` aarch64 wheel'i kuruldu ve D435i görünüyor (`query_devices` 1).
- [ ] Kamera USB 3 olarak bağlı: `rs-enumerate-devices` yoksa
      `python3 -c "import pyrealsense2 as rs; d=rs.context().devices[0]; print(d.get_info(rs.camera_info.usb_type_descriptor))"` → `3.2`.

## 3. TIDL derlemesi ve sağlayıcı

Derleme bilgisayarda yapılır (`training/tidl_derle.py`, edgeai-tidl-tools SDK 11.0). Betik henüz
denenmedi.

```bash
# Bilgisayarda (edgeai-tidl-tools ortamı, TIDL_TOOLS_PATH ve SOC=am67a ayarlı)
python3 training/tidl_derle.py --model model/seg_argmax.onnx --kalibrasyon <egitim_goruntuleri> --cikti model/tidl_artifacts
# ArgMax derlenmezse:
python3 training/tidl_derle.py --model model/seg_argmax.onnx --kalibrasyon <...> --cikti model/tidl_artifacts --reddet ArgMax
# ya da seg_logits.onnx ile derleyin (ArgMax CPU'da numpy ile yapılır)
```

- [ ] `tidl_derle.py`'deki seçenek adları SDK 11.0'ın edgeai-tidl-tools örnekleriyle aynı
      (`examples/osrt_python/common_utils.py`); farklıysa düzeltilmeli.
- [ ] Derleme raporunda tüm model tek alt grafik (subgraph) olarak TIDL'de; CPU'ya düşen katman yok
      (ArgMax hariç olabilir).
- [ ] `seg_argmax.onnx` int64 çıkışla derlendi mi, yoksa `seg_logits.onnx` mı kullanılmalı?

Kartta, artifact'lar `model/tidl_artifacts/` altındayken:

```bash
cd takimlar/gallipoli-gemstone
python3 -c "
import logging; logging.basicConfig(level=logging.INFO)
import numpy as np
from src.segmentasyon import Segmentasyon, varsayilan_model_bul
s = Segmentasyon(varsayilan_model_bul()[0])
print(s.saglayicilar)
print(s.tahmin(np.zeros((480, 640, 3), np.uint8)).shape)
"
```

- [ ] Log satırı `sağlayıcılar: TIDLExecutionProvider, CPUExecutionProvider`.
- [ ] Provider seçenekleri (`artifacts_folder`, `debug_level`) kart tarafındaki onnxruntime ile kabul
      ediliyor; ek seçenek gerekiyorsa `src/segmentasyon.py`'ye eklenmeli.
- [ ] TIDL çıkışı ile CPU çıkışı aynı görüntüde büyük ölçüde aynı (8 bit nicemleme farkı küçük):
      `python3 -m src.degerlendir --test-seti test-seti --cikti /tmp/tidl` ve
      `... --cikti /tmp/cpu --cpu` ile mIoU karşılaştırması.

## 4. calistir.py sonucu

```bash
sudo python3 olcum/calistir.py --takim gallipoli-gemstone
cat sonuclar/*/gallipoli-gemstone/durum.json
cat sonuclar/*/gallipoli-gemstone/cikti/sonuc.json
```

- [ ] Durum `basarili`; `kurulum.log`'da pip yalnızca opencv-python-headless kurdu.
- [ ] `sonuc.json`'da `ek_metrikler.tidl` = 1.
- [ ] `metrik_adi` = `mIoU` (gerçek model; `(SAHTE MODEL)` yazmıyor).
- [ ] İnternetsiz çalıştı: `calistirma.log`'da ağ hatası yok, model ve artifact indirme gerekmiyor.
- [ ] Süre 1800 sn sınırının çok altında (`durum.json` → `calistirma_sn`).

## 5. Gerçek FPS ve gecikme

- [ ] `sonuc.json`'daki `fps`, `gecikme_ort_ms`, `gecikme_p95_ms`, `ek_metrikler.model_ort_ms` README'nin
      Sonuçlar tablosuna yazıldı (TIDL ve `--cpu` ayrı ayrı).
- [ ] Uçtan uca demo hızı:
      ```bash
      sudo python3 -m src.canli --video /tmp/demo.mp4 --cikti /tmp/canli --sure 30
      ```
      Logdaki ve videodaki FPS; odometri ms/kare (`python3 -m src.degerlendir` sekans adımında
      `ek_metrikler.odometri_ort_ms`).
- [ ] CPU yükü (`top`, 4 çekirdek) ve bellek kullanımı; 10 dakikalık kayıtta voksel sayısı ve RAM.
- [ ] A53'te darboğaz hangisi (segmentasyon / odometri / füzyon)? Gerekirse `OdometriAyar.olcek`,
      `oznitelik_sayisi`, `FuzyonAyar.adim_px` ayarlanmalı.

## 6. Kayıt ve demo

```bash
sudo python3 -m src.kaydet --cikti /tmp/kayit --sure 20 --her 3
ls /tmp/kayit/seq01 && head -3 /tmp/kayit/seq01/zaman.csv /tmp/kayit/seq01/imu.csv && cat /tmp/kayit/seq01/kalibrasyon.json
python3 -m src.canli --kayit /tmp/kayit/seq01 --video /tmp/kayit.mp4 --cikti /tmp/kayit-harita
```

- [ ] 20 sn × 30 fps / 3 ≈ 200 kare yazıldı; "kuyruk dolu" ile atlanan kare yok ya da çok az.
- [ ] `imu.csv`'de gyro (~200/400 Hz) ve accel (~63/250 Hz) satırları var; zaman damgaları renk
      kareleriyle aynı saat alanında.
- [ ] `--filtre` ile kayıt da çalışıyor; filtrelerin hıza etkisi.
- [ ] Ctrl+C ile durdurulunca `zaman.csv` ve `imu.csv` eksiksiz kapanıyor.
- [ ] Occupancy PNG'de zemin ve duvarlar mantıklı. İlk kare yere paralel tutulmazsa harita eğik çıkar;
      gerekirse IMU ile yerçekimi hizalaması eklenmeli (`docs/kararlar.md` §7).

## 7. OpenLORIS-Scene okuyucusu

Gerçek paket indirilince (bilgisayarda yeterli):

```bash
ls <openloris>/office1-1 | head -30
python3 -c "
from src.veri.openloris import OpenlorisSekans
s = OpenlorisSekans('<openloris>/office1-1')
print(len(s), s.ic, s.gercek_yorunge() is not None)
"
```

- [ ] Dosya adları `docs/kararlar.md` §6'daki varsayımlarla uyuşuyor; uyuşmuyorsa `OpenlorisAyar`
      varsayılanları ve §6 güncellenmeli.
- [ ] İç parametreler `sensors.yaml`'dan doğru okunuyor (D435i renk kamerası; OpenLORIS'te 848×480).
- [ ] office1-x üzerinde ATE RMSE (`src.sekans.sekansi_isle`) hesaplanıp kararlar.md'ye yazıldı.
