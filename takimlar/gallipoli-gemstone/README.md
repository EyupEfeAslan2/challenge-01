# Gallipoli-Gemstone · Uçta semantik RGB-D haritalama

Afet sonrası bina keşfi için, T3 Gemstone O1 üzerinde D435i RGB-D kamerasıyla iç mekânın sınıf
etiketli 3B voksel haritasını ve 2B geçilebilirlik (occupancy) haritasını gerçek zamanlı çıkaran sistem.

> **Durum (2026-12-10):** Hat uçtan uca çalışıyor, ancak gerçek segmentasyon modeli henüz eğitiliyor.
> Şu an repoda yalnızca **test için** üretilmiş birkaç KB'lık sahte modeller ve **geçici** sentetik bir
> test seti var. `[DOLDURULACAK]` ile işaretli değerler kartta ölçülünce yazılacak.

## Problem ve kullanım senaryosu

Deprem gibi afetlerden sonra arama-kurtarma ekipleri hasarlı binalara girmeden önce içeride ne
olduğunu bilmek ister: nerede yürünebilir zemin var, kapılar nerede, yolu kapatan moloz ya da
eşya var mı, içeride insan var mı. Elde taşınan ya da küçük bir robota takılan bir RGB-D kamerayla
bu bilgiyi çıkaran bir sistem, ekibe girişten önce bir kat planı taslağı verebilir.

Sistem her kareyi altı sınıfa ayırır: zemin, duvar/yapı, kapı, mobilya, insan, eşya/engel. Bu sınıfları
kameranın kendi hareketinden hesaplanan konumla birleştirip 5 cm çözünürlüklü 3B semantik bir harita
ve zeminden türetilen 2B bir occupancy grid üretir.

İşlemin bulutta değil kartta (uçta) yapılmasının gerekçeleri:

- **Bağlantı yok:** Afet bölgesinde ve bina içinde mobil ağ çoğu zaman çöker; betonarme içinde Wi-Fi de
  zayıflar. Sistem internetsiz çalışmak zorunda.
- **Gecikme:** Harita, kamerayı taşıyan kişi ya da robot hareket ederken güncellenmeli. 30 fps RGB-D
  akışını (yaklaşık 27 MB/s ham veri) bir sunucuya gönderip sonucu beklemek mümkün değil.
- **Güç ve taşınabilirlik:** O1, pil ile beslenebilecek küçük bir kart. Segmentasyon modeli C7x-MMA
  hızlandırıcısında çalıştığı için CPU, odometri ve füzyona kalır.
- **Gizlilik:** Görüntülerde kazazedeler olabilir; ham görüntü cihazdan çıkmaz, yalnızca harita çıkar.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A: 4× Cortex-A53 @ 1,4 GHz, 2× C7x-MMA toplam 4 TOPS, 4 GB RAM).
- **Kamera:** Intel RealSense D435i. Aktif stereo derinlik + RGB + IMU (BMI055 ivmeölçer ve jiroskop).
  Kartın USB 3 portuna USB-C kablo ile bağlanır. Akışlar: renk 640×480 BGR8 ve derinlik 640×480 Z16,
  30 fps; derinlik renge hizalanır (`rs.align`). Kayıtta ayrıca gyro ve accel alınır.
- **Güç / taşıma:** [DOLDURULACAK: güç kaynağı, kameranın nasıl tutulduğu ya da robota nasıl takıldığı]

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

Üç bağımlılık dosyası var:

| Dosya | Nerede | İçerik |
|---|---|---|
| `requirements.txt` | Kart (Jüri Heyeti de bunu kurar) | Yalnızca `opencv-python-headless`. numpy ve onnxruntime **bilerek yok**: takım venv'i referans ortamın paketlerini gördüğü için TI'ın TIDL destekli onnxruntime'ı ve onun numpy'si kullanılır. Buraya onnxruntime yazılsaydı TI sürümünü gölgeler, hızlandırıcı kullanılamazdı. |
| `requirements-demo.txt` | Kart, yalnızca kayıt ve canlı demo | `pyrealsense2` (değerlendirmede gerekmez) |
| `requirements-gelistirme.txt` | **Yalnızca bilgisayar** (Python 3.10) | numpy, onnxruntime (CPU), onnx, pytest. Kartta kurmayın. |

```bash
# Kurulum (kartta, takım klasöründe; root, /opt/t3-edgeai-env yüklü)
pip install -r requirements.txt
pip install -r requirements-demo.txt          # yalnızca kayıt / canlı demo için
# Gerçek model hazır olunca model/indir.txt ile iner; TIDL artifact'ları model/tidl_artifacts/ altına

# Uygulamayı çalıştırma (canlı D435i -> MP4 + harita)
sudo python3 -m src.canli --video demo.mp4 --cikti cikti/canli

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gallipoli-gemstone
```

Diğer komutlar (takım klasöründen):

```bash
# D435i ile kayıt: 60 sn, her 3. kare, derinlik filtreleri açık -> kayitlar/seqNN/
sudo python3 -m src.kaydet --cikti kayitlar --sure 60 --her 3 --filtre

# Kayıtlı bir klasörle demo (kamera gerekmez)
python3 -m src.canli --kayit kayitlar/seq01 --video demo.mp4 --cikti cikti/seq01
```

### Bilgisayarda (TIDL olmadan) deneme

Bilgisayarda Python 3.10 ile, onnxruntime'ın CPU sağlayıcısı ve sahte modelle tüm hat çalışır:

```bash
cd takimlar/gallipoli-gemstone
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements-gelistirme.txt

# Birim ve uçtan uca testler
python3 -m pytest src/testler

# degerlendir.sh'ı ortam değişkenlerini elle vererek çalıştırma -> /tmp/gg-cikti/sonuc.json
TAKIM_DIZINI="$PWD" TEST_SETI="$PWD/test-seti" CIKTI_DIZINI=/tmp/gg-cikti bash degerlendir.sh
cat /tmp/gg-cikti/sonuc.json
```

Gerçek model yokken `sonuc.json`'daki `metrik_adi` değeri `mIoU (SAHTE MODEL)` olur ve
`ek_metrikler.sahte_model` 1'dir; bu sayı hiçbir şey ifade etmez.

### Kod düzeni

| Yol | Görev |
|---|---|
| `src/segmentasyon.py` | onnxruntime oturumu (TIDL → CPU), ön/son işleme |
| `src/metrikler.py` | Karışıklık matrisi, IoU, mIoU, piksel doğruluğu; TUM zaman eşleştirme, Umeyama, ATE |
| `src/degerlendir.py` | `degerlendir.sh`'ın çağırdığı değerlendirme; `sonuc.json` |
| `src/odometri.py` | ORB + derinlik + PnP-RANSAC kareler arası odometri |
| `src/fuzyon.py` | 5 cm seyrek semantik voksel harita, occupancy grid, PLY |
| `src/sekans.py` | Bir sekansı uçtan uca işleme (değerlendirme ve demo ortak) |
| `src/veri/` | Kendi kayıtlarımızın ve OpenLORIS-Scene'in okuyucuları |
| `src/kaydet.py`, `src/canli.py` | D435i kaydı ve canlı demo (değerlendirmede kullanılmaz) |
| `training/` | Eğitim defteri, TIDL derleme betiği, **yalnızca test için** sahte model ve **geçici** sentetik test seti üreticileri |
| `docs/kararlar.md` | Belirsiz kurallarda verilen kararlar ve varsayımlar |
| `docs/kartta-dogrula.md` | Kartta denenmesi gerekenler ve komutları |

## Model

- **Mimari:** U-Net, MobileNetV2 kodlayıcı (`segmentation-models-pytorch`, decoder kanalları
  128-64-48-32-16), giriş 320×256 (genişlik × yükseklik), 6 sınıf. ArgMax modelin içinde.
- **Model biçimi:** ONNX, opset 11. Giriş `giris` [1, 3, 256, 320] float32 NCHW RGB, normalizasyon modelin
  dışında (ImageNet ortalama/sapması, `src/segmentasyon.py`). Çıkış `sinif` [1, 1, 256, 320] int64.
  TIDL int64 ArgMax çıkışını kabul etmezse aynı modelin `seg_logits.onnx` sürümü kullanılır; ArgMax
  o durumda CPU'da numpy ile yapılır.
- **Model dosyaları:** [DOLDURULACAK: HuggingFace bağlantısı; `model/indir.txt`'e SHA256 ile yazılacak]. Şu an
  `model/` altında yalnızca `training/sahte_model.py` ile üretilen, **YALNIZCA TEST İÇİN** olan sahte
  modeller var (`sahte_seg_argmax.onnx`, `sahte_seg_logits.onnx`; birkaç KB, ağırlıklar rastgele).
- **Görev türü:** Anlamsal bölütleme (semantic segmentation), RGB-D odometri ve 3B füzyonla birlikte.
- **Başarım metriği ve gerekçesi:** **mIoU**, yani yalnızca test setinin gerçek etiketinde en az bir pikseli
  bulunan sınıfların IoU ortalaması. 255 olan pikseller sayılmaz (`docs/kararlar.md` §1).
  - Sınıflar çok dengesiz: zemin ve duvar piksellerin çoğunu kaplar, insan ve kapı azdır. Piksel doğruluğu
    büyük sınıflara bakar; haritalamada ise önemli olan tam da az görülen sınıflardır (insan, kapı,
    engel). mIoU her sınıfa eşit ağırlık verir.
  - IoU hem yanlış pozitifi hem yanlış negatifi cezalandırır. Occupancy grid'de zemin sanılan bir engel
    (yanlış pozitif zemin) de, engel sanılan zemin de yol planını bozar.
  - Ek metrikler: sınıf bazlı IoU, piksel doğruluğu, FPS, gecikme. `test-seti/sekanslar/` varsa
    odometri başarı oranı ve gerçek yörünge varsa ATE RMSE (ölçeksiz Umeyama hizalaması, TUM tanımı).
- **Eğitim verisi:** NYU Depth v2'nin etiketli 1449 karesi (Kinect, iç mekân; HuggingFace
  `wyrx/NYUDepthv2_seg` kopyası). NYU-40 etiketleri 6 sınıfa indirildi (eşleme tablosu
  `training/egitim_v1_nyu.ipynb` 5. hücrede); etiketsiz pikseller 255. Veri setinin kendi eğitim/test
  ayrımı kullanıldı. [DOLDURULACAK: eğitim/test örnek sayıları]
- **Test verisi:** **GEÇİCİ:** `test-seti/` içinde `training/sentetik_test_seti.py` ile üretilmiş 8
  şematik sahne var (640×480 JPEG + tek kanallı 8 bit PNG maske, 255 sınırlarda). Yalnızca hattı
  denemek içindir. Teslimden önce eğitimde kullanılmamış, D435i ile çekilmiş ve elle etiketlenmiş
  gerçek iç mekân kareleriyle değiştirilecek. [DOLDURULACAK: örnek sayısı, etiketleme aracı, çekim yerleri]
  Biçim: [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats),
  anlamsal bölütleme. İsteğe bağlı `test-seti/sekanslar/<ad>/` klasörü `src/kaydet.py` biçimindedir; içinde
  `gt.txt` (TUM) varsa ATE hesaplanır. Şu an yok, çünkü kendi kayıtlarımızda gerçek yörünge (GT) yok.
- **Eğitim süreci:** `training/egitim_v1_nyu.ipynb`, Kaggle/Colab GPU (T4). 80 epoch, batch 16, AdamW
  (öğrenme hızı 3e-4, ağırlık çürümesi 1e-4), ısınma + kosinüs, sınıf ağırlıklı çapraz entropi, kırpma/çevirme/renk
  artırımı. Kodlayıcı ImageNet ağırlıklarıyla başlar. [DOLDURULACAK: gerçek eğitim süresi ve test mIoU'su]
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools (SDK 11.0) ile bilgisayarda, `training/tidl_derle.py`
  (TIDLCompilationProvider, 8 bit, eğitim görüntüleriyle kalibrasyon). **Henüz denenmedi**
  (`docs/kartta-dogrula.md`). Artifact'lar kartta `model/tidl_artifacts/` altında aranır.
- **Hızlandırıcıda / CPU'da çalışan kısım:**

  | Modül | Nerede | Ayrıntı |
  |---|---|---|
  | U-Net + MobileNetV2 (Conv, BN, ReLU6, Resize ×2, Concat) | **C7x-MMA (TIDL)** | Tüm katmanlar TIDL'in desteklediği işlemler. [DOLDURULACAK: derleme raporundaki alt grafik sayısı] |
  | ArgMax (model sonu) | C7x-MMA ya da CPU | int64 çıkış TIDL'de desteklenmezse CPU'ya düşer ya da `seg_logits` + numpy ArgMax kullanılır. [DOLDURULACAK: kartta doğrulanacak] |
  | Ön işleme (küçültme, normalizasyon), son işleme (en yakın komşuyla büyütme) | A53 CPU | OpenCV/numpy |
  | Odometri (ORB, eşleştirme, PnP-RANSAC + LM) | A53 CPU | 320×240'ta, OpenCV |
  | Füzyon (voksel oyları), occupancy grid | A53 CPU | Vektörize numpy, her 4. piksel |
  | Kamera, hizalama, filtreler | D435i + A53 CPU | librealsense |

  TIDL yoksa ya da artifact klasörü bulunamazsa tüm model CPU'da çalışır. Kullanılan sağlayıcı loglanır ve
  `sonuc.json`'da `ek_metrikler.tidl` (1/0) olarak yazılır.
- **Hazır model kullanıldıysa:** Hazır bir segmentasyon modeli kullanılmadı; yalnızca kodlayıcı ImageNet
  ön-eğitimli ağırlıklarla başlatıldı (segmentation-models-pytorch üzerinden torchvision MobileNetV2 ağırlıkları).

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde kartta elde edilen sonuçlar: [DOLDURULACAK: gerçek model ve gerçek test setiyle]

| | Değer |
|---|---|
| mIoU | [DOLDURULACAK] |
| FPS | [DOLDURULACAK] |
| Gecikme ortalama / p95 (ms) | [DOLDURULACAK] |
| Piksel doğruluğu | [DOLDURULACAK] |
| Sınıf bazlı IoU (zemin / duvar / kapı / mobilya / insan / eşya) | [DOLDURULACAK] |
| Odometri ms/kare, uçtan uca demo FPS | [DOLDURULACAK] |

Hızlandırıcı (TIDL) ile yalnız CPU karşılaştırması (`python3 -m src.degerlendir ... --cpu`): [DOLDURULACAK:
iki çalışmanın FPS ve mIoU farkı; 8 bit nicemlemenin doğruluğa etkisi]

Bilgisayarda (x86, CPU, sahte model) yapılan hat denemesi geçerli bir `sonuc.json` üretti. Sahte modelin
metrik değeri anlamsız olduğu için buraya yazılmadı.

## Demo videosu

[DOLDURULACAK: YouTube bağlantısı. Video `src/canli.py --video` ile değil, kartı, kamerayı ve ekranı gösteren kesintisiz bir çekimle hazırlanacak; test setindeki mekânlardan farklı bir ortamda çekilecek.]

## Bu yarışmadaki katkı

[DOLDURULACAK: proje bu yarışma için mi geliştirildi, yoksa önceki bir çalışmadan mı türetildi?]

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic):** Takım klasörünün iskeleti; değerlendirme, metrik (mIoU, ATE/Umeyama),
  odometri, füzyon, veri okuyucu, kayıt ve demo kodlarının ve birim testlerinin ilk sürümü; sahte model
  ve sentetik test seti üreticileri; bu README'nin ve `docs/` belgelerinin taslağı.
- [DOLDURULACAK: takımın kullandığı diğer araçlar ve üretilen kodun nasıl gözden geçirildiği]

## Takım ve lisans

- **Takım:** gallipoli-gemstone
- **Takım Kaptanı:** [DOLDURULACAK: GitHub kullanıcı adı]
- **Üyeler:** [DOLDURULACAK: GitHub kullanıcı adları]
- **Danışman:** [DOLDURULACAK: var / yok]
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

  | Ad | Kullanım | Lisans | Bağlantı |
  |---|---|---|---|
  | NYU Depth Dataset V2 | Eğitim verisi | Açık bir lisans belirtilmemiş; yalnızca araştırma amaçlı yayımlanmış. [DOLDURULACAK: HuggingFace kopyasının (`wyrx/NYUDepthv2_seg`) lisans alanını kontrol edin] | https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html |
  | OpenLORIS-Scene | Odometri/ATE denemesi (yalnızca okunur, değiştirilmez, dağıtılmaz) | CC BY-ND 4.0 | https://lifelong-robotic-vision.github.io/dataset/scene |
  | Intel RealSense SDK (librealsense, pyrealsense2) | Kamera erişimi; `src/kaydet.py` `align-depth2color.py` örneğine dayanır | Apache 2.0 | https://github.com/realsenseai/librealsense |
  | segmentation-models-pytorch | Model mimarisi (eğitimde) | MIT | https://github.com/qubvel-org/segmentation_models.pytorch |
  | torchvision MobileNetV2 ImageNet ağırlıkları | Kodlayıcının başlangıç ağırlıkları | BSD 3-Clause | https://github.com/pytorch/vision |
  | OpenCV (opencv-python-headless) | Görüntü işleme, ORB, PnP | Apache 2.0 | https://github.com/opencv/opencv-python |
  | ONNX Runtime (TI sürümü dahil) | Çıkarım | MIT | https://github.com/microsoft/onnxruntime |
  | TI edgeai-tidl-tools | TIDL derlemesi | [DOLDURULACAK: kullanılan sürümün lisansı] | https://github.com/TexasInstruments/edgeai-tidl-tools |
  | NumPy | Sayısal hesap | BSD 3-Clause | https://numpy.org |
  | ONNX (`onnx` paketi) | Sahte model üretimi (yalnızca geliştirme) | Apache 2.0 | https://github.com/onnx/onnx |
  | pytest | Testler (yalnızca geliştirme) | MIT | https://pytest.org |

  ATE ve Umeyama hizalaması GPL lisanslı araçlar (ör. evo) kullanılmadan sıfırdan yazıldı.
