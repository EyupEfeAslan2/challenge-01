# Kararlar ve varsayımlar

Kurallarda belirsiz kalan ya da birden çok yolu olan konularda verilen kararlar ve gerekçeleri.

## 1. mIoU tanımı

- **Karar:** mIoU, yalnızca **gerçek etikette en az bir pikseli bulunan** sınıfların IoU ortalamasıdır.
  Maskede 255 olan pikseller hiçbir hesaba katılmaz (ne gerçek ne tahmin tarafında).
- Test setinde hiç bulunmayan bir sınıfın IoU'su `ek_metrikler`'e yazılmaz. Böyle bir sınıf yalnızca
  tahminde görünüyorsa, yanlış pozitif pikseller diğer sınıfların IoU'sunu zaten düşürür.
- **Gerekçe:** Bu tanım standarttır (Cityscapes, ADE20K değerlendirmeleri). Test setinde hiç geçmeyen
  bir sınıfın IoU'su tanımsızdır; 0 sayılırsa ortalama, modelin başarımıyla ilgisi olmadan düşer.
- `training/egitim_v1_nyu.ipynb` içindeki `degerlendir()` zaten bu tanımı kullanıyor: karışıklık
  matrisinin satırları gerçek etiket (`e * C + t`), `gorulen = k.sum(1) > 0` gerçek etikette bulunan
  sınıflar ve ortalama yalnızca bunlar üzerinden alınıyor. Defterde değişiklik gerekmedi.
- Uygulama: `src/metrikler.py` (`miou`, `sinif_iou`); testi `src/testler/test_metrikler.py`.

## 2. `requirements.txt` içinde numpy ve onnxruntime yok

- `olcum/calistir.py` takım venv'ini `--system-site-packages` ile açar ve `requirements.txt`'i bu
  venv'e kurar. Venv'e kurulan PyPI `onnxruntime`'ı referans ortamdaki TI onnxruntime'ını
  (`t3-onnxruntime`, TIDLExecutionProvider içerir) gölgeler ve hızlandırıcı kullanılamaz. TI
  onnxruntime belirli bir numpy sürümüyle derlendiği için numpy de yazılmadı.
- `requirements.txt`: yalnızca `opencv-python-headless==4.10.0.84`. Python 3.10 + aarch64 wheel'i var
  (`cp37-abi3-manylinux_2_17_aarch64`; PyPI'dan indirilerek doğrulandı). numpy'yi yükseltmez,
  çünkü `numpy>=1.21.2` gereksinimi kartta karşılanıyor olmalı (kartta doğrulanacak:
  `docs/kartta-dogrula.md`).
- Bilgisayarda geliştirme için `requirements-gelistirme.txt` var (numpy, onnxruntime, onnx, pytest).
  `kontrol.py` bu dosyaya bakmaz, Jüri Heyeti de kurmaz.

## 3. Sahte model

- Gerçek model hazır değilken hat, `training/sahte_model.py` ile üretilen ve **yalnızca test için**
  olan birkaç KB'lık modellerle denenir: `model/sahte_seg_argmax.onnx` ve `model/sahte_seg_logits.onnx`.
  Arayüzleri gerçek modelle aynıdır (giriş `giris` [1,3,256,320] float32, opset 11). İçlerinde yalnızca
  2 Conv + 1x1 Conv + Resize (+ ArgMax) var; ağırlıklar rastgele.
- `src/segmentasyon.py` önce `model/seg_argmax.onnx`, sonra `model/seg_logits.onnx` dosyasını arar.
  İkisi de yoksa sahte modele düşer ve bunu yüksek sesle bildirir. Bu durumda `sonuc.json`'daki
  `metrik_adi`'na `(SAHTE MODEL)` eklenir, böylece sahte bir sonuç gerçek sanılmaz.
- Gerçek model 26 MB civarında olduğu için repoya konmayacak; HuggingFace'e yüklenip
  `model/indir.txt`'e gerçek SHA256 ile yazılacak.

## 4. Model çıkışı: argmax ya da logits

Defterin notuna göre TIDL, ArgMax çıkışını genellikle 8 bit bekliyor; int64 çıkışlı `seg_argmax.onnx`
derlenemeyebilir ya da ArgMax CPU'da kalabilir. Bu yüzden `Segmentasyon` sınıfı iki türü de kabul eder:
çıkış [1,1,H,W] ise doğrudan sınıf indeksi, [1,C,H,W] ise ArgMax numpy'de yapılır.

## 5. Kod düzeni

- Modüller paket olarak çalışır: takım klasöründen `python3 -m src.degerlendir`. Testler:
  `python3 -m pytest src/testler`.
- Poz yardımcıları (kuaterniyon, TUM dosyaları) `src/geometri.py`'de; metrikler ve odometri
  bunu ortak kullanır.
- ATE için `zaman_eslestir`, TUM `associate.py`'deki açgözlü eşleştirmeyi izler. Aday olarak her
  damganın en yakın iki komşusu alınır (vektörize). Varsayılan en büyük fark 20 ms'dir.
- ATE ölçeksiz (SE(3)) Umeyama hizalamasıyla hesaplanır, çünkü RGB-D odometri metrik ölçek üretir.
  Ölçekli (Sim(3)) seçenek de var (`olcekli=True`).

## 6. OpenLORIS-Scene okuyucusu (`src/veri/openloris.py`)

- **Lisans:** CC BY-ND 4.0 (resmi indirme sayfası: "derivative datasets" dağıtılamaz). Bu yüzden veri
  değiştirilmeden okunur. Her işlem bellekte yapılır, diske türetilmiş veri yazılmaz. Veri repoya ve
  `test-seti/`'ne konmaz; okuyucunun testi klasöre dosya eklenmediğini de denetler.
- **Varsayımlar:** Resmi sayfa paket biçimini yalnızca "png/csv/yaml, TUM'a benzer" diye tanımlıyor.
  Klasör yapısını henüz görmedik. Varsayılanlar `OpenlorisAyar` ile değiştirilebilir:
  - `color.txt` ve `aligned_depth.txt`: TUM `rgb.txt` gibi `zaman göreli_yol` satırları. Virgülle
    ayrılmış (csv) satırlar ve başlık satırı da kabul edilir. Liste dosyası yoksa `color/` ve
    `aligned_depth/` klasörleri taranır ve dosya adı zaman damgası sayılır.
  - Derinlik: 16 bit, değer × 0,001 = metre (resmi SSS'de "scaled by a factor of 1000").
    `aligned_depth` renge hizalıdır (resmi sensör tablosu).
  - `groundtruth.txt`: TUM biçimi. Ofis sahnesinde OptiTrack, diğerlerinde LiDAR SLAM'den geliyor.
    Ayrı bir `groundtruth.zip` olarak da dağıtılıyor. GT damgaları kamera damgalarından farklıdır
    ve resmi sayfaya göre damgalara rastgele sapma eklenmiştir. ATE'de zaman eşleştirme bu yüzden
    gerekli; ofset gerekiyorsa `zaman_eslestir(..., ofset=)` ile verilebilir.
  - `sensors.yaml`: pyyaml bağımlılığı eklememek için düzenli ifadeyle okunur. Önce `d400_color`
    ya da `color` bölümü aranır. `fx/fy/cx/cy` anahtarları, `intrinsics: [fx, fy, cx, cy]` ya da
    3x3 `K`/`data` matrisi kabul edilir. Okunamazsa `OpenlorisAyar(ic=IcParametreler(...))` ile
    elle verilir.
- Renk ve derinlik zaman damgaları en yakın komşuyla (en fazla 20 ms) eşleştirilir.
- Bilinen sorun (resmi sayfa): office1-6'da 1560244316.03 anında bir derinlik karesi eksik. Eşleşmeyen
  kare atlanır.
- Gerçek paketi indirdiğimizde varsayımları doğrulayıp bu bölümü güncelleyeceğiz.

## 7. Odometri (`src/odometri.py`)

- ORB + derinlikten 3B + PnP-RANSAC, kareler arası (anahtar kare yok). İlk sürüm için en basit ve
  en hızlı yol; sürüklenme (drift) birikir.
- Görüntü 0,5 ölçekle küçültülür (640×480 → 320×240). ORB `nlevels=4`, sonra anahtar noktalar
  `cornerSubPix` ile alt piksele iyileştirilir. Sentetik sahnede bu iki adım, kareler arası öteleme
  hatasını yaklaşık 5 cm'den 1 cm'nin altına indirdi. Sorun, piramit seviyelerinde kaba kalan
  ORB konumlarıydı.
- RANSAC EPnP ile yapılır, ardından inlier'larla Levenberg-Marquardt iyileştirmesi (`solvePnPRefineLM`)
  gelir. 15'ten az inlier varsa ya da kareler arası öteleme 0,5 m'yi aşarsa kare reddedilir. Bu
  durumda poz korunur ve o kare haritaya işlenmez.
- Dünya çerçevesi ilk kameranın çerçevesidir (y aşağı). IMU ile yerçekimi hizalaması henüz yok.
  Occupancy grid, ilk karede kameranın yere yaklaşık paralel tutulduğunu varsayar.

## 8. Füzyon (`src/fuzyon.py`)

- 5 cm voksel, **seyrek** yapı: sıralı int64 anahtarlar (eksen başına 19 bit, ±13 km) + (N, 6) sınıf
  oyları. 20×20×4 m'lik yoğun bir ızgara 12,8 M voksel × 6 sınıf eder; bu 150 MB'ı aşar ve 4 GB
  RAM'li kartta gereksiz yer kaplar.
- Kare başına derinliğin her 4. pikseli kullanılır (640×480 → 160×120). 0,2–4 m dışındaki derinlikler
  atılır, çünkü D435i'nin gürültüsü uzaklıkla karesel artar. En az 2 gözlemi olmayan vokseller
  çıktıya girmez.
- Occupancy grid (x-z düzlemi) ROS map_server kuralıyla yazılır: 254 boş, 0 dolu, 205 bilinmeyen.
  Zemin yüksekliği, zemin voksellerinin y medyanıdır. Zeminden 0,10–1,80 m yükseklikteki zemin dışı
  vokseller dolu sayılır. Çıktılar: `<ad>_occupancy.png`, `<ad>_occupancy.json` (orijin, çözünürlük)
  ve `<ad>_vokseller.ply` (sınıf renkli).

## 9. Değerlendirmede sekanslar ve zamanlama

- `test-seti/sekanslar/<ad>/` yalnızca `src/kaydet.py` biçimindedir (`kalibrasyon.json` olan klasörler).
  `gt.txt` (TUM) varsa ATE hesaplanır. Kendi kayıtlarımızda GT yok, OpenLORIS de lisansı ve boyutu
  yüzünden test setine konamaz. Bu yüzden klasör şu an yok ve adım sessizce atlanıyor.
- Isınma: "ilk 5 kare" yerine ilk görüntüyle 5 kez, zamanlanmadan çıkarım yapılır. Böylece test seti
  5 örnekten küçük olsa da çalışır ve tüm örnekler hem metriğe hem gecikmeye girer.
- Gecikme = ön işleme + model + son işleme (orijinal boyuta büyütme). Dosya okuma ve metrik hesabı
  dahil değildir. Yalnızca modelin süresi ayrıca `ek_metrikler.model_ort_ms` alanına yazılır.
  FPS = 1000 / ortalama gecikme (tek akış).

## 10. Kayıt (`src/kaydet.py`)

- Temel: librealsense `align-depth2color.py` (Apache 2.0). Örnekten alınan satırlar kodda
  `[örnekten]` diye işaretli.
- IMU (gyro + accel) video ile aynı pipeline'a değil, callback'li ayrı bir pipeline'a bağlanır. Video
  pipeline'ı frameset eşitlemesi yaptığı için IMU örnekleri aynı pipeline'da gecikebilir ya da
  düşebilir.
- Derinlik filtreleri (`--filtre`), hizalanmış derinliğe uygulanır. Böylece kaydedilen derinlik
  renkle piksel piksel uyumlu kalır. Varsayılan kapalıdır, çünkü temporal filtre hareket sırasında
  iz bırakabilir.
- PNG yazımı ayrı bir iş parçacığında yapılır (sıkıştırma 1). Kuyruk dolarsa kare atlanır ve sonunda
  sayısı loglanır. Kamera hiç bekletilmez.
- Baştaki 30 kare otomatik pozlama otursun diye kaydedilmez (`--isinma`).
- Zaman damgaları cihazın `get_timestamp()` değeridir (ms → s). IMU ile aynı saat alanındadır.
- pyrealsense2 `requirements.txt`'te değil, `requirements-demo.txt`'te. Değerlendirme buna bağımlı
  değildir.
