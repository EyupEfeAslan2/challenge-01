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
