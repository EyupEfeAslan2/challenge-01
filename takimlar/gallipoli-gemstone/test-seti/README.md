# test-seti/

**GEÇİCİ:** Buradaki 8 örnek `training/sentetik_test_seti.py` ile üretilmiş şematik sahnelerdir.
Yalnızca değerlendirme hattını denemek için konmuştur. Teslimden önce, eğitimde kullanılmamış ve
etiketlenmiş gerçek D435i görüntüleriyle değiştirilecektir.

Biçim: [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats),
anlamsal bölütleme.

```
test-seti/
├── siniflar.txt          sınıf adları, model sırasıyla (0 zemin ... 5 esya_engel)
├── goruntuler/<ad>.jpg   RGB görüntü
└── maskeler/<ad>.png     aynı boyutta, tek kanallı 8 bit; piksel = sınıf no, 255 = yok sayılan
```

İsteğe bağlı `sekanslar/<ad>/` klasörü varsa odometri ve ATE adımı da çalışır; biçimi ana README'nin
"Model" bölümünde anlatılıyor.

Test verisi kişisel veri ya da kişiyi tanımlayabilecek bilgi içermez (şartname md. 8).
