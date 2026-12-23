<div align="center">

# PCB Kusur Tespiti

**Elektronik devre kartlarındaki üretim kusurlarını, kusursuz bir referans kartla karşılaştırarak bulan ve türünü belirleyen klasik görüntü işleme sistemi**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-arayüz-FF4B4B?logo=streamlit&logoColor=white)
![Derin öğrenme yok](https://img.shields.io/badge/derin%20öğrenme-yok-1F7A50)

<img src="docs/images/ornek_sonuclar.jpg" alt="Altı kusur türünden birer örneğin sistem tarafından işaretlenmiş hali" width="900">

</div>

| Test kartlarında | Sonuç |
|---|---|
| Kusur bulma F1 | **0,989** |
| Bulunan kusurun türünü doğru belirleme | **%98,6** |
| Döndürülmüş (±10°) görüntülerde F1 | **0,982** |
| Görüntü başına süre | ~1,9 sn |

> Sayısal Görüntü İşleme dersi projesi · Furkan Akkamış
> 📊 Sunum: [docs/PCB_Kusur_Tespiti_Sunum.pptx](docs/PCB_Kusur_Tespiti_Sunum.pptx)

---

## İçindekiler

- [Ne yapıyor?](#ne-yapıyor)
- [Veri seti](#veri-seti)
- [Nasıl çalışıyor?](#nasıl-çalışıyor)
- [Sonuçlar](#sonuçlar)
- [Arayüz](#arayüz)
- [Sınırlar](#sınırlar)
- [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma)
- [Proje yapısı](#proje-yapısı)

## Ne yapıyor?

Fabrikalarda devre kartları **AOI (Otomatik Optik Muayene)** makineleriyle kontrol edilir. Bu proje onların temel prensibini uygular: kontrol edilen kart, aynı modelin kusursuz hâliyle karşılaştırılır.

- **Girdi:** Kontrol edilecek kartın fotoğrafı ve kusursuz referans görüntüsü
- **Çıktı:** Her kusurun konumu, altı türden hangisi olduğu ve işaretlenmiş görüntü
- **Yöntem:** Tamamen klasik görüntü işleme. Sınıflandırma kural tabanlıdır, eğitim gerektirmez.

<img src="docs/images/siniflar.jpg" alt="Altı kusur türü: her görselde solda kusurlu kart, sağda referans" width="900">

<sub>Üst sıra: eksik delik, kenar oyuğu, kopuk yol. Alt sıra: kısa devre, çapak, fazla bakır. Her görselde solda kusurlu kart, sağda referans.</sub>

## Veri seti

[PCB Defects](https://www.kaggle.com/datasets/akhatova/pcb-defects) (Peking Üniversitesi Açık Laboratuvarı). Boyutu nedeniyle depoya eklenmedi.

| | |
|---|---|
| Etiketli görüntü | 693 |
| Döndürülmüş kopya (±10°) | 693 |
| Etiketli kusur | 2.953 |
| Kusur sınıfı | 6 (sınıf başına 482–503 kusur) |
| Kusursuz referans kart | 10 model |

Kusurlar kartlara sonradan yapay olarak eklenmiştir; veri setinde kusursuz test görüntüsü yoktur.

Aynı kartın görüntüleri hem ayarda hem testte kullanılmasın diye bölme **kart modeline göre** yapıldı:

| Küme | Kartlar | Görüntü | Kusur | Kullanım |
|---|---|---|---|---|
| Geliştirme | 01, 04, 05, 06, 07 | 421 | 1.582 | Eşik ve kural ayarı |
| Test | 08, 09, 10, 11, 12 | 272 | 1.371 | Yalnızca son ölçüm |

## Nasıl çalışıyor?

```
Hizalama → Parlaklık eşitleme → Toleranslı fark → Eşikleme + morfoloji → Bölge çıkarma → Sınıflandırma
```

### 1. Hizalama

ORB öznitelikleri eşleştirilir (Lowe oran testi 0,75), RANSAC ile homografi hesaplanır, ardından ECC ile piksel altı ince ayar yapılır. Düz görüntüler bile referansla piksel düzeyinde hizalı değildir; hizalama kapatılınca kesinlik 0,98'den 0,94'e düşer. Döndürülmüş görüntülerde ise hizalama olmadan karşılaştırma hiç yapılamaz.

<img src="docs/images/orb_eslesme.jpg" alt="Döndürülmüş kart ile referans arasındaki ORB eşleşmeleri" width="900">

### 2. Parlaklık eşitleme

Her renk kanalında test görüntüsünün ortalaması ve standart sapması referansa eşitlenir:

```
T' = (T − μT) · σR / σT + μR
```

Doymuş pikseller (≥ 250) hesaba katılmaz. Görüntü %30 karartıldığında bu adım olmadan F1 **0,016**'ya düşer, bu adımla **0,992** kalır.

### 3. Toleranslı fark görüntüsü

Düz fark alındığında küçük hizalama hataları her yol kenarında sahte kusur üretir. Bunun yerine referans, 3 piksellik gri tonlamalı genleşme ve aşınmayla bir "izin verilen aralığa" çevrilir:

```
D = max( T − genleşme(R),  aşınma(R) − T )
```

<img src="docs/images/tolerans.jpg" alt="Solda toleranssız farkta 28 bölge, sağda toleranslı farkta 6 bölge" width="900">

<sub>Aynı döndürülmüş görüntü. Solda düz fark: 28 bölge. Sağda toleranslı fark: 6 bölge, yani yalnızca gerçek kusurlar. F1 0,878'den 0,964'e çıkar.</sub>

### 4–5. Eşikleme, morfoloji, bölge çıkarma

Otsu eşikleme (alt sınır 16), 3×3 açma ve 7×7 kapama, 8-komşulu bağlı bileşenler. 40 pikselden küçük bölgeler elenir.

<img src="docs/images/adimlar.jpg" alt="Tek bir kısa devre üzerinde adımlar" width="900">

<sub>Soldan sağa: hizalanmış test, referans, fark görüntüsü, eşik ve morfoloji sonrası maske, sonuç.</sub>

### 6. Sınıflandırma: bakırın bağlantı yapısı

Kusurun türü şeklinden çok, bakır yollarla kurduğu ilişkiden anlaşılır:

| Durum | Koşul | Kusur |
|---|---|---|
| Ped üzerinde değişim | Bölgenin %25'inden fazlası ped | Eksik delik |
| Bakır kaybolmuş | Yol testte ikiye bölünmüş | Kopuk yol |
| Bakır kaybolmuş | Yol bağlı kalmış | Kenar oyuğu |
| Bakır eklenmiş | Referansta ayrı iki yola değiyor | Kısa devre |
| Bakır eklenmiş | Tek yola değiyor | Çapak |
| Bakır eklenmiş | Hiçbir yola değmiyor | Fazla bakır |

### 7. Güvenilirlik kontrolü

Hizalama sonrası ortalama gri fark 4'ü aşarsa sistem sonucun güvenilir olmadığını bildirir. Normal görüntülerde bu değer en fazla 3,2; referansla örtüşmeyen bir çekimde 7,5.

## Sonuçlar

Bulunan bölgenin merkezi etiket kutusunun içine düşüyorsa tespit doğru sayıldı. Etiket kutuları kusurun çevresine geniş çizildiği için IoU sonuçları ayrıca verildi.

| Küme | Kesinlik | Duyarlılık | F1 | Tür doğruluğu | Uçtan uca F1 | IoU ≥ 0,5 F1 |
|---|---|---|---|---|---|---|
| **Test** | 0,986 | 0,993 | **0,989** | %98,6 | 0,976 | 0,915 |
| **Test, döndürülmüş** | 0,972 | 0,993 | **0,982** | %98,1 | 0,964 | 0,909 |
| Geliştirme | 0,856 | 0,944 | 0,898 | %98,6 | 0,885 | 0,770 |
| Geliştirme, 1 çekim hariç | 0,979 | 0,946 | 0,962 | | | |

Uçtan uca F1, kusurun hem yerinin hem türünün doğru olmasını ister. Geliştirme kartlarındaki 252 yanlış alarmın 220'si referansla örtüşmeyen tek bir çekimden (`04_spurious_copper_11`) gelir; bu görüntü atılmadı, iki rakam da verildi.

<table>
<tr>
<td width="50%"><img src="results/karisiklik_matrisi.png" alt="Karışıklık matrisi"></td>
<td width="50%"><img src="docs/images/kural_ml.png" alt="Kural tabanlı, Random Forest ve SVM karşılaştırması"></td>
</tr>
<tr>
<td>En sık karışan çift kenar oyuğu ile kopuk yol: yolun ne kadar oyulunca "kopmuş" sayılacağı sınırda kalıyor.</td>
<td>Aynı 14 öznitelikle eğitilen SVM ve Random Forest kurallardan anlamlı ölçüde iyi değil. Kurallar eğitim istemediği için varsayılan.</td>
</tr>
<tr>
<td><img src="results/yontem_karsilastirma.png" alt="Yöntem karşılaştırması"></td>
<td><img src="results/dayaniklilik.png" alt="Dayanıklılık testleri"></td>
</tr>
<tr>
<td>Belirleyici olan toleranslı fark ve eşik seviyesi. Filtre türü, eşikleme yöntemi ve morfoloji, hizalama doğru yapıldığında sonucu değiştirmiyor.</td>
<td>Parlaklık, bulanıklık ve JPEG sıkıştırmaya dayanıklı. Zayıf nokta güçlü gürültü (σ = 20).</td>
</tr>
</table>

## Arayüz

Streamlit ile tarayıcıda çalışan bir arayüz. Veri setinden örnek seçilebilir ya da kendi kart ve referans görselleriniz yüklenebilir. Kusurlar türüne göre renkli işaretlenir, her kusur referansıyla yan yana gösterilir, sonuç PNG olarak indirilebilir.

<table>
<tr>
<td width="50%"><img src="docs/images/arayuz_sonuc.jpg" alt="Arayüz: sonuç sekmesi"></td>
<td width="50%"><img src="docs/images/arayuz_kusurlar.jpg" alt="Arayüz: kusurlar sekmesi"></td>
</tr>
</table>

## Sınırlar

- **Yapay kusurlar:** Kusurlar sonradan eklendiği için bu başarı gerçek üretim hatalarına doğrudan taşınamaz.
- **Sağlam kart testi yok:** Veri setinde kusursuz test görüntüsü olmadığı için sağlam kartlardaki yanlış alarm oranı ölçülemedi.
- **Güçlü gürültü:** σ = 20 gürültüde yanlış alarmlar artar, F1 0,261'e düşer.
- **Referans gerekir:** Yalnızca kusursuz referansı olan ve hizalanabilen kart modelleri için çalışır.
- **Test kartları tamamen görülmemiş sayılmaz:** İlk sürüm test kartlarında bir kez ölçüldü. Sonraki düzeltmeler ve eşikler geliştirme kartlarında seçildi.
- **Etiket eksikliği olabilir:** `09_short_01` görüntüsünde sistemin bulduğu etiketsiz bir bölge, referansta olmayan bir kısa devreye benziyor. Yalnızca bu görüntüde gözle kontrol edildi ve ölçümde yanlış alarm sayıldı.

## Kurulum ve çalıştırma

```bash
git clone https://github.com/FurkanAkkamis25/pcb-kusur-tespiti.git
cd pcb-kusur-tespiti
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

[Veri setini](https://www.kaggle.com/datasets/akhatova/pcb-defects) indirip `data/PCB_DATASET` altına açın, ardından arayüzü başlatın:

```bash
.venv/bin/streamlit run app.py
```

Değerlendirmeyi yeniden üretmek için:

```bash
.venv/bin/python scripts/evaluate.py
.venv/bin/python scripts/compare_classifiers.py
.venv/bin/python scripts/variants_clean.py
.venv/bin/python scripts/figures.py
```

## Proje yapısı

```
pcb/
  dataset.py      veri seti okuma, geliştirme/test bölmesi
  align.py        ORB + RANSAC + homografi, ECC ince ayar
  detect.py       parlaklık eşitleme, toleranslı fark, eşikleme, bölge çıkarma
  classify.py     öznitelikler ve bakır bağlantı kuralları
  metrics.py      eşleştirme, IoU, kesinlik/duyarlılık/F1
  pipeline.py     uçtan uca hat, güvenilirlik kontrolü, çizim
app.py            Streamlit arayüzü
scripts/          ayar, değerlendirme, sınıflandırıcı karşılaştırması, grafikler
results/          ölçümler (JSON) ve grafikler
docs/             sunum ve README görselleri
```

### Proje önerisinden farklar

- Histogram eşitleme yerine kanal bazlı parlaklık eşitleme kullanıldı.
- ECC ince hizalama, toleranslı fark görüntüsü ve güvenilirlik kontrolü eklendi.
