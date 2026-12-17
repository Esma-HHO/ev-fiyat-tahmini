# İstanbul’da konut fiyatı tahmini

**Esma Hacıhasanoğlu (1306230007) · İbrahim Ercan Gedik (1306220062)**<br>
Makine öğrenmesi dönem projesi • Aralık 2026

## 1 / Problem ve veri seçimi

Bir dairenin özelliklerinden yola çıkarak 2027, 2028 veya 2029 son çeyreğinde kaç TL’ye ilana konabileceğini tahmin ediyoruz. Bu sürekli sayısal hedef için iki regresyon kullanıyoruz. İlki benzer evlerin aynı dönemdeki fiyat farklarını, ikincisi piyasanın zaman içindeki değişimini öğreniyor. Sonuçlar, konut arayanların farklı vadeleri karşılaştırabileceği nominal TL senaryolarıdır.

[Kaggle İstanbul ilanları](https://www.kaggle.com/datasets/brahimenesulusoy/istanbul-apartment-prices-2026) 14–19 Mart 2026 arasında derlenen 24.767 kayıt ve 30 sütun içeriyor. Bu kadar kısa bir dönem yıllık değişimi öğrenmek için yetersiz. Bu yüzden [BIS Türkiye nominal konut fiyat endeksinin FRED serisini](https://fred.stlouisfed.org/series/QTRN628BIS) de kullandık. Yerel kopya 2010 ilk çeyrek ile 2026 ikinci çeyrek arasında 66 gözlem içeriyor.

## 2 / Veri incelemesi

![İlan dağılımı ve alan](figures/eda.png)

**Şekil 1.** Yüksek fiyatlar sağ kuyruğu uzatıyor. Logaritma bu etkiyi azaltıyor. Benzer büyüklükteki dairelerin fiyatları farklı olduğu için konum ve bina özellikleri de kullanıldı.

Standart dairelere odaklanmak için kapsamı 20–350 m², 500 bin–100 milyon TL, en fazla 8 oda, 2 salon, 100 yaş ve 1–6 banyo ile sınırladık. Banyo bilgisi eksik kayıtlar tutuldu. Bu filtrelerden sonra 24.489 ilan kaldı. Medyan fiyat 6.750.000 TL oldu.

> İlan fiyatı satıcının talebidir. Gerçekleşen satış tutarı ve pazarlık payı veri setinde ölçülmüyor.

---

## 3 / İlanların ön işlemesi

Net alan, oda, salon, bina yaşı, banyo ve site bilgisi sayısal girdilerdir. 229 eksik banyo değeri medyanla tamamlanır. StandardScaler farklı ölçeklerin Ridge üzerindeki etkisini dengeler. İlçe ve ilçe ile birleştirilen mahalle adları en sık değerle tamamlanıp one-hot kodlanır. Beşten az görülen kategoriler gruplanır.

İlan kimliği ve fiyattan türetilen metrekare fiyatı dışarıda bırakıldı. Her eğitim katı kendi dönüşümlerini öğrendi. Hedef ln(1 + fiyat) ölçeğinde öğrenildi ve exp(tahmin) − 1 ile TL’ye çevrildi.

## 4 / Algoritmalar ve optimizasyon

19.591 ilan eğitim, 4.898 ilan test için ayrıldı. İlanların tümü aynı döneme ait olduğu için bu aşamada rastgele ayrım kullanıldı. Rastgelelik tohumu 42 idi. Beş katlı çapraz doğrulamada önce varsayılan modeller, ardından RandomizedSearchCV ile model başına beş aday ölçüldü.

| Model | Arama uzayı | Aramada seçilen |
|---|---|---|
| Ridge | alpha 0,1 / 1 / 10 / 50 / 100 | 0,1 |
| Random Forest | ağaç 30/60, derinlik 10/16/20, yaprak alt sınırı 1/2/4 | 30 / 16 / 2 |
| XGBoost | ağaç 200/400, derinlik 3/5/7, öğrenme oranı 0,03/0,05/0,1 | 400 / 7 / 0,03 |

Ridge doğrusal katsayıları cezalandırır. Random Forest bağımsız ağaçların sonuçlarını ortalar. XGBoost hatayı azaltmak için ağaçları sırayla ekler.

## 5 / İlan modeli sonuçları

| Model | CV önce | CV arama | Test RMSE | Test MAE | R² |
|---|---:|---:|---:|---:|---:|
| XGBoost | 5,057 | 5,200 | 4,951 | 2,361 | 0,788 |
| Ridge | 5,410 | 5,399 | 5,222 | 2,473 | 0,764 |
| Random Forest | 5,178 | 5,624 | 5,277 | 2,567 | 0,759 |

Hatalar milyon TL cinsindendir. CV sütunları RMSE gösterir. Arama adayları arasında en düşük CV hatasını XGBoost verdi. Arama yalnızca Ridge’i iyileştirdi. Yönergedeki seçim kuralıyla kaydedilen XGBoost, varsayılan XGBoost’tan yaklaşık 143 bin TL daha yüksek CV hatası verdi. Gelecek çalışmada varsayılan ayar da adaylara eklenebilir.

---

## 6 / Hatalar ve zaman modeli

![Test ve önem](figures/model.png)

**Şekil 2.** Soldaki çizgi kusursuz tahmini gösteriyor. Sağda her sütunun üç kez karıştırılmasıyla oluşan ortalama RMSE artışı görülüyor. Bu ölçü modelin girdiye bağımlılığını gösterir.

RMSE büyük sapmaları daha fazla cezalandırır. MAE tipik hata büyüklüğünü mutlak sapmaların ortalamasıyla verir. 20 milyon TL üzerindeki test ilanlarında MAE 9,68 milyon TL, kalanlarda 1,54 milyon TL oldu. R² değeri modelin aynı dönemdeki test fiyatlarının varyansının yaklaşık %79’unu açıkladığını gösteriyor.

![Endeks](figures/index.png)

**Şekil 3.** Türkiye nominal fiyat endeksinin değişim hızı sabit kalmıyor. Her vade için ayrı Ridge modeli son dört çeyreğin log değişimlerinden ileriye dönük toplam log değişimi öğrenir. Ceza katsayısı 1 olarak sabitlendi.

Mart 2026 birinci çeyreğe karşılık geliyor. İkinci çeyreğe geçişte gerçekleşmiş endeks oranını kullandık. Sonrasını tahmin ettik. Örneğin 2027 sonu ikinci çeyrekten altı çeyrek ileridedir. Tahmini endeksin 2026 ilk çeyrek endeksine oranı, baz ilan fiyatıyla çarpılır.

---

## 7 / Geçmişe dönük doğrulama

Her vade için son 12 hedef çeyreği tek tek geriye dönük sınadık. Her turda eğitim verisi hedef tarihten ilgili vade kadar önce kesildi. Karşılaştırma yöntemi endeksin son bilinen düzeyde sabit kaldığını varsayıyor.

| Hedef | Vade | Ridge MAPE | Sabit endeks MAPE |
|---|---:|---:|---:|
| 2027 sonu | 6 çeyrek | %19,86 | %44,02 |
| 2028 sonu | 10 çeyrek | %50,87 | %68,90 |
| 2029 sonu | 14 çeyrek | %75,98 | %84,32 |

MAPE, her tahminin mutlak hatasının gerçekleşen değere oranlarının yüzde ortalamasıdır. Satırlardaki hatalar geçmişte aynı uzaklıkta yapılan endeks tahminlerine aittir. Örtüşen test dönemleri bağımsız kabul edilemez.

## 8 / Web uygulaması

![Tahmin](figures/form.png)

**Şekil 4.** Streamlit ilçe seçimine göre mahalle listesini günceller. Sekiz özellik kayıtlı modele iletilir. Hedef yıl ilgili endeks katsayısını seçer. Grafik her çeyrek için ayrı modelin ürettiği senaryoyu gösterir.

---

## 9 / Model karşılaştırması ve sınırlılıklar

![Karşılaştırma](figures/karsilastirma.png)

**Şekil 5.** İkinci sekme aynı dönem ilan testini ve zaman sıralı endeks testini ayrı gösteriyor.

Türkiye geneli endeksinin İstanbul’daki her mahalleyi aynı oranda etkilediğini varsaydık. Tek bir dairenin gelecekteki ilanını izleyen veri olmadığı için iki aşamanın birlikte gelecekteki ev bazlı doğruluğu bilinmiyor. Bina yaşlanması, tadilat, faiz ve enflasyon ayrı girdiler olarak modellenmedi. Tutarlar enflasyondan arındırılmadı.

> Uzak vadedeki hata büyüklüğü özellikle 2029 için yüksek belirsizliğe işaret ediyor. Daha güçlü bir test için yıllara yayılan İstanbul ilanlarına ve bölgesel endekslere ihtiyaç var.
