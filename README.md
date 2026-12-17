# İstanbul’da konut ilan fiyatı tahmini

- Esma Hacıhasanoğlu (1306230007)
- İbrahim Ercan Gedik (1306220062)

Bu Streamlit uygulaması, İstanbul’daki bir dairenin özelliklerinden yola çıkarak 2027, 2028 veya 2029 yılının son çeyreği için TL cinsinden tahmini ilan fiyatı gösterir. Sonuçlar Türkiye konut fiyat endeksine dayalı senaryolardır. Gerçek satış fiyatları farklı olabilir.

[Proje raporu](turkiye/report/proje_raporu.pdf) · [Veri analizi](turkiye/notebooks/01_eda.ipynb) · [Kaggle İstanbul ilanları](https://www.kaggle.com/datasets/brahimenesulusoy/istanbul-apartment-prices-2026) · [BIS Türkiye konut fiyat endeksi](https://fred.stlouisfed.org/series/QTRN628BIS)

## Kurulum

Proje Python 3.11 ile test edildi. Eğitilmiş model ve tahmin dosyaları hazır olduğu için ilk çalıştırmada eğitim gerekmez.

Projeyi henüz indirmediyseniz Git ile klonlayın. Sonraki komutları `requirements.txt` dosyasının bulunduğu ana klasörde çalıştırın.

```bash
git clone https://github.com/Esma-HHO/ev-fiyat-tahmini.git
cd ev-fiyat-tahmini
```

### macOS ve Linux

macOS’ta XGBoost için gereken OpenMP kütüphanesini Homebrew ile `brew install libomp` komutunu kullanarak kurun.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Uygulamayı çalıştırma

```bash
python -m streamlit run turkiye/app/app.py --server.port 8502 --server.address 127.0.0.1
```

Tarayıcıda [uygulamayı açın](http://127.0.0.1:8502). İlçe, mahalle ve hedef yılı seçip konut bilgilerini girin. **Fiyatı tahmin et** düğmesine basın. Model sonuçlarını ikinci sekmede karşılaştırabilirsiniz.

Sunucuyu durdurmak için terminalde **Ctrl+C** tuşlarına basın. Yeni bir terminal açtığınızda yalnızca sanal ortamı etkinleştirip çalıştırma komutunu tekrarlamanız yeterli.

## Testler

```bash
python -m unittest discover -s turkiye/tests
```

## Modeli yeniden eğitme (isteğe bağlı)

Aşağıdaki komutlar sırasıyla ilan modelini ve çeyreklik endeks tahminlerini yeniden üretir. Mevcut model ve sonuç dosyalarının üzerine yazar.

```bash
python turkiye/src/train.py
python turkiye/src/forecast.py
```
