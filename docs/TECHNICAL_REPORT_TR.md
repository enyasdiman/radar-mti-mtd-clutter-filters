# Radar MTI, Staggered PRI ve MTD Kargaşa (Clutter) Bastırma Filtreleri — Teknik Rapor

## 1. Giriş ve Problem Tanımı
Yere yakın veya deniz/yağış ortamında çalışan darbe-Doppler radarlarında arazi, deniz yüzeyi ve meteorolojik yağış kaynaklı **kargaşa (clutter)** yankıları, hedef yankısından **30 ila 60 dB** daha güçlü olabilir. Termal gürültünün aksine kargaşa dar bantlı ve darbeler arası yüksek ilintilidir (temporally correlated). Bu projede sabit ve hareketli kargaşa bileşenlerini bastırarak zayıf hedefleri açığa çıkaran **FIR/IIR MTI**, **Kademeli PRI (Staggered PRI)** ve **MTD (Moving Target Detector)** filtre mimarileri tasarlanmış, hem **Python** hem **MATLAB R2025b** ortamlarında doğrulanmıştır.

---

## 2. Kargaşa İstatistiksel ve Spektral Modelleri
1. **Gauss Spektrumlu Kara ve Yağış Kargaşası:** İçsel kargaşa hareketi ($\sigma_v$, yaprak/rüzgar çalkantısı) ve ortalama hız $v_c$ için öz-kovaryans matrisi:
   $$R_c(\tau_m - \tau_n) = P_c \exp\!\left(-2\pi^2 \sigma_f^2 (\tau_m - \tau_n)^2\right) e^{j 2\pi f_c (\tau_m - \tau_n)}, \qquad \sigma_f = \frac{2\sigma_v}{\lambda}$$
2. **Ağır Kuyruklu Deniz Kargaşası (K-Dağılımı ve Weibull):** Yüksek çözünürlüklü ve düşük sıyrılma açılı deniz radarlarında genlik dağılımı Rayleigh'den sapar. Bu çalışmada **Bileşik-Gauss K-dağılımı** ($\text{Gamma}(\nu, 1/\nu)$ doku $\times$ ilintili Gauss benek) ve **Belleksiz Doğrusal Olmayan Dönüşüm (MNLT)** tabanlı ilintili **Weibull** modelleri gerçeklenmiştir.

---

## 3. FIR Gecikme Hattı İptal Ediciler, Öz-Vektör MTI ve Geri Beslemeli IIR MTI

### 3.1 Tasarım Ödünleşimleri
* **Binom FIR İptal Ediciler ($H(z)=(1-z^{-1})^N$):** Yalnızca $N$ darbelik sonlu geçici rejime (settling time) sahiptir; bu nedenle **faz dizili (phased-array) adım-taramalı** radarlarda çok kritiktir. Ancak mertebe arttıkça sıfır-Doppler çentiği genişler ve yavaş hedeflerde kazanç düşer ($-3\text{ dB}$ geçirme bandı oranı $N=1$'de `%66.7` iken $N=3$'te `%47.6`'ya iner).
* **Optimal Öz-Vektör (Eigen) İptal Edici:** Kovaryans matrisi $\boldsymbol{\rho}_c$'nin en küçük özdeğerine karşılık gelen özvektörü seçerek Rayleigh–Ritz sınırında maksimum İyileştirme Faktörü ($\mathrm{IF}_{\max}=1/\lambda_{\min}$) üretir.
* **Geri Beslemeli IIR MTI (Butterworth / Chebyshev):** Kutuplar sayesinde keskin bir yüksek geçiren kenar oluşturur ve PRF bandının **`%81.7`'sinde** düz geçirme bandı sağlar. Bedeli ise adım taramalı radarlarda güçlü kargaşa darbelerinin yarattığı **geçici çınlama (transient ringing)** süresidir; mekanik döner antenli sürekli tarama radarları için uygundur.

### 3.2 Sayısal İyileştirme Faktörü Karşılaştırması ($\sigma_f T = 0.01$, X-Band $9.5\text{ GHz}$, $\mathrm{PRF}=2\text{ kHz}$)

| Filtre Tipi | Analitik IF [dB] | Asimptotik Formül [dB] | Monte Carlo IF [dB] | SCV ($D_0=13$ dB) [dB] | $-3$ dB Geçirme Bandı |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Tekli FIR İptal Edici ($N=1$) | 27.05 | 27.05 | 27.05 | 14.05 | %66.7 |
| Çiftli FIR İptal Edici ($N=2$) | 51.10 | 51.08 | 50.93 | 38.10 | %54.3 |
| Üçlü FIR İptal Edici ($N=3$) | 73.39 | 73.36 | 73.41 | 60.39 | %47.6 |
| **Optimal 4-Tap Eigen MTI** | **77.35** | — | — | **64.35** | — |
| 4. Mertebe Chebyshev-I IIR | 69.87 | — | — | 56.87 | **%81.7** |

> **Not:** Python analitik çözümleri, Skolnik küçük-yayılım asimptotik denklemleri, 4000 koşumlu Monte Carlo simülasyonu ve MATLAB R2025b çıktıları `0.01–0.17 dB` hassasiyetle örtüşmektedir.

---

## 4. Kör Hızlar (Blind Speeds) ve Kademeli PRI (Staggered PRI) Tasarımı
Sabit $\mathrm{PRF}=2000\text{ Hz}$ ve $f_c=9.5\text{ GHz}$ ($\lambda = 3.156\text{ cm}$) için ilk kör hız:
$$v_{b1} = \frac{\lambda \cdot \mathrm{PRF}}{2} = 31.56\text{ m/s} \approx 113.6\text{ km/sa}$$
Bu hız kara araçları, İHA'lar ve hava hedefleri için kabul edilemez derecede düşüktür. `25:30:27:31` ($P=4$, toplam $=113$, $\gcd=1$) kademeli PRI dizisi kullanıldığında ilk gerçek çakışmalı kör hız:
$$v_{b,\mathrm{stag}} = \frac{113}{4} v_{b1} = 28.25 \times 31.56 = \mathbf{891.49\text{ m/s}}\; (\approx \text{Mach } 2.6)$$
değerine ötelenir.

**Kritik Mühendislik Bulgusu (Zamanla Değişen Vandermonde Ağırlıkları):** Düzensiz darbe aralıklarında sabit `[1, -2, 1]` binom ağırlıkları kullanıldığında birinci türev sıfırı bozulur ve $\mathrm{IF}$ değeri `51.10 dB`'den `45.95 dB`'ye düşer (`5.15 dB` kayıp). Buna karşılık her kademe fazında $\sum w_k (\tau_k-\tau_0)^m = 0$ Vandermonde sıfır-uzayı çözülerek elde edilen zamanla değişen ağırlıklar, hem erken kör hızları yok eder hem de **`51.15 dB`** İyileştirme Faktörünü kayıpsız geri kazanır.

---

## 5. Kargaşa-Kilitli (Clutter-Locked) Adaptif MTI ve Chebyshev MTD Filtre Bankası
Gerçek bir CPI sahnesinde ($128$ menzil hücresi $\times$ $64$ darbe) aynı anda üç farklı kargaşa katmanı ve üç zayıf hedef simüle edilmiştir:
* **Katman 1:** Tüm menzilde $+45\text{ dB}$ CNR durağan kara kargaşası ($\sigma_v=0.15\text{ m/s}$).
* **Katman 2:** Menzil kapısı `45..92` arasında $+28\text{ dB}$ CNR ve **$+5.5\text{ m/s}$** ortalama rüzgar hızına sahip yağmur fırtınası ($\sigma_v=0.35\text{ m/s}$).
* **Katman 3:** Menzil kapısı `95..128` arasında $+24\text{ dB}$ CNR K-dağılımlı ($\nu=1.8$) deniz kargaşası.

Sabit MTI filtresi durağan kara kargaşasını silerken $+5.5\text{ m/s}$ hızındaki yağmur kütlesini geçirmektedir. Tasarlanan **İki Aşamalı Menzil-Uyarlamalı Kargaşa-Kilitli MTI**:
1. Koruma hücreleri (guard cells) yardımıyla nokta hedefleri dışlayarak **Rummler darbe-çifti (pulse-pair)** öz-ilinti tahmincisiyle yağmur hızını **$+5.74\text{ m/s}$** olarak kestirir.
2. Yalnızca yağış tespit edilen menzil kapılarında karmaşık sıfır-noktalı $(1 - e^{j2\pi \hat{f}_w T}z^{-1})^2$ çentik filtresini devreye sokar.
3. Çıkışı $-45\text{ dB}$ yan kulakçık bastırmalı **Chebyshev MTD Doppler Filtre Bankası**na aktarır (`1.71 dB` maksimum straddle/scalloping kaybı).

### CPI Hedef Çıkarım Performansı

| Hedef | Menzil Kapısı | Hız [m/s] | Giriş SCNR [dB] | Çıkış MTD SCNR [dB] | Toplam SCNR Kazancı [dB] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **T1** (Kara Kargaşası Bölgesi) | 30 | +11.5 | −43.03 | +17.63 | **+60.66** |
| **T2** (Yağmur Fırtınası İçi) | 68 | −9.2 | −39.39 | +21.19 | **+60.58** |
| **T3** (Deniz Kargaşası Bölgesi) | 108 | +13.0 | −36.31 | +20.92 | **+57.23** |

---

## 6. Doğrulama ve Yeniden Üretim
* **Python Birim Testleri:** `python -m unittest discover -s tests -v` (5/5 test başarılı).
* **Deney ve Grafikler:** `python python/run_experiments.py` (`docs/figures/` altında 5 adet 300-DPI grafik ve `results/metrics_summary.json` üretir).
* **MATLAB Doğrulaması:** `matlab/mti_cancellers_and_staggered_pri.m` ve `matlab/mtd_range_doppler_demo.m` betikleri **MATLAB R2025b** üzerinde doğrudan çalıştırılarak doğrulanmıştır (`+51.77 dB` tek aşamalı yağış-kilitli MTD kazancı ve `0.00 dB` analitik IF uyumu).
