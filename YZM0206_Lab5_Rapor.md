# 🖼️ YZM0206 Lab 5: Görüntü İşleme ve Uzamsal Filtreleme (Image Processing & Spatial Filtering)

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5+-green.svg)
![NumPy](https://img.shields.io/badge/NumPy-1.21+-lightblue.svg)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.4+-orange.svg)

> **Üniversite Seviyesi Laboratuvar Raporu:** Dijital görüntüleme prensipleri, uzamsal filtreleme (convolution) ve görüntü bölütleme (segmentation) yöntemlerinin OpenCV ve NumPy kullanılarak uygulanması.

## 📑 İçindekiler
- [Uygulama 1: Renk Uzayı Dönüşümleri, Görüntü Negatifi ve İstatistikler](#-uygulama-1-renk-uzayı-dönüşümleri-görüntü-negatifi-ve-istatistikler)
- [Uygulama 2: Uzamsal Filtreleme (Spatial Filtering)](#-uygulama-2-uzamsal-filtreleme-spatial-filtering)
- [Uygulama 3: Grayscale ve Otsu Thresholding](#-uygulama-3-grayscale-ve-otsu-thresholding)
- [Uygulama 4: RGB Kanallarının Ayrılması](#-uygulama-4-rgb-kanallarının-ayrılması)
- [🚀 Nasıl Çalıştırılır?](#-nasıl-çalıştırılır)

---

## 🔬 Uygulama 1: Renk Uzayı Dönüşümleri, Görüntü Negatifi ve İstatistikler
Orijinal görüntü olan `lena.jpg` okunmuş ve çeşitli renk uzaylarına dönüştürülmüştür. İşlemlerde OpenCV'nin optimize edilmiş renk uzayı dönüşüm fonksiyonları kullanılmıştır.

### Görsel Çıktılar
| BGR (Orijinal) | RGB | YCrCb | HSV | Negatif `g(x,y) = 255 - f(x,y)` |
|:---:|:---:|:---:|:---:|:---:|
| ![](outputs\1_bgr.jpg) | ![](outputs\1_rgb.jpg) | ![](outputs\1_ycrcb.jpg) | ![](outputs\1_hsv.jpg) | ![](outputs\1_negative.jpg) |

### Görüntü İstatistikleri ve Histogram
Görüntünün BGR matrisi üzerinden çıkarılan temel istatistikleri ve renk frekansı histogramı aşağıda verilmiştir.
> 📊 **Hesaplanan Değerler:** **Min: 0, Max: 255, Median: 117.00, Mean: 119.74**

![Histogram](outputs\1_histogram.png)

---

## 🛠️ Uygulama 2: Uzamsal Filtreleme (Spatial Filtering)
Filtreleme işlemi sırasında görüntünün sınırlarında oluşan matris taşmalarını (edge effect/veri kaybı) önlemek amacıyla tüm filtrelere manuel olarak **Zero Padding (`cv2.BORDER_CONSTANT`)** uygulanmıştır.

### 2.1 Mean ve Gaussian Blur Filtreleri
| Filtre Tipi | 3x3 Kernel | 5x5 Kernel |
|:---:|:---:|:---:|
| **Mean Blur** | ![](outputs\2_mean_3x3.jpg) | ![](outputs\2_mean_5x5.jpg) |
| **Gaussian Blur** | ![](outputs\2_gauss_3x3.jpg) | ![](outputs\2_gauss_5x5.jpg) |

> 💡 **Teknik Yorum (3x3 vs 5x5 Kernel Arasındaki Filtreleme Farkı):** 
> Kernel boyutu 3x3'ten 5x5'e çıkarıldığında, konvolüsyon işlemine (convolution) dahil edilen komşu piksel sayısı artar. Uzamsal alanda gerçekleşen bu genişleme, frekans alanında (frequency domain) filtrenin **Alçak Geçiren (Low-Pass)** karakteristiğini güçlendirir. Bu durum, yüksek frekanslı bileşenlerin (kenarlar, ince hatlar ve gürültüler) daha fazla sönümlenmesine neden olur. Sonuç olarak, 5x5 kernel 3x3'e kıyasla görüntüyü çok daha pürüzsüz (smooth) fakat yapısal detaylarını kaybetmiş (blurred) hale getirir.

### 2.2 Laplacian Filtresi (Kenar Tespiti)
Görüntüdeki keskin değişimleri ve kenarları vurgulamak için 2. derece türev alan Laplacian filtresi uygulanmıştır. Negatif piksel değerlerini korumak için `cv2.CV_64F` derinliğinde işlem yapılmış ve ardından normalize edilmiştir.

| Laplacian (3x3 Kernel) | Laplacian (5x5 Kernel) |
|:---:|:---:|
| ![](outputs\2_laplacian_3x3.jpg) | ![](outputs\2_laplacian_5x5.jpg) |

### 2.3 Gürültü Ekleme ve Median Filtresi ile Gürültü Temizleme
Görüntüye sentetik olarak homojen şekilde `%2 Salt` ve `%2 Pepper` (Tuz-Biber) gürültüsü eklenmiş, ardından bu gürültü doğrusal olmayan bir filtre olan **Median Filter** ile temizlenmiştir.

| Tuz-Biber Gürültülü Görüntü | Median Filtresi ile Temizlenmiş (5x5) |
|:---:|:---:|
| ![](outputs\2_noisy.jpg) | ![](outputs\2_median_filtered.jpg) |

---

## 🌓 Uygulama 3: Grayscale ve Otsu Thresholding
Görüntünün otomatik olarak binarize edilmesi (0 veya 255) için piksel yoğunluğu histogramının bimodal (iki tepeli) yapısını baz alan **Otsu Metodu** kullanılmıştır.

| Gri Seviye (Grayscale) | Otsu Thresholding (Binary) |
|:---:|:---:|
| ![](outputs\3_gray.jpg) | ![](outputs\3_otsu_binary.jpg) |

> 🎯 **Otsu algoritması tarafından tespit edilen optimal eşik (Threshold) değeri:** **`112.0`**

---

## 🎨 Uygulama 4: RGB Kanallarının Ayrılması
Görüntüyü oluşturan üç temel renk bileşeni (Kırmızı, Yeşil, Mavi) kendi kanallarında (matris boyutlarında) ayrıştırılmıştır.

| Kırmızı (R) Kanalı | Yeşil (G) Kanalı | Mavi (B) Kanalı |
|:---:|:---:|:---:|
| ![](outputs\4_channel_R.jpg) | ![](outputs\4_channel_G.jpg) | ![](outputs\4_channel_B.jpg) |

### 🧠 RGB'den Grayscale'e Doğrusal (Lineer) Dönüşüm Teorisi
Renkli bir görüntüyü Grayscale'e (gri tonlamalı) dönüştürürken aritmetik bir ortalama olan `(R+G+B)/3` formülü yerine, insan gözünün fotoreseptör yapısını temel alan şu lineer dönüşüm formülü uygulanır:

**`Y = 0.299R + 0.587G + 0.114B`**

Bu katsayıların bilimsel sebebi şöyledir:
- 🟢 **Yeşil (G - %58.7):** İnsan gözündeki koni hücreleri yeşil dalga boyuna çok daha fazla duyarlıdır. Bu sebeple ağırlığı en yüksektir.
- 🔴 **Kırmızı (R - %29.9):** Kırmızıya olan duyarlılık orta düzeydedir.
- 🔵 **Mavi (B - %11.4):** İnsan gözünün parlaklık algısında en az duyarlı olduğu renk mavidir.

Bu lineer ağırlıklandırma sayesinde oluşturulan gri tonlamalı görüntü, orijinal renkli versiyonunun algısal parlaklığını (luminance) en doğru şekilde korur.

---

## 🚀 Nasıl Çalıştırılır?

1. Bağımlılıkları yükleyin:
   ```bash
   pip install opencv-python numpy matplotlib
   ```
2. Bu dizinde orijinal bir `lena.jpg` olduğundan emin olun.
3. Python betiğini çalıştırın:
   ```bash
   python kod.py
   ```
4. İşlenen tüm görüntüler `outputs/` klasörüne kaydedilecek ve bu Markdown raporu otomatik olarak güncellenecektir!
