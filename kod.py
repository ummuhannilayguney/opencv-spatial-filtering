import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def setup_environment(dir_name="outputs"):
    """Çıktı klasörünü oluşturur."""
    os.makedirs(dir_name, exist_ok=True)

def save_image(filename, image, is_rgb=False):
    """Görüntüyü outputs klasörüne kaydeder ve yolunu döndürür."""
    filepath = os.path.join("outputs", filename)
    if is_rgb:
        # matplotlib veya manuel birleştirilmiş RGB formatındaki görüntüleri kaydederken BGR'ye dönüştür
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filepath, image)
    return filepath

def plot_histogram(image_bgr, filename):
    """Görüntünün RGB kanalları için histogramını hesaplar ve kaydeder."""
    plt.figure()
    colors = ('b', 'g', 'r')
    for i, col in enumerate(colors):
        hist = cv2.calcHist([image_bgr], [i], None, [256], [0, 256])
        plt.plot(hist, color=col)
        plt.xlim([0, 256])
    
    plt.title('Görüntü Histogramı (B, G, R)')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.grid(alpha=0.3)
    
    filepath = os.path.join("outputs", filename)
    plt.savefig(filepath)
    plt.close()
    return filepath

def application_1(image_bgr):
    """Uygulama 1: Renk uzayı dönüşümleri, negatif, histogram ve istatistikler."""
    results = {}
    
    # Renk uzayı dönüşümleri
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    
    results['bgr'] = save_image("1_bgr.jpg", image_bgr)
    results['rgb'] = save_image("1_rgb.jpg", image_rgb, is_rgb=True)
    results['ycrcb'] = save_image("1_ycrcb.jpg", image_ycrcb)
    results['hsv'] = save_image("1_hsv.jpg", image_hsv)
    
    # Görüntü negatifi: g(x,y) = 255 - f(x,y)
    image_negative = 255 - image_bgr
    results['negative'] = save_image("1_negative.jpg", image_negative)
    
    # Histogram
    results['hist'] = plot_histogram(image_bgr, "1_histogram.png")
    
    # İstatistikler (Tüm matris üzerinden hesaplanmıştır)
    min_val = np.min(image_bgr)
    max_val = np.max(image_bgr)
    median_val = np.median(image_bgr)
    mean_val = np.mean(image_bgr)
    
    results['stats'] = f"Min: {min_val}, Max: {max_val}, Median: {median_val:.2f}, Mean: {mean_val:.2f}"
    return results

def application_2(image_bgr):
    """Uygulama 2: Uzamsal Filtreleme (Gaussian, Mean, Laplacian) ve Median Filtresi."""
    results = {}
    border_type = cv2.BORDER_CONSTANT # Zero Padding
    
    # 1. Mean (Average) Filter
    mean_3x3 = cv2.blur(image_bgr, (3, 3), borderType=border_type)
    mean_5x5 = cv2.blur(image_bgr, (5, 5), borderType=border_type)
    results['mean_3x3'] = save_image("2_mean_3x3.jpg", mean_3x3)
    results['mean_5x5'] = save_image("2_mean_5x5.jpg", mean_5x5)
    
    # 2. Gaussian Filter
    gauss_3x3 = cv2.GaussianBlur(image_bgr, (3, 3), 0, borderType=border_type)
    gauss_5x5 = cv2.GaussianBlur(image_bgr, (5, 5), 0, borderType=border_type)
    results['gauss_3x3'] = save_image("2_gauss_3x3.jpg", gauss_3x3)
    results['gauss_5x5'] = save_image("2_gauss_5x5.jpg", gauss_5x5)
    
    # 3. Laplacian Filter
    # Kesme (clipping) ve negatif değerleri korumak için CV_64F kullanılıp mutlak değere dönüştürülür.
    laplacian_3x3 = cv2.Laplacian(image_bgr, cv2.CV_64F, ksize=3, borderType=border_type)
    laplacian_3x3 = cv2.convertScaleAbs(laplacian_3x3)
    laplacian_5x5 = cv2.Laplacian(image_bgr, cv2.CV_64F, ksize=5, borderType=border_type)
    laplacian_5x5 = cv2.convertScaleAbs(laplacian_5x5)
    
    results['laplacian_3x3'] = save_image("2_laplacian_3x3.jpg", laplacian_3x3)
    results['laplacian_5x5'] = save_image("2_laplacian_5x5.jpg", laplacian_5x5)
    
    # 4. Gürültü (Noise) Ekleme ve Median Filtresi
    noisy_image = image_bgr.copy()
    h, w, _ = noisy_image.shape
    
    # Tuz-Biber (Salt and Pepper) gürültüsü
    salt_mask = np.random.rand(h, w) < 0.02
    pepper_mask = np.random.rand(h, w) < 0.02
    noisy_image[salt_mask] = 255 # Beyaz pikseller (Salt)
    noisy_image[pepper_mask] = 0   # Siyah pikseller (Pepper)
    
    results['noisy'] = save_image("2_noisy.jpg", noisy_image)
    
    # cv2.medianBlur borderType almadığı için, Zero Padding etkisini 
    # manuel olarak copyMakeBorder ile gösteriyoruz.
    pad = 5 // 2
    padded_noisy = cv2.copyMakeBorder(noisy_image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    median_filtered_padded = cv2.medianBlur(padded_noisy, 5)
    # Eklediğimiz padding'i kırparak orijinal boyuta döndürüyoruz
    median_filtered = median_filtered_padded[pad:-pad, pad:-pad]
    
    results['median_filtered'] = save_image("2_median_filtered.jpg", median_filtered)
    return results

def application_3(image_bgr):
    """Uygulama 3: Grayscale dönüşümü ve Otsu Thresholding."""
    results = {}
    
    gray_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    results['gray'] = save_image("3_gray.jpg", gray_image)
    
    # Otsu Thresholding ile Binarizasyon
    threshold_value, binary_image = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    results['otsu_binary'] = save_image("3_otsu_binary.jpg", binary_image)
    results['otsu_threshold_value'] = threshold_value
    return results

def application_4(image_bgr):
    """Uygulama 4: RGB kanallarını ayırma ve Grayscale lineer dönüşümü."""
    results = {}
    
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    R, G, B = cv2.split(image_rgb)
    
    # Kanalları renkli gösterebilmek için diğer kanalları sıfırlayarak merge ediyoruz
    zeros = np.zeros_like(R)
    img_R = cv2.merge([R, zeros, zeros])
    img_G = cv2.merge([zeros, G, zeros])
    img_B = cv2.merge([zeros, zeros, B])
    
    results['channel_R'] = save_image("4_channel_R.jpg", img_R, is_rgb=True)
    results['channel_G'] = save_image("4_channel_G.jpg", img_G, is_rgb=True)
    results['channel_B'] = save_image("4_channel_B.jpg", img_B, is_rgb=True)
    
    return results

def generate_markdown_report(res1, res2, res3, res4):
    """Tüm sonuçları bir araya getirip markdown formatında laboratuvar raporu oluşturur."""
    report_content = f"""# 🖼️ YZM0206 Lab 5: Görüntü İşleme ve Uzamsal Filtreleme (Image Processing & Spatial Filtering)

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
| ![]({res1['bgr']}) | ![]({res1['rgb']}) | ![]({res1['ycrcb']}) | ![]({res1['hsv']}) | ![]({res1['negative']}) |

### Görüntü İstatistikleri ve Histogram
Görüntünün BGR matrisi üzerinden çıkarılan temel istatistikleri ve renk frekansı histogramı aşağıda verilmiştir.
> 📊 **Hesaplanan Değerler:** **{res1['stats']}**

![Histogram]({res1['hist']})

---

## 🛠️ Uygulama 2: Uzamsal Filtreleme (Spatial Filtering)
Filtreleme işlemi sırasında görüntünün sınırlarında oluşan matris taşmalarını (edge effect/veri kaybı) önlemek amacıyla tüm filtrelere manuel olarak **Zero Padding (`cv2.BORDER_CONSTANT`)** uygulanmıştır.

### 2.1 Mean ve Gaussian Blur Filtreleri
| Filtre Tipi | 3x3 Kernel | 5x5 Kernel |
|:---:|:---:|:---:|
| **Mean Blur** | ![]({res2['mean_3x3']}) | ![]({res2['mean_5x5']}) |
| **Gaussian Blur** | ![]({res2['gauss_3x3']}) | ![]({res2['gauss_5x5']}) |

> 💡 **Teknik Yorum (3x3 vs 5x5 Kernel Arasındaki Filtreleme Farkı):** 
> Kernel boyutu 3x3'ten 5x5'e çıkarıldığında, konvolüsyon işlemine (convolution) dahil edilen komşu piksel sayısı artar. Uzamsal alanda gerçekleşen bu genişleme, frekans alanında (frequency domain) filtrenin **Alçak Geçiren (Low-Pass)** karakteristiğini güçlendirir. Bu durum, yüksek frekanslı bileşenlerin (kenarlar, ince hatlar ve gürültüler) daha fazla sönümlenmesine neden olur. Sonuç olarak, 5x5 kernel 3x3'e kıyasla görüntüyü çok daha pürüzsüz (smooth) fakat yapısal detaylarını kaybetmiş (blurred) hale getirir.

### 2.2 Laplacian Filtresi (Kenar Tespiti)
Görüntüdeki keskin değişimleri ve kenarları vurgulamak için 2. derece türev alan Laplacian filtresi uygulanmıştır. Negatif piksel değerlerini korumak için `cv2.CV_64F` derinliğinde işlem yapılmış ve ardından normalize edilmiştir.

| Laplacian (3x3 Kernel) | Laplacian (5x5 Kernel) |
|:---:|:---:|
| ![]({res2['laplacian_3x3']}) | ![]({res2['laplacian_5x5']}) |

### 2.3 Gürültü Ekleme ve Median Filtresi ile Gürültü Temizleme
Görüntüye sentetik olarak homojen şekilde `%2 Salt` ve `%2 Pepper` (Tuz-Biber) gürültüsü eklenmiş, ardından bu gürültü doğrusal olmayan bir filtre olan **Median Filter** ile temizlenmiştir.

| Tuz-Biber Gürültülü Görüntü | Median Filtresi ile Temizlenmiş (5x5) |
|:---:|:---:|
| ![]({res2['noisy']}) | ![]({res2['median_filtered']}) |

---

## 🌓 Uygulama 3: Grayscale ve Otsu Thresholding
Görüntünün otomatik olarak binarize edilmesi (0 veya 255) için piksel yoğunluğu histogramının bimodal (iki tepeli) yapısını baz alan **Otsu Metodu** kullanılmıştır.

| Gri Seviye (Grayscale) | Otsu Thresholding (Binary) |
|:---:|:---:|
| ![]({res3['gray']}) | ![]({res3['otsu_binary']}) |

> 🎯 **Otsu algoritması tarafından tespit edilen optimal eşik (Threshold) değeri:** **`{res3['otsu_threshold_value']}`**

---

## 🎨 Uygulama 4: RGB Kanallarının Ayrılması
Görüntüyü oluşturan üç temel renk bileşeni (Kırmızı, Yeşil, Mavi) kendi kanallarında (matris boyutlarında) ayrıştırılmıştır.

| Kırmızı (R) Kanalı | Yeşil (G) Kanalı | Mavi (B) Kanalı |
|:---:|:---:|:---:|
| ![]({res4['channel_R']}) | ![]({res4['channel_G']}) | ![]({res4['channel_B']}) |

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
"""
    with open("YZM0206_Lab5_Rapor.md", "w", encoding="utf-8") as f:
        f.write(report_content)

def main():
    image_path = "lena.jpg"
    
    if not os.path.exists(image_path):
        print(f"HATA: '{image_path}' bulunamadı. Lütfen resmi betiğin bulunduğu dizine ekleyin.")
        return

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        print("HATA: Görüntü okunamadı! Lütfen geçerli bir format olduğundan emin olun.")
        return

    print("İşlemler başlatılıyor. Lütfen bekleyin...")
    setup_environment()
    
    print("-> Uygulama 1: Renk uzayları ve istatistikler hesaplanıyor...")
    res1 = application_1(image_bgr)
    
    print("-> Uygulama 2: Uzamsal filtrelemeler (Zero Padding ile) yapılıyor...")
    res2 = application_2(image_bgr)
    
    print("-> Uygulama 3: Otsu Thresholding uygulanıyor...")
    res3 = application_3(image_bgr)
    
    print("-> Uygulama 4: Kanallar ayrılıyor...")
    res4 = application_4(image_bgr)
    
    print("-> Rapor oluşturuluyor...")
    generate_markdown_report(res1, res2, res3, res4)
    
    print("\nTüm işlemler başarıyla tamamlandı!")
    print("-> Sonuç görselleri 'outputs/' klasörüne kaydedildi.")
    print("-> Proje raporu 'YZM0206_Lab5_Rapor.md' dosyasına kaydedildi.")

if __name__ == "__main__":
    main()
