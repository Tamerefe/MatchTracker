# Top hareketi

`--detect-ball` açıkken top adayları konum, hız, boyut ve güven skoruna göre seçilir. Oyuncu kutusunun alt merkezine yakın son tespitte hızın aniden değişmesine izin verilir. Yakınlık gerçek temasın kanıtı değildir.

En az üç gözlemden sonra en fazla 120 ms süreyle tahmin yapılır. Son top görüntüsü beklenen konumun çevresinde aranır. Güçlü eşleşme bulunmazsa hız tahmini korunur. Tahminler ball_predictions.csv dosyasına, gözlemler ball.csv dosyasına yazılır. 320 ms üzerindeki kayıpta veya kamera kesiminde iz sıfırlanır.

Deneysel `--compensate-camera` seçeneği arka plan noktaları üzerinden kamera kayması ve yakınlaştırmayı tahmin eder. Varsayılan olarak kapalıdır. `--no-ball-motion` kare bazındaki eski seçimi çalıştırır.

## Deneyi tekrarlamak

Proje kökünde sanal ortamla sırayla çalıştırın.

```powershell
.venv\Scripts\python.exe src/motion_video.py
.venv\Scripts\python.exe src/collect_context.py
.venv\Scripts\python.exe src/benchmark_motion.py
.venv\Scripts\python.exe src/preview_motion_context.py
```

Türkiye–ABD maçından üç kesitte her 10 karenin son 3 karesinde aday listesi boşaltılır. Görüntü ve oyuncu tespitleri erişilebilir kalır. Referanslar en az 0,70 güvenli model tespitleridir. Yöntemlerin ayarları bu kesitlerde incelendiği için sonuç bağımsız doğruluk testi değildir. Kıyaslama önbellekteki oyuncu tespitlerini kullanır, ana analiz ise oyuncu takip kutularını kullanır. Sonuçlar outputs/motion/context_benchmark.csv dosyasındadır.
