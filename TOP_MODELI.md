# MatchTracker top modeli v1

Oyuncu tespiti için COCO modeli, top için tek sınıflı model kullanılır. Aşağıdaki örnekte modeller ayrı çalışır. Kendi kayıtlarınız için yeni bir çıktı klasörü seçin.

```powershell
.venv\Scripts\python.exe src/run_pipeline.py --input videos/match1.mp4 --outputs-dir outputs/new_ball_run --model yolo11s.pt --detect-ball --ball-model models/matchtracker_ball_v1.pt --ball-conf 0.06 --imgsz 1280 --roi-mode green --no-team-video
```

## Tekrar üretim

Proje kökünde sanal ortamla sırasıyla aşağıdaki komutlar çalıştırılır. Eğitim mevcut yerel v1 ağırlıklarını günceller. Veri hazırlama betikleri yalnızca PiVzSaJR50k kaydı içindir.

```powershell
.venv\Scripts\python.exe src/prepare_derby.py
.venv\Scripts\python.exe src/train_derby_filter.py
.venv\Scripts\python.exe src/evaluate_derby.py
.venv\Scripts\python.exe src/score_derby.py
.venv\Scripts\python.exe src/train_ball.py
.venv\Scripts\python.exe src/benchmark_ball.py
.venv\Scripts\python.exe src/preview_ball.py
```

İlk dört adım eski filtre deneyi için üretilen verileri hazırlar. Eski filtre etiketlerinde arma hataları var. Yeni eğitim betiği bu hataları derbi videosunun tam kare incelemesine göre düzeltir. Değerlendirme ve önizleme için imageio-ffmpeg gerekir.

## Kapsam

- Başlangıç ağırlıkları YOLO11n. Eğitim verisi 53 pozitif merkez, 285 otomatik izlenmiş yakın kare ve 35 negatif kırpım içerir. Konum ve kutu boyutları daha önceki YOLO11s önerilerine dayanır. Etiketlerde hata kalabilir.
- Eğitim 20–3620, doğrulama 3800–4660 ve test 4890–6190 video saniyelerinden örneklenir. Yayın tekrarları aynı pozisyonu farklı bölümlerde gösterebilir.
- Doğrulamada 20, testte 43 kırpım bulunur. Bu örnekler önceden aday bulunmuş karelerden geldiği için tam maç performansını temsil etmez.
- Tam kare deneyi derbideki 10 ve diğer iki kayıttaki 7 görünür topu kullanır. Ek olarak derbiden 6 topsuz kare kontrol edilir. Önceki derbi test noktaları tekrar kullanılır. Eğitim bu kayıtlardaki test karelerini kullanmaz.
- Karşılaştırmada her modelden 0,06 güven eşiğini geçen en yüksek skorlu tek aday değerlendirilir. Merkez hatası en fazla 15 piksel ise isabet sayılır. Giriş uzun kenarı tam karede 1280, kırpımda 512 pikseldir. Hatalı konum hem yanlış tespit hem kaçırılan top olarak sayılır.
- Sonuçlar outputs/derby/ball_v1_clean içinde tutulur. compare.mp4 videonun 4891–4909 saniyelerini gösterir. Daireler model tahminidir. Çizilen dairelerin sayısı başarı ölçüsü değildir.
