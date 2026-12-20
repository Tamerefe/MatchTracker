# Top modeli v2

Mevcut analiz komutuna `--detect-ball --ball-model models/matchtracker_ball_v2.pt --ball-conf 0.06 --imgsz 1280` eklenir. Oyuncu modeli ayrı kalır. V1 ve uygulamanın varsayılan ayarları korunmuştur.

## Veri ve test

Brezilya–Norveç, Kanada–Fas, Fransa–İngiltere ve İsviçre–Kolombiya özetlerinden 77 pozitif ve 65 negatif örnek seçildi. V1'in kutularını merkez alan görüntüler incelendi. Belirsiz adaylar dışarıda bırakıldı. Aynı pozitif kareden üç farklı kırpım ve negatiflerden birer kırpım üretildi. Derbi eğitiminden 88 eski örnek eklendi. 384 görüntünün hepsi bağımsız değil.

İspanya–Arjantin doğrulamasında 13 pozitif ve 16 negatif kırpım kullanıldı. Türkiye–ABD testinde 24 örnekten 12 top merkezi ve 7 topsuz kare elle işaretlendi. Beş belirsiz kare puanlanmadı. 1080p görüntüde en yüksek güvenli tek aday, 0,06 eşik ve 15 piksel merkez toleransı kullanıldı. Yanlış konum hem yanlış tespit hem kaçırma sayılır. Bu deney tam maç performansını ölçmez.

## Yeniden çalıştırma

Proje kökünde sanal ortamla sırasıyla aşağıdaki komutlar çalıştırılır. İlk iki adım veri ve v2 model dosyasını yeniden yazar. V1 ağırlıkları, temiz derbi veri seti ve derbi test noktaları gereklidir. Örnekleme sırası değişirse etiketler yeniden incelenmelidir.

```powershell
.venv\Scripts\python.exe src/prepare_v2.py
.venv\Scripts\python.exe src/train_v2.py
.venv\Scripts\python.exe src/benchmark_v2.py
.venv\Scripts\python.exe src/preview_v2.py
```

Sonuçlar outputs/ball_v2 altında bulunur. summary.csv kayıt bazında sonuçları, benchmark.csv kareleri, manifest.csv eğitim kaynaklarını içerir. compare.mp4 iki modelin on saniyelik tahminlerini gösterir.
