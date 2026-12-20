# eFootball devre analizi

Aşağıdaki PowerShell komutları mevcut sanal ortamı kullanır. Her maç için ayrı ve boş bir çıktı klasörü seçin. Klasör adı paneldeki analiz seçicisinde görünür.

```powershell
$video = "videos/eFootball™_Match1.mp4"
$out = "outputs/ef_half"
.venv\Scripts\python.exe src/efootball.py $video $out
.venv\Scripts\python.exe src/ef_radar.py $video $out
.venv\Scripts\python.exe src/run_pipeline.py --input $video --outputs-dir $out --model yolo11s.pt --imgsz 960 --roi-mode green --detect-ball --ball-conf 0.12 --no-team-video --heatmaps
.venv\Scripts\python.exe src/ef_radar.py $video $out --filter-camera
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8519
```

- İlk komut grubu 16:9 görüntüde sabit konumlu Türkçe devre ekranını ve maç içi skoru okur. Saatteki rakamlardan alınan örnekler `src/ef_digits.png` içinde 0–9 sırasındadır. Her on karede bir örnek alınır. Geçerli bir tablo en az üç kez görülmelidir. Kayıtta birden fazla tablo varsa en sık okunan seçilir.
- `efootball_stats.csv` oyun ekranındaki sayıları içerir. `score_history.csv` aynı skorun art arda üç örnekte görüldüğü dizinin ilk karesini verir. Gol ile tabelanın görünmesi arasında gecikme olabilir.
- `radar.csv` deneysel bir ölçümdür. Türkiye kırmızı, İspanya beyaz ve kontrol işareti turkuaz kabul edilir. Her üçüncü karede sarı top halkasının çevresi incelenir. Konumlar 1920×1080 görüntüde (820,865) noktasından başlayan radar kırpımındaki piksel koordinatlarıdır. Radar görünmüyorsa veya işaretler seçilemiyorsa örnek atlanır. Temas sayıları süreye çevrilmemelidir.
- Saha takibi bağımsızdır. Takip numaraları oyuncu kimliği değildir. Kamera geçişleri ve tekrarlar sayımları etkiler. `possession.csv` yalnızca top tespit edilen karelerde en yakın oyuncuyu kullanır. Isı haritaları saha kalibrasyonu olmadan ekran koordinatlarındadır.
- Tarayıcı MP4V dosyasını oynatamazsa aynı klasördeki H.264 kodlu `annotated_web.mp4` dosyası öncelikli gösterilir. Web sürümü isteğe bağlıdır.

Radar filtresi sabit dikdörtgendeki tüm adayları eler. Radar gizlendiğinde aynı alandaki gerçek topu da eleyebilir. Panel varsa `possession_no_radar.csv` kullanır. Videodaki işaretler ve `possession.csv` ham sonuçlardır.
