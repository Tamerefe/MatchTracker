# İki katmanlı maç analizi

## Görüntüden gözleme

`src/run_pipeline.py` takım ayrımı ve `--detect-ball` açıkken iki katmanı sırayla çalıştırır. Yeni kayıtlar için boş bir çıktı klasörü kullanın. PowerShell örneği aşağıdadır.

```powershell
.venv\Scripts\python.exe src/run_pipeline.py --input videos/match2.mp4 --outputs-dir outputs/new_match2 --source broadcast --model yolo11s.pt --imgsz 960 --roi-mode green --detect-ball --ball-conf 0.12 --no-team-video
```

eFootball için `--source efootball` seçeneği sabit radar bölgesindeki top adaylarını dışarıda bırakır. Bu seçenek mevcut 16:9 arayüz içindir. Yayın kamerasında varsayılan olarak böyle bir alan dışlanmaz.

Mevcut `detections.csv`, `track_teams.csv` ve `ball.csv` dosyalarından tekrar gözlem üretmek için aynı videoyu ve o videoya ait klasörü kullanın.

```powershell
$video = (Get-ChildItem videos/eFoot*mp4 | Select-Object -First 1).FullName
.venv\Scripts\python.exe src/observations.py $video outputs/ef_half --game
.venv\Scripts\python.exe src/observations.py $video outputs/ef_half --radar-only
.venv\Scripts\python.exe src/observations.py videos/match1.mp4 outputs/transfer/match1
```

- `timeline.csv` her karede video zamanı ve sahne numarası taşır. Sunum zamanı artmıyorsa ortalama FPS kullanılır. Kamera kesintileri renk histogramıyla tahmin edilir.
- `observations.csv` her oyuncu veya top adayı için kare, saniye, sahne, koordinat sistemi, tür, takım, takip numarası, x, y, temas yarıçapı ve varsa tespit güvenini içerir. Kamera verisinde oyuncunun ayak noktası ve top merkezi kullanılır. Her iki eksen görüntü yüksekliğine bölünür. Yatay koordinat 1'i aşabilir. Bunlar metre değildir.
- İsteğe bağlı `ball_bounds.csv` dosyası ilk satırda `min_y,max_y`, ikinci satırda görüntü yüksekliğine oranlanmış alt ve üst sayısal sınırları içerir. Bu testte match1 için `0,0.8`, match2 için kesik beyaz teknik alan çizgileri nedeniyle `0,0.83` kullanıldı. Teknik alandaki yedek topu elemek için seçilen bu sınır o bölgeye gelen oyun topunu da eleyebilir.
- Radar seçeneği önce kamera zaman çizelgesini gerektirir. Her üçüncü karede kırmızı ve beyaz işaretlerin merkezlerini ve sarı topu `pitch/observations.csv` içine yazar. Radar sınırları 105 × 68 m varsayımıyla ölçeklenir. Bu akışta kimlikler yoktur. Sarı halkanın beyaz oyuncuları örtmesi nedeniyle temas çıkarımı kapalıdır.

## Gözlemden futbol olaylarına

```powershell
.venv\Scripts\python.exe src/football_engine.py outputs/ef_half
.venv\Scripts\python.exe src/football_engine.py outputs/ef_half/pitch
.venv\Scripts\python.exe src/football_engine.py outputs/transfer/match1
.venv\Scripts\python.exe src/football_engine.py outputs/transfer/match2
```

Bu katman yalnızca gözlemleri okur. Video, istatistik tablosu veya YOLO gerektirmez.

- `contacts.csv` her top adayına en yakın oyuncuyu, uzaklığı oyuncu erişimine bölerek seçer. Erişim kutu yüksekliğinin %75'idir. Oran 1'i geçerse veya rakip farkı 0,15'ten küçükse takım boş kalır.
- `events.csv` en az 80 ms süren iki farklı takip numarasının temasları arasında aynı takım için pas, farklı takım için el değiştirme adayı üretir. Temas dizisi içinde 220 ms, iki dizi arasında 1,2 saniye üzerinde boşluk kabul edilmez. Kamera kesimlerinde dizi sıfırlanır. Takip numarası değişimleri sahte olaylar yaratabilir.
- `analysis_summary.csv` gözlenen kare ve olay sayılarını içerir. Kapsam hesabının paydası tüm video kareleridir. Atanan örneklerin dağılımı maçtaki topa sahip olma yüzdesini vermez. Eski `possession.csv` daha farklı bir yakınlık hesabı kullanır.
- Bu sürüm kurallara dayalıdır. Aktarım başarısını ölçmek için ayrı maçlarda elle zamanlanmış top ve olay etiketleri gerekir.
