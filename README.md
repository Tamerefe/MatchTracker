# Football AI Analyzer — Stage 1 MVP

A local Windows application that analyzes a short (recommended 5–10 minute)
segment of a football broadcast. It:

1. Detects **people** in the video (generic person detector — not football-aware).
2. Tracks them across frames with persistent **track IDs** (ByteTrack).
3. Produces an **annotated video** with bounding boxes + track IDs.
4. Computes **basic detection/tracking statistics**.
5. Shows the video and stats in a **Streamlit dashboard**.
6. Exports **CSV** files for detections and per-track statistics.

> **Honesty / scope note.** A *track ID* is a label the tracker assigns to a
> box it believes is the same moving object across frames. It is **not** a
> verified football player identity — IDs can switch under occlusion, and one
> real player may get several IDs. The "first-to-last observation interval" is
> **not** continuous time on the pitch. This stage does **not** measure teams,
> jersey numbers, passes, shots, speed, or distance. Those require additional
> models and validation and are intentionally out of scope here.

---

## Prerequisites

- Windows 10 / 11
- Python 3.12+ (this project was built and verified on **Python 3.14**)
- An NVIDIA GPU is optional. The project auto-detects CUDA and falls back to
  CPU if PyTorch cannot access the GPU.
- Disk space: the CUDA build of PyTorch is ~3 GB.

This repository was set up on a machine with an **NVIDIA GeForce RTX 3050 Ti
(4 GB)**. CUDA availability is verified at runtime — see below.

---

## Setup (Windows PowerShell)

From the project root (`football-ai-analyzer`):

```powershell
# 1. Create a virtual environment (Python 3.12+; 3.14 used here)
py -3.14 -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1
# If activation is blocked by execution policy, for this session only:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4a. Install PyTorch with CUDA (NVIDIA GPU). Matches CUDA 12.8 runtime,
#     which works with newer drivers (e.g. CUDA 13.x) via backward compat.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 4b. OR, CPU-only machines, use the default index instead of 4a:
#     pip install torch torchvision

# 5. Install the rest
pip install -r requirements.txt
```

> `requirements.txt` pins `torch`/`torchvision` to the CUDA (`+cu128`) builds
> used on this machine. On a CPU-only machine, install the plain CPU wheels
> first (step 4b) and then `pip install -r requirements.txt` will keep them.

### Verify GPU / CPU

```powershell
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If `CUDA available: True`, analysis uses the GPU automatically. If `False`,
everything still runs on CPU (slower). You can force a device with
`--device cpu` or `--device 0`.

---

## Add a test video

This tool **never downloads match footage** (copyright). Supply your own clip.

- Put a short video at `videos\` — e.g. `videos\sample_match.mp4`.
- For your **first run, use a 30–60 second clip** to confirm everything works
  before processing a full 5–10 minute segment.

If you have FFmpeg, you can trim a longer file to 45 seconds:

```powershell
ffmpeg -i input.mp4 -t 45 -c copy videos\sample_match.mp4
```

---

## Run the analysis

```powershell
python src\analyze_video.py --input videos\sample_match.mp4
```

Useful options:

| Option             | Default                      | Meaning                                        |
|--------------------|------------------------------|------------------------------------------------|
| `--input`          | (required)                   | Path to your video                             |
| `--conf`           | `0.35`                       | Detection confidence threshold                 |
| `--imgsz`          | `640`                        | Inference image size (smaller = faster)        |
| `--model`          | `yolo11n.pt`                 | YOLO weights                                   |
| `--tracker`        | `bytetrack` (tuned)          | `bytetrack` / `botsort` (ReID) / `stock` / path|
| `--min-box-height` | `0` (off)                    | Drop detections shorter than N px (crowd)      |
| `--min-box-area`   | `0` (off)                    | Drop detections smaller than N px²             |
| `--roi-mode`       | `none`                       | `green` keeps only detections on the pitch     |
| `--roi-dilate-frac`| `0.03`                       | Field-margin for ROI, as fraction of height    |
| `--output`         | `outputs\annotated.mp4`      | Annotated video path                           |
| `--detections-csv` | `outputs\detections.csv`     | Detection records path                         |
| `--device`         | auto                         | `cpu`, a CUDA index like `0`, or omit for auto |
| `--max-frames`     | all                          | Process only the first N frames (quick test)   |

Quick smoke test (first 150 frames only):

```powershell
python src\analyze_video.py --input videos\sample_match.mp4 --max-frames 150
```

The first run downloads the `yolo11n.pt` weights (~5 MB) from Ultralytics.

---

## Improving tracking accuracy (reducing the track-ID count)

On real broadcast footage the stock smallest model with a low threshold tends
to produce **far more unique track IDs than there are people** (e.g. 1000+ IDs
for a match that only has ~23 people on the pitch). That is *track
fragmentation* + false positives, not a count of real players. Causes and
fixes, in order of impact:

1. **Raise the confidence threshold.** Low confidence lets crowd/spectators and
   weak boxes through, which drags the mean confidence down and spawns junk
   tracks. The default is now `--conf 0.35`; try `0.4`–`0.5` for wide shots.

2. **Use a bigger model.** `yolo11n` is the least accurate. A larger model
   detects small/distant players more consistently, so they stop dropping out
   and re-entering as new IDs. Your 4 GB GPU can run `yolo11s`; `yolo11m` may
   fit at a smaller `imgsz`:
   ```powershell
   python src\analyze_video.py --input videos\clip.mp4 --model yolo11s.pt --imgsz 1280 --conf 0.4
   ```
   (`yolo11s.pt` downloads automatically on first use.)

3. **Increase `--imgsz`.** Players are small in broadcast frames; `--imgsz 1280`
   greatly improves small-object recall (slower, more VRAM).

4. **Drop tiny crowd boxes** with `--min-box-height` (pixels). Distant
   spectators are short; players nearer the camera are taller. Start around
   3–6% of frame height (e.g. `--min-box-height 40` for a 720p frame) and tune:
   ```powershell
   python src\analyze_video.py --input videos\clip.mp4 --min-box-height 40
   ```

5. **The football-tuned tracker is already the default**
   (`src\bytetrack_football.yaml`): it raises `new_track_thresh` so weak
   one-off detections no longer each start a new ID, and lengthens
   `track_buffer` so brief occlusions don't fragment a track. Pass
   `--tracker bytetrack.yaml` to compare against stock settings.

6. **Pitch region-of-interest (ROI) masking** with `--roi-mode green`. This
   auto-detects the grass field each frame (so it follows camera pans) and
   keeps only detections whose **feet are on the pitch**, removing spectators
   and most touchline staff (camera crew, stewards). It also draws the detected
   field boundary on the output video. Cost: it roughly halves throughput on
   1080p (the field mask is recomputed per frame). Tune the field margin with
   `--roi-dilate-frac` (default `0.03` of frame height).
   ```powershell
   python src\analyze_video.py --input videos\clip.mp4 --model yolo11s.pt --imgsz 1280 --conf 0.4 --roi-mode green
   ```
   *Limit:* people standing right at the sideline (coach, fourth official, ball
   boys) are on the grass edge and are **not** removed by geometry — telling
   them apart from players needs team/role classification (a later stage).

7. **BoT-SORT + ReID + motion compensation** for pans/cuts, via
   `--tracker botsort` (`src\botsort_football.yaml`). Over tuned ByteTrack it
   adds two things: **global motion compensation** (`gmc_method: sparseOptFlow`)
   that estimates the camera's own motion each frame so a **pan/zoom** no longer
   looks like every player jumping; and **appearance ReID** (`with_reid: True`,
   `model: auto` — uses the detector's own features, no extra download) so a
   player can be re-matched to their previous ID after a brief loss. It is
   slower than ByteTrack (GMC + ReID per frame).
   ```powershell
   python src\analyze_video.py --input videos\clip.mp4 --model yolo11s.pt --imgsz 1280 --conf 0.4 --roi-mode green --tracker botsort
   ```

Every run also reports a **hard-cut count** (abrupt scene changes detected by a
colour-histogram jump). Pans are not counted; hard cuts are the changes no
tracker can carry an ID across without reliable ReID.

**A realistic suggested command for a broadcast clip (best quality):**
```powershell
python src\analyze_video.py --input videos\clip.mp4 --model yolo11s.pt --imgsz 1280 --conf 0.4 --roi-mode green --tracker botsort
```
Use the default `--tracker bytetrack` instead when you need ~2× the speed and
can accept more ID churn across pans.

### What these settings cannot fix (honest limits)

- **Hard camera cuts / replays.** BoT-SORT's motion compensation handles smooth
  **pans and zooms**, but a hard **cut** (to a replay, a tight close-up, the
  other end) breaks optical flow, and appearance ReID cannot reliably bridge it
  either. Each hard cut still tends to re-ID players. The run's hard-cut count
  tells you how often this happens in your clip.
- **Same-team kits defeat appearance ReID.** Players on one team look almost
  identical, so ReID frequently cannot tell teammates apart and will swap IDs.
  Reliable per-player identity needs **jersey-number recognition** and team
  modelling — a later stage.
- **Exactly 23 people.** Even with ROI + BoT-SORT/ReID, this stage will not
  reliably report precisely 22 players + 1 referee, for the two reasons above
  plus sideline staff who stand on the grass edge. The track-ID count is a
  quality signal, **not** a verified player count.

> **Measured on a 24 s (600-frame) segment of a real 1080p broadcast**
> (Parma–Roma), yolo11s @1280, conf 0.4, unique track IDs fell as each
> improvement was stacked: tuned ByteTrack **91** → +pitch ROI **79** →
> BoT-SORT+ReID+GMC **69** → **both 57** (a 37% reduction), while mean
> confidence held at ~0.70. Still far above the ~23 real players, because of
> hard cuts and same-team kits. Validate on your own footage; do not read the
> ID count as a player count.

---

## Team classification & jersey numbers (Stage 2)

These run **after** `analyze_video.py` as post-processing steps on the video +
`outputs\detections.csv`. They do not change detection/tracking.

### Team classification (by jersey colour)

```powershell
python src\classify_teams.py --video videos\match1.mp4 --detections outputs\detections.csv
```
It samples each track's shirt colour from the torso region across several
frames, takes a robust per-track median, and clusters tracks with k-means
(`--k`, default 3: the two largest colour groups become **Team 1 / Team 2**, the
rest **Other** — typically goalkeepers, referees and sideline staff).

Outputs:
- `outputs\track_teams.csv` — `track_id, team, color_hex, samples`
- `outputs\annotated_teams.mp4` — boxes drawn in each cluster's own colour

> **Honest scope.** These are **colour clusters, not verified clubs**. "Team 1/2"
> are just the two biggest colour groups (reported with their representative
> colour). It assumes two visually distinct outfield kits in view and can
> misassign a keeper/ref whose colour is close, or a person in an unusual colour.
> On the sample clip it cleanly separated the red and white kits and put the
> coach / fourth official in "Other".

### Jersey-number recognition (legibility-gated, experimental)

```powershell
python src\recognize_jerseys.py --video videos\match1.mp4 --detections outputs\detections.csv
```
This first measures whether numbers are **big enough to read**. It only attempts
OCR on detections whose number region is ≥ 16 px tall, and it uses a **pluggable
OCR backend** so no heavy dependency is forced. To enable OCR (only worthwhile on
**zoomed / close** footage), install EasyOCR separately:

```powershell
pip install easyocr
```

Output: `outputs\jersey_numbers.csv` — `track_id, jersey_number, support_frames, mean_confidence`.

> **Honest scope — why this is hard.** On a WIDE broadcast shot players are only
> ~30–60 px tall, so the shirt number is a handful of blurry pixels and is often
> facing away. On the sample clip the number region was **median 13 px (max 27)**,
> below the ~16 px needed, so the tool correctly reports that OCR is not viable
> and reads **no** numbers rather than inventing them. Reliable jersey-number
> recognition needs **zoomed footage** and/or a **dedicated sports-number model**
> — a genuine future stage. A recognized number is a best-effort reading, never a
> verified player identity.

---

## Generate statistics

Analysis already writes `outputs\detections.csv`. To (re)compute per-track
statistics into `outputs\player_statistics.csv`:

```powershell
python src\metrics.py
```

## Launch the dashboard

```powershell
streamlit run app.py
```

Then open the URL it prints (default http://localhost:8501).

The dashboard shows: top-line metrics (incl. number of colour groups), a
**Teams** panel with colour swatches, the annotated video with a **Team colours
/ Tracking IDs** toggle (when `annotated_teams.mp4` exists), the per-track
statistics table **with team / jersey-colour columns merged in**, a **Jersey
numbers** panel (or an honest note when none were readable), and the raw
detection records — each with CSV downloads. Panels that have no data yet show
the command to generate them.

---

## Output files

| File                              | Description                                                                 |
|-----------------------------------|-----------------------------------------------------------------------------|
| `outputs\annotated.mp4`           | Input video with bounding boxes + track IDs drawn on each frame             |
| `outputs\detections.csv`          | One row per detection: `frame, timestamp_seconds, track_id, confidence, x1, y1, x2, y2` |
| `outputs\player_statistics.csv`   | One row per track: count, first/last timestamp, first-to-last interval, mean confidence |

`timestamp_seconds = frame_index / source_fps`. If the source has no valid FPS
metadata, a documented fallback of **25 fps** is used for both timestamps and
the output video, and a warning is printed.

---

## Troubleshooting

**`CUDA available: False` despite an NVIDIA GPU.**
You likely installed the CPU build of PyTorch. Reinstall with the CUDA index
(setup step 4a). Also update your NVIDIA driver. The app runs on CPU regardless.

**Out of memory on the GPU (4 GB).**
`yolo11n` is tiny and should fit, but if you hit a CUDA OOM, lower `--imgsz`
(e.g. `--imgsz 480`) or run `--device cpu`.

**Model download fails / offline.**
`yolo11n.pt` is fetched on first use. If blocked, download it manually from the
Ultralytics releases and pass its local path with `--model path\to\yolo11n.pt`.

**Codec / browser playback.**
The analyzer writes H.264 (`avc1`) when the OpenCV build supports it, otherwise
`mp4v`. Some browsers will not play `mp4v` inline in the dashboard. If the video
does not play, re-encode to H.264 with FFmpeg:

```powershell
ffmpeg -i outputs\annotated.mp4 -c:v libx264 -pix_fmt yuv420p outputs\annotated_h264.mp4
```

Then point the dashboard at the re-encoded file (rename it to `annotated.mp4`).

**PowerShell blocks venv activation.**
Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` for the
current session, then activate again.

**Windows blocks an install/executable (SmartScreen / org policy).**
Do not attempt to bypass it. Install from official sources (python.org,
PyTorch index, PyPI) and, if an organizational policy blocks a package, ask
your administrator or use an approved mirror.

---

## Commercial licensing considerations

**Read this before any commercial use.** Document and re-verify licenses as
versions change.

- **Ultralytics YOLO (code) and the `yolo11*` weights** are distributed under
  **AGPL-3.0**. AGPL has strong copyleft/network-use obligations. Ultralytics
  sells a separate **Enterprise License** for commercial use that cannot comply
  with AGPL. If you plan to ship this commercially, obtain the Enterprise
  License or replace the model with a permissively licensed detector.
- **ByteTrack** (original research implementation) is **MIT**-licensed. Here it
  is used via Ultralytics' integrated tracker configuration, so the Ultralytics
  license above governs the combined use.
- **PyTorch** — BSD-style license; permissive.
- **OpenCV (`opencv-python`)** — Apache-2.0; permissive. (Note: some builds and
  certain algorithms have other terms; the standard `opencv-python` wheel is
  Apache-2.0.)
- **Pandas** — BSD-3-Clause; permissive.
- **Streamlit** — Apache-2.0; permissive.
- **Pytest** — MIT; permissive.
- **Match footage** — broadcast football video is almost always **copyrighted**.
  You must have the right to process any clip you use. This tool deliberately
  does not download footage.

> This section is engineering guidance, not legal advice. Confirm current terms
> with each project and with a lawyer before commercial deployment.

---

## Project layout

```
football-ai-analyzer/
├── videos/            # your input clips (not committed)
├── outputs/           # generated video + CSVs (not committed)
├── src/
│   ├── __init__.py
│   ├── analyze_video.py        # detection + tracking engine (CLI)
│   ├── metrics.py              # statistics engine (CLI)
│   ├── video_utils.py          # validation + metadata helpers
│   ├── pitch.py                # pitch ROI (green-field) masking
│   ├── shots.py                # hard camera-cut detection (diagnostic)
│   ├── teams.py                # jersey-colour team clustering
│   ├── classify_teams.py       # team classification CLI (Stage 2)
│   ├── jersey.py               # jersey-number scaffolding + legibility gate
│   ├── recognize_jerseys.py    # jersey-number CLI (Stage 2, experimental)
│   ├── bytetrack_football.yaml # football-tuned ByteTrack config (default)
│   └── botsort_football.yaml   # BoT-SORT + ReID + GMC config (--tracker botsort)
├── tests/
│   ├── test_video_utils.py
│   ├── test_metrics.py
│   ├── test_pitch.py
│   ├── test_shots.py
│   ├── test_teams.py
│   └── test_jersey.py
├── app.py             # Streamlit dashboard
├── requirements.txt
├── .gitignore
└── README.md
```

## Running the tests

```powershell
pip install pytest
pytest -q
```

Tests use **synthetic** data only. They validate the metric arithmetic, file
handling, and metadata extraction — they are **not** a model-accuracy
evaluation and make no claim about real-world detection performance.

---

## Extensibility (future stages)

The code separates video I/O (`video_utils`), the detect/track engine
(`analyze_video`), statistics (`metrics`), and UI (`app.py`) so later stages can
add: team classification, jersey-number recognition, ball tracking, event
detection, live-stream ingestion, and a richer dashboard — without rewriting the
foundation.
