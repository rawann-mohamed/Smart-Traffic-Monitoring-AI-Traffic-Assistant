# 🚦 Smart Traffic Monitoring & Speed Violation Detection

Route Academy, AI/ML Final Project (Computer Vision).

The system takes a traffic video and finds every vehicle. It follows each vehicle over time, measures its speed, and flags the ones over the speed limit. It also reads their license plates. The results go to a **Streamlit app** and an **AI Traffic Assistant** (a local LLM) that answers questions about the traffic in English or Arabic.

```
Video -> Vehicle detection (YOLO11s) -> Tracking (ByteTrack) -> Speed estimation -> Speed violations
      -> Plate detection (fine-tuned YOLO26s) -> OCR (EasyOCR) -> Results (CSV + SQLite)
      -> Streamlit dashboard + AI Traffic Assistant (Ollama, qwen2.5:7b)
```

## 🔗 Links
- **Notebook (Kaggle, with all outputs):** https://www.kaggle.com/code/rawanmismail/smart-traffic-monitoring-ai-traffic-assistant
- **Notebook (this repo):** [`notebook/Smart_Traffic_Monitoring.ipynb`](notebook/Smart_Traffic_Monitoring.ipynb)
- **Demo:** run the app locally (see below). The AI Assistant page needs Ollama on the same machine.

## 🖼️ Screenshots
**Dashboard:** vehicles, violations, average speed, plates read, and the annotated video

![Dashboard](docs/screenshots/dashboard.png)

**Violations:** snapshot of each speeding vehicle with its speed and plate

![Violations](docs/screenshots/violations.png)

**Search by plate**

![Search plate](docs/screenshots/search.png)

**Charts:** vehicle types and speeds

![Charts](docs/screenshots/charts.png)

**AI Traffic Assistant:** answers questions from the results database (local LLM with tool calling)

![AI Assistant](docs/screenshots/ai_assistant_1.png)

![AI Assistant, fastest car in each video](docs/screenshots/ai_assistant_2.png)

## 📁 Project structure
```
smart-traffic-monitoring/
├── app.py                      # Streamlit entry point: dashboard (results, violations, plate search, charts)
├── pages/
│   ├── 1_Read_a_plate.py       # upload a car photo -> plate detection + OCR
│   └── 2_AI_Assistant.py       # chat with the AI Traffic Assistant
├── model/
│   ├── __init__.py
│   ├── predict.py              # loads plate_best.pt, inference(image) -> plates + confidence
│   ├── preprocess.py           # plate image preprocessing + text cleaning for OCR
│   └── plate_best.pt           # exported plate detector (YOLO26s, fine-tuned)
├── assistant.py                # LLM + tool calling (Ollama, OpenAI-compatible API)
├── traffic_tools.py            # SQL tools the LLM uses (counts, fastest, violations, plate search, per video)
├── data/
│   ├── traffic.db              # SQLite database of all results
│   ├── all_results.csv         # one row per vehicle, all videos
│   ├── final_results.csv       # one row per vehicle, main video
│   ├── final_video.mp4         # annotated output video
│   └── violations/             # snapshots of speeding vehicles
├── docs/screenshots/         # app screenshots used in this README
├── notebook/
│   └── Smart_Traffic_Monitoring.ipynb   # all experiments: EDA, training, evaluation, export
├── results/                    # extra outputs: tracks, plates, OCR reads, AI tests, speed comparison
├── requirements.txt
├── README.md
├── CONTRIBUTIONS.md
└── .gitignore
```

## ▶️ Run locally
```bash
git clone https://github.com/<your-username>/smart-traffic-monitoring.git
cd smart-traffic-monitoring
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501.

**AI Assistant page (optional):** install [Ollama](https://ollama.com/download), then download the model once:
```bash
ollama pull qwen2.5:7b
```
Run `streamlit run app.py` from inside the project folder, because the app reads `data/` with relative paths.

## 📊 Datasets
| Data | Source | Use |
|---|---|---|
| License plates (1 class) | Roboflow: `haeun-kim-ri91b/license-plate-detection-wienp`, version 2 | train 5115 / valid 225 / test 226 images (79 / 55 kept after removing images that are also in train) |
| Main traffic video | `traffic_video.mp4` (4K, 30 FPS, UK road, fixed camera) | full pipeline: detection, tracking, speed, plates, OCR |
| New test videos | Pexels (highway bridge, cloudy day) | testing the pipeline on unseen videos |
| `vehicles.mp4` | Roboflow Supervision example assets | comparing our speed method with the Ultralytics `SpeedEstimator` |

Data leakage: valid/test images that also appear in train were removed before training, so the test score is honest.

## 🧪 Results
| Part | Result |
|---|---|
| Plate model | 3 models, same settings: **YOLO26s** won, test mAP50-95 **0.691** after fine-tuning (YOLOv8s 0.629, YOLO11s 0.642) |
| Vehicle detection | **YOLO11s** (pretrained COCO: car, motorcycle, bus, truck) |
| Tracking | ByteTrack with `track_buffer = 90` (3 s): 463 tracks on the main video |
| Speed | two-line method calibrated on lane dashes: 43 vehicles, median **49.6 km/h** |
| Violations | **2** vehicles above 80 km/h (+5% tolerance, like real speed cameras) |
| OCR | valid plate for 16 of 37 tracks (EasyOCR + per-track voting); Tesseract compared as a bonus |
| AI Assistant | **100%** correct on 10 test questions, about 1.1 s per answer, no hallucination on missing data |

## ⚠️ Limitations
- A speed is only as good as the calibration (the real distance between the two lines). No ground-truth speeds exist for these videos.
- Speed needs a fixed camera. The cloudy-day video has a moving camera, so it is used for detection, tracking and OCR only.
- The highway-bridge video gave unrealistic speeds (150-180 km/h) because its calibration is not reliable, so it was left out of the database.
- Many plates are too small to read at the camera's distance.

## 🔮 Future work
Homography (perspective) calibration for speed, Egyptian (Arabic) plates, RF-DETR for plates, more plate images, real speed ground truth.

## 👥 Team
See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
