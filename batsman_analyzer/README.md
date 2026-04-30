# CricketIQ — Batsman Analysis App

Streamlit app that analyzes a cricket batsman's stance and the deliveries they
face from a video, identifies strengths and weaknesses, and produces a
personalized coaching plan via Claude `claude-opus-4-7` with adaptive thinking.

## Setup

```bash
cd batsman_analyzer
pip install -r requirements.txt
```

### System dependencies (Linux)

MediaPipe's Tasks API needs OpenGL ES. On Debian/Ubuntu:

```bash
sudo apt-get install -y libgles2 libegl1 libegl-mesa0 libgl1
```

### Run

```bash
ANTHROPIC_API_KEY=sk-ant-... streamlit run app.py
```

The MediaPipe pose model (~9 MB) downloads automatically on first run to
`.cache/pose_landmarker_full.task`.

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| Pose | `src/pose_analyzer.py` | MediaPipe Tasks `PoseLandmarker` extracts 33 body landmarks → stance metrics |
| Ball | `src/ball_tracker.py` | OpenCV HSV color detection (red/white/pink) → trajectory → line + length |
| Shot | `src/shot_classifier.py` | Heuristic shot classifier with 0–10 quality scoring |
| Aggregate | `src/video_processor.py` | Frame sampling + delivery segmentation pipeline |
| Visualize | `src/visualizer.py` | Plotly stance radar, zone heatmap, wagon wheel |
| AI Coach | `src/ai_coach.py` | Streams Claude `claude-opus-4-7` (adaptive thinking) coaching |
| UI | `app.py` | 4-tab Streamlit interface |

## Tips for best results

- **Camera angle**: side-on or slightly front-on works best
- **Framing**: full body visible
- **Resolution**: 720p+ recommended
- **Length**: highlight clips with ~2 s per delivery work best
- **Ball type**: select the correct color (red/white/pink) for better tracking
