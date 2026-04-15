# AGENTS.md

## Cursor Cloud specific instructions

### Overview
This is a Python-based COVID-19 face mask detection project using YOLOv4-tiny models with OpenCV DNN module. It also includes an "Awake/Sleeping" detection mode. The application captures video from a webcam and performs real-time object detection.

### Dependencies
- Python 3.9+ (tested with 3.12)
- `opencv-python` and `numpy` — see `requirements.txt`
- `xvfb` system package — needed for `cv2.imshow()` in headless environments

### Key caveats for Cloud Agent environments
- **No webcam available**: `main.py` requires a webcam (`cv2.VideoCapture(0)`). To test core functionality (model loading, inference, rendering), use `test_model.py` or `demo_headless.py` instead.
- **No physical display**: `main.py` uses `cv2.imshow()` which requires a display. Use `xvfb-run -a python3 <script>` to run GUI scripts in a virtual framebuffer.
- **Windows-specific flag**: `main.py` uses `cv2.CAP_DSHOW` (DirectShow), which is Windows-only. On Linux this flag is ignored but may emit a warning. Do not modify `main.py` for this — it is the original project code.
- **Qt font warnings**: OpenCV's Qt backend may print font directory warnings. These are cosmetic and do not affect functionality.

### Running tests
```bash
python3 test_model.py         # Verifies both YOLO models load and run inference
python3 demo_headless.py      # Runs full pipeline with synthetic video, saves output frames
xvfb-run -a python3 demo_gui.py  # Tests cv2.imshow() GUI rendering on virtual display
```

### Model files
Two YOLOv4-tiny model pairs are included in the repo root:
- Mask detection: `custom-yolov4-tiny-detector (3).cfg` + `custom-yolov4-tiny-detector_best (3).weights`
- Awake/Sleeping: `custom-yolov4-tiny-detector (4).cfg` + `custom-yolov4-tiny-detector_best (4).weights`
