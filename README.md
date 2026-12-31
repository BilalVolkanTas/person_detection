# Person Detection

Real-time person detection from a webcam, built with YOLOv8 and OpenCV. Each detected person is marked with a box and a confidence score.

## Setup

```bash
git clone https://github.com/BilalVolkanTas/person_detection.git
cd person_detection
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

Press `q` to quit. The `yolov8n.pt` weights are downloaded on the first run.

| Option | Default | Description |
|---|---|---|
| `--camera` | `0` | Camera index |
| `--model` | `yolov8n.pt` | YOLO weights file |
| `--conf` | `0.25` | Minimum confidence |

## Privacy

Frames are processed on your own computer and are not saved.

## License

The code in this repository is under the [MIT License](LICENSE). Ultralytics YOLOv8 and its weights are separate and are licensed under AGPL-3.0.
