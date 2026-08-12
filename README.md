# YOLOv8 Basic Object Detection

Simple project that loads a pre-trained YOLOv8 model (`yolov8n.pt`) and runs
object detection on an image, saving the annotated result.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run detection on the default sample image (a bus with pedestrians):

```bash
python detect.py
```

Run detection on your own image (local path or URL):

```bash
python detect.py --source path/to/image.jpg
python detect.py --source https://example.com/some_image.jpg
```

Run live detection using your webcam (press `q` to quit):

```bash
python detect.py --webcam
```

The annotated output is saved as `results.jpg` (or a custom name via
`--output your_name.jpg`).

## Example Result

`results.jpg` — detected 1 bus, 4 people, and a stop sign in the sample image,
with bounding boxes and confidence scores drawn on it.

## Files

- `detect.py` — main detection script
- `requirements.txt` — Python dependencies
- `results.jpg` — example output with detections drawn
- `bus.jpg` — sample input image used to generate `results.jpg`
