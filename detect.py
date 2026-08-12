"""
detect.py
Simple YOLOv8 object detection script.

Usage:
    # Detect objects in a static image (default)
    python detect.py

    # Detect objects in a custom image (path or URL)
    python detect.py --source path/to/image.jpg

    # Run live detection using your webcam
    python detect.py --webcam
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def detect_image(model: YOLO, source: str, output_path: str = "results.jpg") -> None:
    """Run YOLOv8 detection on a single image and save the annotated result."""
    print(f"Running detection on: {source}")

    # Run inference. `results` is a list (one entry per image).
    results = model(source)

    for result in results:
        # `.plot()` returns a numpy array (BGR) with boxes/labels drawn on it.
        annotated_frame = result.plot()

        # Save using OpenCV (ultralytics bundles opencv-python as a dependency).
        import cv2

        cv2.imwrite(output_path, annotated_frame)
        print(f"Saved annotated image to: {Path(output_path).resolve()}")

        # Print a quick summary of what was detected.
        names = result.names
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            print(f"Detected {len(boxes)} object(s):")
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                print(f"  - {names[cls_id]} (confidence: {conf:.2f})")
        else:
            print("No objects detected.")


def detect_webcam(model: YOLO, camera_index: int = 0) -> None:
    """Run live YOLOv8 detection using the webcam. Press 'q' to quit."""
    import cv2

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")

    print("Starting live detection. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam.")
                break

            results = model(frame, verbose=False)
            annotated_frame = results[0].plot()

            cv2.imshow("YOLOv8 Live Detection", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 basic object detection")
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Path or name of the pre-trained YOLOv8 model (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--source",
        default="https://ultralytics.com/images/bus.jpg",
        help="Image path or URL to run detection on (ignored if --webcam is set)",
    )
    parser.add_argument(
        "--output",
        default="results.jpg",
        help="Output path for the annotated image (default: results.jpg)",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Run live detection using the webcam instead of a static image",
    )
    args = parser.parse_args()

    # Load the pre-trained YOLOv8 model (downloads automatically on first use).
    model = YOLO(args.model)

    if args.webcam:
        detect_webcam(model)
    else:
        detect_image(model, args.source, args.output)


if __name__ == "__main__":
    main()
