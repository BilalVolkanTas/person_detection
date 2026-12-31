"""Real-time person detection from a webcam with YOLOv8."""

import argparse

import cv2
from ultralytics import YOLO

PERSON_CLASS_ID = 0  # "person" in the COCO classes used by YOLOv8
BOX_COLOR = (0, 0, 255)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights (default: yolov8n.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence (default: 0.25)")
    return parser.parse_args()


def draw_people(frame, boxes):
    """Draw a labelled box on the frame for every detected person."""
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = f"person {float(box.conf[0]):.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BOX_COLOR, 2)


def main():
    args = parse_args()
    model = YOLO(args.model)  # downloaded automatically on first run
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Camera {args.camera} could not be opened.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            result = model(frame, classes=[PERSON_CLASS_ID], conf=args.conf, verbose=False)[0]
            draw_people(frame, result.boxes)
            cv2.imshow("Person detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
