from ultralytics import YOLO
import sys

MODEL_PATH = "training_results/weights/best.pt"

if len(sys.argv) < 2:
    print("Usage: python predict.py path/to/image.jpg")
    raise SystemExit(1)

model = YOLO(MODEL_PATH)
model.predict(
    source=sys.argv[1],
    conf=0.25,
    save=True
)
