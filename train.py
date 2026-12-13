from ultralytics import YOLO
import os

# Edit this path to your dataset YAML file.
DATA_YAML = "data.yaml"

# Choose yolov8n.pt for pretrained training,
# or change to your own model checkpoint.
model = YOLO("yolov8n.pt")

model.train(
    data=DATA_YAML,
    epochs=100,
    imgsz=640,
    batch=8,
    workers=2,
    project="runs/detect",
    name="yolov8_custom",
    patience=20,
    plots=True,
    save=True
)

print("Best model: runs/detect/yolov8_custom/weights/best.pt")
