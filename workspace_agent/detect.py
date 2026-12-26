from ultralytics import YOLO
import os
from pathlib import Path

# Load the YOLO model
model_path = Path(__file__).resolve().parent / "yolov8n.pt"
model = YOLO(str(model_path))


def detect(image_path):
    # Run inference on the image
    results = model(str(image_path))
    
    # Process results to extract detection data
    detections = []
    for result in results:
        for box in result.boxes:
            class_index = int(box.cls)
            class_name = model.model.names[class_index]
            detections.append({
                "label": class_name,
                "confidence": float(box.conf),
                "box": [float(coord) for coord in box.xyxy[0]]
            })
    
    return detections