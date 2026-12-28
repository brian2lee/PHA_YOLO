from ultralytics import YOLO

checkpoint = (
    "/workspace/PHA_YOLO/runs/obb/"
    "phalite_mobile_large_b16_600/weights/last.pt"
)

model = YOLO(checkpoint, task="obb")
model.train(resume=True)
