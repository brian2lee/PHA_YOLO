from ultralytics import YOLO

checkpoint = (
    "/workspace/PHA_YOLO/runs/obb/"
    "pha_mobilev2_b4_600/weights/last.pt"
)

model = YOLO(checkpoint, task="obb")
model.train(resume=True)
