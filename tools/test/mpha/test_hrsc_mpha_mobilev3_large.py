from ultralytics import YOLO
import numpy as np

# Load a model
model = YOLO('/workspace/PHA_YOLO/runs/obb/mpha_mobilev3_large_hrsc_b16_600/weights/best.pt')
metrics = model.val(
    data='/workspace/PHA_YOLO/ultralytics/cfg/datasets/hrsc2016.yaml',
    split='test',
    task="obb",
    conf=0.01,
    name='mpha_mobilev3_large_hrsc_test',
    nms=True,
)
