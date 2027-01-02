from ultralytics import YOLO
import numpy as np

# Load a model
model = YOLO('/workspace/PHA_YOLO/runs/obb/mphalite_mobile_large_b16_600/weights/best.pt')
metrics = model.val(
    data='/workspace/PHA_YOLO/ultralytics/cfg/datasets/mvtec.yaml',
    split='test',
    task="obb",
    conf=0.01,
    name='mvtec_mphalite_mobilev3_large_test',
    nms=True,
)
