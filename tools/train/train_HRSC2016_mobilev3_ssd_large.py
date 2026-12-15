from ultralytics import YOLO


def main():
    model = YOLO(
        "/workspace/PHA_YOLO/ultralytics/cfg/models/v9/yolov9c_PHA_mobilev3_ssd_large_hrsc.yaml",
        task="obb",
    )

    model.train(
        data="/workspace/PHA_YOLO/ultralytics/cfg/datasets/hrsc2016.yaml",
        epochs=600,
        imgsz=640,
        batch=16,
        device=[0,1],
        amp=False,
        optimizer="SGD",
        pretrained=False,
        patience=0,
        name="pha_mobilev3_ssd_large_hrsc2016_b16_600",
        project="/workspace/PHA_YOLO/runs/obb",
        seed=0,
        deterministic=True,
    )


if __name__ == "__main__":
    main()
