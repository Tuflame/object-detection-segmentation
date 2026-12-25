from pathlib import Path
import argparse
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent

def find_data_yaml():
    candidates = [
        # Google Colab
        Path("/content/drive/MyDrive/project-3-data/dataset/data.yaml"),

        # 本地端：專案根目錄
        ROOT.parent / "data" / "data.yaml",

        # 本地端：src/dataset
        ROOT / "dataset" / "data.yaml",

        # 與程式相同層級的 dataset
        ROOT.parent / "project-3-data" / "dataset" / "data.yaml",
    ]

    for path in candidates:
        if path.exists():
            print(f"找到 Dataset YAML: {path}")
            return path.resolve()

    raise FileNotFoundError(
        "找不到 data.yaml，已搜尋以下位置：\n" +
        "\n".join(str(p) for p in candidates)
    )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11m-seg.pt", help="COCO-pretrained Ultralytics segmentation checkpoint.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=1, help="Conservative stable setting for the RTX 4060 8 GB at 640 px.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--name", default="yolo11m_640")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of each split to use; useful for smoke tests.")
    parser.add_argument("--val", action="store_true", default=True)
    parser.add_argument("--mosaic", type=float, default=0.0, help="Set to 0 on 8 GB GPUs to avoid segmentation-memory spikes.")
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--copy-paste", type=float, default=0.0)
    parser.add_argument("--lr0", type=float, default=0.0015)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    #.add_argument("--data-root", type=str, default=str(ROOT / "data" / "data.yaml"), help="Path to the data.yaml file.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the intended high-resolution training recipe.")

   
    data_yaml = find_data_yaml()
  
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        task="segment",
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=0,
        workers=4,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=args.warmup_epochs,
        weight_decay=0.0005,
        patience=45,
        close_mosaic=20,
        mosaic=args.mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        degrees=0.0,
        translate=0.10,
        scale=0.50,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.65,
        hsv_v=0.40,
        overlap_mask=True,
        mask_ratio=2,
        amp=True,
        cache=False,
        pretrained=True,
        seed=args.seed,
        deterministic=True,
        fraction=args.fraction,
        val=args.val,
        project=str(ROOT / "runs" / "project3"),
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        plots=True,
        verbose=True,
    )

if __name__ == "__main__":
    main()