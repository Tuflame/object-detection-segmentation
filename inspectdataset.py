
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from PIL import Image
from pycocotools import mask as mask_utils


# =====================================
# 1. Dataset Configuration
# =====================================

DATASET_DIR = Path("Training_data")

IMAGE_DIR = DATASET_DIR / "images"
ANNOTATION_PATH = DATASET_DIR / "annotations" / "train.json"

IMAGE_INDEX = 25

# =====================================
# 2. Load COCO Annotation
# =====================================

with open(ANNOTATION_PATH, "r", encoding="utf-8") as f:
    coco = json.load(f)

images = coco["images"]
annotations = coco["annotations"]
categories = {
    cat["id"]: cat["name"]
    for cat in coco["categories"]
}

print("Images:", len(images))
print("Annotations:", len(annotations))
print("Categories:", categories)


# =====================================
# 3. Decode Segmentation Mask
# =====================================

def decode_mask(segmentation, height, width):

    if isinstance(segmentation, dict):

        rle = segmentation.copy()

        if isinstance(rle["counts"], str):
            rle["counts"] = rle["counts"].encode("utf-8")

        return mask_utils.decode(rle)

    elif isinstance(segmentation, list):

        rles = mask_utils.frPyObjects(
            segmentation,
            height,
            width
        )

        rle = mask_utils.merge(rles)

        return mask_utils.decode(rle)

    raise ValueError("Unsupported segmentation format")


# =====================================
# 4. Load Image
# =====================================

image_info = images[IMAGE_INDEX]

image_id = image_info["id"]
file_name = image_info["file_name"]

img_name = file_name.split("/")[-1]  # Extract the image name from the path

image_path = IMAGE_DIR / "train" /img_name

image = Image.open(image_path).convert("RGB")

print("\nCurrent Image:", file_name)
print("Image ID:", image_id)
print("Image Size:", image.size)


# =====================================
# 5. Find Annotations
# =====================================

image_annotations = [
    ann for ann in annotations
    if ann["image_id"] == image_id
]

print("Detected Objects:", len(image_annotations))


# =====================================
# 6. Visualize
# =====================================

# 每個類別固定一種顏色
category_colors = {
    0: "red",
    1: "blue",
    2: "green",
    3: "yellow",
    4: "purple",
    5: "orange",
    6: "cyan",
    7: "magenta"
}

# 建立左右兩個 subplot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

# 左邊：原始圖片
ax1.imshow(image)
ax1.set_title("Original Image")
ax1.axis("off")

# 右邊：標註結果
ax2.imshow(image)
ax2.set_title("Instance Segmentation")
ax2.axis("off")

for ann in image_annotations:
    category_id = ann["category_id"]
    category_name = categories[category_id]

    mask = decode_mask(
        ann["segmentation"],
        image.height,
        image.width
    )

    # 根據類別取得固定顏色
    color = category_colors[category_id-1]
    rgba_color = plt.matplotlib.colors.to_rgba(color, alpha=0.45)

    # 建立 RGBA mask
    colored_mask = np.zeros((*mask.shape, 4))
    colored_mask[mask > 0] = rgba_color

    ax2.imshow(colored_mask)

    # 繪製 Bounding Box
    x, y, w, h = ann["bbox"]

    rect = patches.Rectangle(
        (x, y), w, h,
        linewidth=2,
        edgecolor=color,
        facecolor="none"
    )
    ax2.add_patch(rect)

    # 顯示類別名稱
    ax2.text(
        x, y - 5,
        category_name,
        color="white",
        bbox=dict(facecolor=color, alpha=0.8)
    )

plt.tight_layout()
plt.show()
