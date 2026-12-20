# YOLOv8 Object Detection on KITTI

Fine-tuning **YOLOv8s** on the **KITTI 2D Object Detection** benchmark to detect six road-user classes — Car, Pedestrian, Van, Cyclist, Truck and Tram — for autonomous-driving perception.

<p align="center">
  <img src="assets/berlin_predictions.png" width="800" alt="YOLOv8 predictions on a Berlin street scene"/>
  <br><em>The trained model on an unseen street photo from Berlin (outside the KITTI domain).</em>
</p>

---

## 🏁 Results

Validation on a held-out **20 % split (1 497 images, 8 005 objects)** with the best checkpoint after 100 epochs:

| Metric | Score |
|---|---|
| **mAP@50** | **0.944** |
| **mAP@50-95** | **0.755** |
| mAP@75 | 0.854 |
| Precision | 0.930 |
| Recall | 0.894 |
| Inference speed | ~1 ms / image (NVIDIA H100, 1280 px) |

### Per-class performance

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|---:|
| Car | 1338 | 5889 | 0.943 | 0.944 | 0.977 | 0.848 |
| Pedestrian | 359 | 916 | 0.924 | 0.748 | 0.868 | 0.526 |
| Van | 427 | 570 | 0.937 | 0.935 | 0.966 | 0.825 |
| Cyclist | 222 | 308 | 0.904 | 0.857 | 0.901 | 0.677 |
| Truck | 220 | 227 | 0.976 | 0.925 | 0.978 | 0.871 |
| Tram | 62 | 95 | 0.897 | 0.958 | 0.976 | 0.784 |

Pedestrians are the hardest class (small, often partly occluded), which shows up as lower recall and mAP@50-95.

### Ground truth vs. predictions (validation batch)

| Ground truth | Predictions |
|---|---|
| ![labels](runs/detect/kitti_yolov8s5/val_batch0_labels.jpg) | ![predictions](runs/detect/kitti_yolov8s5/val_batch0_pred.jpg) |

### Training curves

![training curves](runs/detect/kitti_yolov8s5/results.png)

### Precision–recall curve and confusion matrix

| PR curve | Normalised confusion matrix |
|---|---|
| ![PR curve](runs/detect/kitti_yolov8s5/BoxPR_curve.png) | ![confusion matrix](runs/detect/kitti_yolov8s5/confusion_matrix_normalized.png) |

### Generalisation to new scenes

<p align="center">
  <img src="assets/street_predictions.png" width="500" alt="Predictions on a European street scene"/>
</p>

---

## 🧠 Approach

1. **Label parsing** — read all 7 481 KITTI label files (51 865 annotations) into a DataFrame.
2. **Class filtering** — dropped `DontCare`, `Misc` and `Person_sitting`, leaving 39 375 boxes in 6 classes.
3. **Format conversion** — converted KITTI pixel boxes `(left, top, right, bottom)` to normalised YOLO `(x_center, y_center, w, h)`.
4. **Image-level split** — 80 / 20 train/validation split by image ID (5 984 / 1 497 images), so no image appears in both sets.
5. **Training** — transfer learning from COCO-pretrained `yolov8s.pt`:

| Setting | Value | Why |
|---|---|---|
| Image size | 1280 | KITTI images are wide (1242 × 375); small objects need resolution |
| `rect=True` | rectangular batches | avoids wasting compute on padding for KITTI's aspect ratio |
| Epochs | 100 | |
| Batch | 8 | |
| Optimizer | AdamW, lr0 = 0.01 | |
| Augmentation | HSV, translation, scaling, horizontal flip, mosaic | |

<p align="center">
  <img src="assets/class_distribution.png" width="800" alt="Class distribution in train and validation sets"/>
  <br><em>Class distribution — the dataset is dominated by cars.</em>
</p>

---

## 📂 Repository structure

```
├── Code.ipynb              # Data preparation, training, evaluation
├── video_detection.ipynb   # Inference on video files
├── kitti.yaml              # YOLO dataset configuration
├── requirements.txt
├── assets/                 # README images
└── runs/detect/
    ├── kitti_yolov8s5/     # Final training run: curves, PR/F1 curves, confusion matrix, sample batches
    └── val2/               # Validation run of the best checkpoint
```

## ⚙️ Getting started

```bash
git clone https://github.com/chokegod/yolov8-kitti-object-detection.git
cd yolov8-kitti-object-detection
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the **left colour images** (12 GB) and **training labels** (5 MB) from the [KITTI 2D object benchmark](http://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d) and extract them to `data_object_image_2/` and `data_object_label_2/`.
2. Set `path:` in `kitti.yaml` to your project directory.
3. Run `Code.ipynb` top to bottom (a CUDA GPU is strongly recommended).

Video inference:

```python
from ultralytics import YOLO
model = YOLO("runs/detect/kitti_yolov8s5/weights/best.pt")
model.predict(source="video.mp4", save=True, conf=0.5)
```

> Model weights (`*.pt`) are not committed because of their size.

## 🛠️ Tech stack
Python · PyTorch · Ultralytics YOLOv8 · OpenCV · pandas · scikit-learn · RWTH HPC cluster (NVIDIA H100)

## 📚 References & licence
- A. Geiger, P. Lenz, R. Urtasun — *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*, CVPR 2012
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)

The KITTI dataset is subject to its own licence terms — see the [KITTI website](http://www.cvlibs.net/datasets/kitti/). Street photos used for the generalisation demo are from Pixabay.
