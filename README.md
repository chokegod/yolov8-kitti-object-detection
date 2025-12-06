# KITTI Object Detection with YOLOv8

This project implements object detection on the KITTI Vision Benchmark Suite dataset using YOLOv8. The model is trained to detect 6 classes of objects commonly found in autonomous driving scenarios: Cars, Pedestrians, Vans, Cyclists, Trucks, and Trams.

## Dataset

This project uses the **KITTI Vision Benchmark Suite** dataset, specifically the 2D Object Detection dataset.

### Dataset Information
- **Source**: [KITTI Vision Benchmark Suite](http://www.cvlibs.net/datasets/kitti/)
- **Dataset**: 2D Object Detection Benchmark
- **Classes**: Car, Pedestrian, Van, Cyclist, Truck, Tram

### Download Instructions

1. Visit the [KITTI 2D Object Detection](http://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d) page
2. Download the following files:
   - **Left color images of object data set** (12 GB)
   - **Training labels of object data set** (5 MB)
3. Extract the downloaded files into your project directory with the following structure:
   ```
   project_root/
   ├── data_object_image_2/
   │   └── training/
   │       └── image_2/
   ├── data_object_label_2/
   │   └── training/
   │       └── label_2/
   ```

### Citation


@INPROCEEDINGS{Geiger2012CVPR,
  author = {Andreas Geiger and Philip Lenz and Raquel Urtasun},
  title = {Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite},
  booktitle = {Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2012}
}


## Project Structure

```
project_root/
├── Code.ipynb                     # Main training and evaluation notebook
├── video_detection.ipynb          # Video inference notebook
├── kitti.yaml                     # YOLO dataset configuration
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── data_object_image_2/          # KITTI images (download separately)
├── data_object_label_2/          # KITTI labels (download separately)
├── images/                        # Processed images (auto-generated)
│   ├── training/
│   └── validation/
├── labels/                        # Processed YOLO format labels (auto-generated)
│   ├── training/
│   └── validation/
└── runs/                          # Training outputs (auto-generated)
    └── detect/
```

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended for training)
- 16GB+ RAM
- ~50GB free disk space

See `requirements.txt` for complete list of dependencies.

## Installation

1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd <project-directory>
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Download and extract the KITTI dataset (see Dataset section above)

## Usage

### 1. Data Preparation

Run the first sections of `Code - Copy.ipynb` to:
- Load and process KITTI labels
- Convert to YOLO format
- Split data into training/validation sets (80/20 split)
- Create directory structure
- Visualize annotations

### 2. Create Dataset Configuration

Create a `kitti.yaml` file in the project root:

```yaml
path: ./
train: images/training
val: images/validation

names:
  0: Car
  1: Pedestrian
  2: Van
  3: Cyclist
  4: Truck
  5: Tram
```

### 3. Train the Model

The training notebook includes:
- GPU/CUDA verification
- YOLOv8s model loading
- Training with optimized hyperparameters for KITTI
- Validation metrics
- Visualization of results


### 4. Evaluate the Model

The notebook includes evaluation cells that:
- Load the best trained model
- Run validation with visualizations
- Display confusion matrix
- Show precision-recall curves
- Run inference on sample images

### 5. Video Inference

Use `video_detection - Copy.ipynb` to run detection on video files:

```python
from ultralytics import YOLO

model = YOLO('runs/detect/kitti_yolov8s5/weights/best.pt')
model.predict(source='video.mp4', save=True, conf=0.5)
```

## Results

After training, you'll find:
- **Best model weights**: `runs/detect/kitti_yolov8s/weights/best.pt`
- **Training curves**: `runs/detect/kitti_yolov8s/results.png`
- **Validation predictions**: `runs/detect/val/val_batch*_pred.jpg`
- **Confusion matrix**: `runs/detect/val/confusion_matrix.png`
- **PR curves**: `runs/detect/val/PR_curve.png`

## Key Features

- **KITTI-optimized training**: Rectangular training mode for KITTI's unique aspect ratio
- **Data augmentation**: HSV, translation, scaling, flipping, mosaic
- **Comprehensive evaluation**: mAP metrics, confusion matrix, per-class performance
- **Visualization tools**: Ground truth vs predictions, detection grid views
- **Video inference**: Real-time object detection on video files

## Model Performance

Expected metrics on KITTI validation set:
- **mAP50**: ~0.70-0.80
- **mAP50-95**: ~0.45-0.55

Performance varies by class:
- Car: Highest accuracy (most common)
- Pedestrian, Cyclist: Good accuracy
- Truck, Van, Tram: Lower accuracy (less common)

## Troubleshooting


## License

This project code is provided as-is for educational and research purposes.

**KITTI Dataset License**: The KITTI dataset has its own license terms. Please refer to the [KITTI website](http://www.cvlibs.net/datasets/kitti/) for dataset usage terms and conditions.

## Acknowledgments

- KITTI Vision Benchmark Suite for providing the dataset
- Ultralytics for the YOLOv8 implementation
- PyTorch and OpenCV communities

## References

1. [KITTI Vision Benchmark Suite](http://www.cvlibs.net/datasets/kitti/)
2. [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
3. [YOLOv8 Documentation](https://docs.ultralytics.com/)

## Contact

For questions or issues, please open an issue in the repository.
