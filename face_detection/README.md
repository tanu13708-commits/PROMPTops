# Real-Time Face Detection System

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/opencv-4.5+-green.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready, real-time face detection system using OpenCV's Deep Neural Network (DNN) module with the Caffe SSD ResNet-10 model. This system provides high-accuracy face detection with automatic face saving capabilities.

## Features

- **Real-Time Detection**: Process webcam feed with optimized performance
- **High Accuracy**: Uses pre-trained Caffe SSD ResNet-10 model
- **Configurable Confidence Threshold**: Default 60% threshold for reliable detections
- **Live Statistics**: Real-time FPS and face count display
- **Automatic Face Saving**: Detected faces are saved with timestamps
- **GPU Acceleration**: Automatic CUDA support when available
- **Professional Code Structure**: Object-oriented design with type hints
- **Comprehensive Error Handling**: Graceful handling of missing models and camera issues

## Project Structure

```
face_detection/
├── face_detector.py      # Main face detection script
├── download_models.py    # Model download utility
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── models/               # Model files (created after download)
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
└── saved_faces/          # Detected faces (created automatically)
```

## Requirements

- Python 3.7 or higher
- Webcam or camera device
- Windows, Linux, or macOS

### Dependencies

- OpenCV (opencv-python >= 4.5.0)
- NumPy (>= 1.19.0)

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/face_detection.git
cd face_detection
```

### 2. Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Model Files

```bash
python download_models.py
```

This will download:
- `deploy.prototxt` (~28 KB) - Network architecture
- `res10_300x300_ssd_iter_140000.caffemodel` (~10.4 MB) - Pre-trained weights

## Usage

### Basic Usage

```bash
python face_detector.py
```

### Controls

| Key | Action |
|-----|--------|
| `Q` | Quit the application |
| `S` | Save current faces manually |

### Configuration

You can modify detection parameters in the `FaceDetectionConfig` class:

```python
class FaceDetectionConfig:
    # Detection settings
    CONFIDENCE_THRESHOLD = 0.6      # Minimum confidence (0-1)
    
    # Display settings
    BOX_COLOR = (0, 255, 0)         # BGR color for bounding boxes
    
    # Camera settings
    CAMERA_INDEX = 0                 # Camera device index
    FRAME_WIDTH = 640               # Frame width
    FRAME_HEIGHT = 480              # Frame height
    
    # Saving settings
    SAVE_FACES = True               # Enable automatic saving
    SAVE_INTERVAL_SECONDS = 1.0     # Minimum interval between saves
    JPEG_QUALITY = 95               # JPEG compression quality
```

## API Reference

### FaceDetector Class

```python
from face_detector import FaceDetector, FaceDetectionConfig

# Initialize with custom config
config = FaceDetectionConfig()
config.CONFIDENCE_THRESHOLD = 0.7

detector = FaceDetector(
    prototxt_path="/path/to/deploy.prototxt",
    model_path="/path/to/res10_300x300_ssd_iter_140000.caffemodel",
    config=config
)

# Detect faces in a frame
faces = detector.detect_faces(frame)
# Returns: [{'box': (x, y, w, h), 'confidence': 0.95}, ...]

# Draw detections
annotated_frame = detector.draw_detections(frame, faces, fps=30.0)

# Save detected faces
saved_count = detector.save_faces(frame, faces)
```

### CameraManager Class

```python
from face_detector import CameraManager

camera = CameraManager(
    camera_index=0,
    width=640,
    height=480
)

success, frame = camera.read_frame()
camera.release()
```

## Model Information

This system uses the **SSD ResNet-10** face detection model:

| Property | Value |
|----------|-------|
| Framework | Caffe |
| Architecture | Single Shot Detector (SSD) |
| Backbone | ResNet-10 |
| Input Size | 300 x 300 |
| Training Data | Face detection datasets |
| Source | OpenCV DNN samples |

### Performance

| Hardware | Expected FPS |
|----------|-------------|
| CPU (Intel i5) | 15-25 FPS |
| CPU (Intel i7) | 25-35 FPS |
| GPU (NVIDIA GTX 1060+) | 50+ FPS |

## Troubleshooting

### Camera Not Detected

```
ERROR - Camera error: Cannot open camera at index 0
```

**Solutions:**
1. Check if webcam is connected
2. Ensure camera permissions are granted
3. Close other applications using the camera
4. Try different camera index: modify `CAMERA_INDEX` in config

### Model Files Not Found

```
ERROR - Model file error: Prototxt file not found
```

**Solution:**
Run the model download script:
```bash
python download_models.py
```

### Low FPS

**Solutions:**
1. Reduce frame resolution in config
2. Ensure no other heavy processes are running
3. Use GPU acceleration (requires opencv-contrib-python with CUDA)

### False Detections

**Solution:**
Increase confidence threshold:
```python
config.CONFIDENCE_THRESHOLD = 0.7  # or higher
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [OpenCV](https://opencv.org/) - Open Source Computer Vision Library
- [OpenCV DNN Face Detector](https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector) - Pre-trained models

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Support

For issues and questions, please open a GitHub issue.

---

Made with Python and OpenCV
