# YOLOv8 Head Counter

A real-time person head counting application using YOLOv8 object detection and tracking.

## Features

- Real-time head detection and counting using YOLOv8
- Person tracking with unique ID assignment
- Support for webcam, video files, and RTSP streams
- FPS calculation and performance monitoring
- Video output saving capability
- Tracking trails visualization
- Statistics overlay with current and total counts

## Prerequisites

- Python 3.8 or higher
- Webcam or video input source
- GPU support (optional but recommended for better performance)

## Installation

1. **Clone or create the project directory:**
   ```bash
   mkdir yolov8-head-counter
   cd yolov8-head-counter
   ```

2. **Create project structure:**
   ```
   yolov8-head-counter/
   ├── models/
   ├── videos/
   ├── output/
   ├── requirements.txt
   ├── main.py
   ├── head_counter.py
   ├── utils.py
   └── README.md
   ```

3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download YOLOv8 model (automatic on first run):**
   The application will automatically download the YOLOv8 model on first run.
   Available models:
   - `yolov8n.pt` (nano - fastest, least accurate)
   - `yolov8s.pt` (small)
   - `yolov8m.pt` (medium)
   - `yolov8l.pt` (large)
   - `yolov8x.pt` (extra large - slowest, most accurate)

## Usage

### Basic Usage (Webcam):
```bash
python main.py
```

### Advanced Usage:

**Use specific model:**
```bash
python main.py --model yolov8m.pt --conf 0.6
```

**Process video file:**
```bash
python main.py --source "videos/input_video.mp4" --save --output "output/result.mp4"
```

**Use RTSP stream:**
```bash
python main.py --source "rtsp://your_camera_ip:port/stream"
```

**Full command options:**
```bash
python main.py \
    --source "videos/test.mp4" \
    --model yolov8m.pt \
    --conf 0.5 \
    --save \
    --output "output/head_count_result.mp4" \
    --show
```

### Command Line Arguments:

- `--source`: Input source (0 for webcam, video file path, or RTSP URL)
- `--model`: YOLOv8 model to use (default: yolov8n.pt)
- `--conf`: Confidence threshold (0-1, default: 0.5)
- `--save`: Save output video
- `--output`: Output video path (default: output/head_count_output.mp4)
- `--show`: Display results (default: True)

### Keyboard Controls:

- `ESC`: Exit application
- `r`: Reset counter

## Output Information

The application displays:
- **Current Heads**: Number of heads currently visible in frame
- **Total Unique Heads**: Total number of unique individuals detected
- **FPS**: Current processing frame rate
- **Bounding Boxes**: Green rectangles around detected heads
- **Track IDs**: Unique identifier for each person
- **Tracking Trails**: Red lines showing movement paths

## File Structure Details

### `main.py`
- Entry point of the application
- Command line argument parsing
- Application initialization and cleanup

### `head_counter.py`
- Core head counting logic
- YOLOv8 model integration
- Object tracking implementation
- Video processing pipeline

### `utils.py`
- Helper functions for drawing, FPS calculation
- Utility functions for video processing
- Statistics logging functions

### `requirements.txt`
- All required Python packages
- Compatible versions specified

## Performance Tips

1. **GPU Acceleration**: Install PyTorch with CUDA support for better performance:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. **Model Selection**:
   - Use `yolov8n.pt` for real-time applications on CPU
   - Use `yolov8m.pt` or `yolov8l.pt` for better accuracy with GPU
   - Use `yolov8x.pt` for highest accuracy (slowest)

3. **Resolution**: Lower input resolution for faster processing:
   ```python
   # In head_counter.py, add frame resizing
   frame = cv2.resize(frame, (640, 480))
   ```

## Troubleshooting

### Common Issues:

1. **Camera not found**: Check camera index (try 1, 2, etc.)
2. **Low FPS**: Use smaller model (yolov8n.pt) or reduce resolution
3. **CUDA out of memory**: Use CPU inference or smaller model
4. **Package conflicts**: Create virtual environment

### Error Solutions:

```bash
# Create virtual environment
python -m venv yolo_env
source yolo_env/bin/activate  # On Windows: yolo_env\Scripts\activate

# Install packages
pip install -r requirements.txt
```

## Customization

### Modify Detection Classes:
To detect specific objects, modify the class ID in `head_counter.py`:
```python
# For person detection (default)
self.person_class_id = 0

# For other objects, check COCO class list
# https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml
```

### Adjust Tracking Parameters:
Modify tracking history length:
```python
self.track_history = defaultdict(lambda: deque(maxlen=50))  # Increase for longer trails
```

### Custom Output Format:
Modify the info overlay in `add_info_overlay()` method to customize display.

## License

This project uses YOLOv8 from Ultralytics, which is licensed under AGPL-3.0.

## Credits

- YOLOv8 by Ultralytics
- OpenCV for computer vision operations
- Based on research and implementations from the computer vision community