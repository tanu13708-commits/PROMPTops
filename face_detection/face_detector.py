"""
Real-Time Face Detection System using OpenCV DNN (Caffe SSD Res10 Model)

This module provides a production-ready face detection system that:
- Captures video from webcam in real-time
- Detects faces using a pre-trained Caffe SSD model
- Draws bounding boxes with confidence scores
- Displays real-time FPS and face count
- Automatically saves detected faces to disk

Author: PROMPTops
License: MIT
"""

import os
import sys
import time
import logging
from datetime import datetime
from typing import Tuple, Optional, List

# Suppress OpenCV internal warnings (e.g., "can't grab frame")
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import cv2
import numpy as np

# Configure logging for production use
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class FaceDetectionConfig:
    """Configuration class for face detection parameters."""
    
    # Model configuration
    CONFIDENCE_THRESHOLD: float = 0.6
    INPUT_SIZE: Tuple[int, int] = (300, 300)
    MEAN_VALUES: Tuple[float, float, float] = (104.0, 177.0, 123.0)
    
    # Display configuration
    BOX_COLOR: Tuple[int, int, int] = (0, 255, 0)  # Green
    TEXT_COLOR: Tuple[int, int, int] = (0, 255, 0)  # Green
    BOX_THICKNESS: int = 2
    FONT_SCALE: float = 0.6
    FONT_THICKNESS: int = 2
    
    # Saving configuration
    SAVE_FACES: bool = True
    SAVE_INTERVAL_SECONDS: float = 5.0  # Minimum interval between saves (reduced logging)
    JPEG_QUALITY: int = 95
    
    # Camera configuration
    CAMERA_INDEX: int = 0
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480


class FaceDetector:
    """
    Production-ready face detection class using OpenCV DNN with Caffe SSD model.
    
    This class handles:
    - Model loading and validation
    - Real-time face detection
    - Bounding box drawing
    - Face saving functionality
    - FPS calculation
    """
    
    def __init__(
        self,
        prototxt_path: str,
        model_path: str,
        config: Optional[FaceDetectionConfig] = None
    ):
        """
        Initialize the face detector.
        
        Args:
            prototxt_path: Absolute path to deploy.prototxt file
            model_path: Absolute path to .caffemodel file
            config: Optional configuration object
        
        Raises:
            FileNotFoundError: If model files are not found
            RuntimeError: If model fails to load
        """
        self.config = config or FaceDetectionConfig()
        self.prototxt_path = os.path.abspath(prototxt_path)
        self.model_path = os.path.abspath(model_path)
        
        # Validate and load model
        self._validate_model_files()
        self.net = self._load_model()
        
        # Initialize face saving directory
        self.save_dir = self._setup_save_directory()
        self.last_save_time = 0
        
        # FPS calculation variables
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.current_fps = 0.0
        
        logger.info("FaceDetector initialized successfully")
    
    def _validate_model_files(self) -> None:
        """
        Validate that required model files exist.
        
        Raises:
            FileNotFoundError: If any model file is missing
        """
        if not os.path.isfile(self.prototxt_path):
            raise FileNotFoundError(
                f"Prototxt file not found: {self.prototxt_path}\n"
                "Please download deploy.prototxt from the OpenCV repository."
            )
        
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(
                f"Caffe model file not found: {self.model_path}\n"
                "Please download res10_300x300_ssd_iter_140000.caffemodel"
            )
        
        logger.info(f"Model files validated: {self.prototxt_path}, {self.model_path}")
    
    def _load_model(self) -> cv2.dnn.Net:
        """
        Load the Caffe DNN model.
        
        Returns:
            Loaded OpenCV DNN network
        
        Raises:
            RuntimeError: If model fails to load
        """
        try:
            net = cv2.dnn.readNetFromCaffe(self.prototxt_path, self.model_path)
            
            # Use CUDA if available, otherwise fall back to CPU
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                logger.info("Using CUDA backend for inference")
            else:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                logger.info("Using CPU backend for inference")
            
            return net
        except cv2.error as e:
            raise RuntimeError(f"Failed to load Caffe model: {e}")
    
    def _setup_save_directory(self) -> str:
        """
        Create directory for saving detected faces.
        
        Returns:
            Absolute path to save directory
        """
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir = os.path.join(script_dir, "saved_faces")
        
        try:
            os.makedirs(save_dir, exist_ok=True)
            logger.info(f"Save directory ready: {save_dir}")
        except OSError as e:
            logger.warning(f"Could not create save directory: {e}")
            # Fall back to current working directory
            save_dir = os.path.join(os.getcwd(), "saved_faces")
            os.makedirs(save_dir, exist_ok=True)
        
        return save_dir
    
    def detect_faces(self, frame: np.ndarray) -> List[dict]:
        """
        Detect faces in a given frame.
        
        Args:
            frame: BGR image as numpy array
        
        Returns:
            List of dictionaries containing face info:
            - 'box': (x, y, w, h) bounding box
            - 'confidence': detection confidence (0-1)
        """
        height, width = frame.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, self.config.INPUT_SIZE),
            scalefactor=1.0,
            size=self.config.INPUT_SIZE,
            mean=self.config.MEAN_VALUES,
            swapRB=False,
            crop=False
        )
        
        # Forward pass through network
        self.net.setInput(blob)
        detections = self.net.forward()
        
        faces = []
        
        # Process detections
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > self.config.CONFIDENCE_THRESHOLD:
                # Get bounding box coordinates
                box = detections[0, 0, i, 3:7] * np.array([width, height, width, height])
                x1, y1, x2, y2 = box.astype(int)
                
                # Ensure coordinates are within frame boundaries
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width, x2)
                y2 = min(height, y2)
                
                # Calculate width and height
                w = x2 - x1
                h = y2 - y1
                
                # Only add valid faces
                if w > 0 and h > 0:
                    faces.append({
                        'box': (x1, y1, w, h),
                        'confidence': float(confidence)
                    })
        
        return faces
    
    def draw_detections(
        self,
        frame: np.ndarray,
        faces: List[dict],
        fps: float
    ) -> np.ndarray:
        """
        Draw bounding boxes and information on frame.
        
        Args:
            frame: Original BGR frame
            faces: List of detected face dictionaries
            fps: Current frames per second
        
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        
        # Draw bounding boxes for each face
        for face in faces:
            x, y, w, h = face['box']
            confidence = face['confidence']
            
            # Draw rectangle
            cv2.rectangle(
                annotated_frame,
                (x, y),
                (x + w, y + h),
                self.config.BOX_COLOR,
                self.config.BOX_THICKNESS
            )
            
            # Draw confidence label
            label = f"{confidence * 100:.1f}%"
            label_size, _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                self.config.FONT_SCALE,
                self.config.FONT_THICKNESS
            )
            
            # Draw label background
            cv2.rectangle(
                annotated_frame,
                (x, y - label_size[1] - 10),
                (x + label_size[0], y),
                self.config.BOX_COLOR,
                cv2.FILLED
            )
            
            # Draw label text
            cv2.putText(
                annotated_frame,
                label,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.config.FONT_SCALE,
                (0, 0, 0),  # Black text
                self.config.FONT_THICKNESS
            )
        
        # Draw info panel at top
        info_panel_height = 60
        cv2.rectangle(
            annotated_frame,
            (0, 0),
            (annotated_frame.shape[1], info_panel_height),
            (0, 0, 0),
            cv2.FILLED
        )
        
        # Face count
        face_text = f"Faces Detected: {len(faces)}"
        cv2.putText(
            annotated_frame,
            face_text,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            self.config.TEXT_COLOR,
            2
        )
        
        # FPS display
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            annotated_frame,
            fps_text,
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            self.config.TEXT_COLOR,
            2
        )
        
        # Instructions
        instruction_text = "Press 'Q' to quit | Press 'S' to save snapshot"
        text_size, _ = cv2.getTextSize(
            instruction_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            1
        )
        cv2.putText(
            annotated_frame,
            instruction_text,
            (annotated_frame.shape[1] - text_size[0] - 10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        
        return annotated_frame
    
    def save_faces(
        self,
        frame: np.ndarray,
        faces: List[dict],
        force_save: bool = False
    ) -> int:
        """
        Save detected faces to disk.
        
        Args:
            frame: Original BGR frame
            faces: List of detected face dictionaries
            force_save: If True, ignore save interval
        
        Returns:
            Number of faces saved
        """
        if not self.config.SAVE_FACES:
            return 0
        
        current_time = time.time()
        
        # Check save interval (unless force_save)
        if not force_save:
            if current_time - self.last_save_time < self.config.SAVE_INTERVAL_SECONDS:
                return 0
        
        saved_count = 0
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        
        for idx, face in enumerate(faces):
            x, y, w, h = face['box']
            confidence = face['confidence']
            
            # Add padding around face (10% on each side)
            padding_x = int(w * 0.1)
            padding_y = int(h * 0.1)
            
            # Calculate padded coordinates
            x1 = max(0, x - padding_x)
            y1 = max(0, y - padding_y)
            x2 = min(frame.shape[1], x + w + padding_x)
            y2 = min(frame.shape[0], y + h + padding_y)
            
            # Extract face region
            face_img = frame[y1:y2, x1:x2]
            
            if face_img.size > 0:
                # Generate filename with timestamp and confidence
                filename = f"face_{timestamp}_{idx}_conf{int(confidence*100)}.jpg"
                filepath = os.path.join(self.save_dir, filename)
                
                # Save with JPEG quality setting
                cv2.imwrite(
                    filepath,
                    face_img,
                    [cv2.IMWRITE_JPEG_QUALITY, self.config.JPEG_QUALITY]
                )
                saved_count += 1
                logger.debug(f"Saved face: {filepath}")
        
        if saved_count > 0:
            self.last_save_time = current_time
            logger.debug(f"Saved {saved_count} face(s) to {self.save_dir}")
        
        return saved_count
    
    def calculate_fps(self) -> float:
        """
        Calculate current frames per second.
        
        Returns:
            Current FPS value
        """
        self.fps_frame_count += 1
        elapsed_time = time.time() - self.fps_start_time
        
        # Update FPS every second
        if elapsed_time >= 1.0:
            self.current_fps = self.fps_frame_count / elapsed_time
            self.fps_frame_count = 0
            self.fps_start_time = time.time()
        
        return self.current_fps


class CameraManager:
    """
    Manages camera capture with error handling and auto-reconnection.
    """
    
    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480):
        """
        Initialize camera manager.
        
        Args:
            camera_index: Camera device index
            width: Desired frame width
            height: Desired frame height
        
        Raises:
            RuntimeError: If camera cannot be opened
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap = None
        
        self._initialize_camera()
    
    def _initialize_camera(self) -> None:
        """
        Initialize or reinitialize the camera.
        
        Raises:
            RuntimeError: If camera cannot be opened
        """
        # Release existing capture if any
        if self.cap is not None:
            self.cap.release()
        
        # Try to open camera
        self.cap = cv2.VideoCapture(self.camera_index)
        
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera at index {self.camera_index}.\n"
                "Please check if:\n"
                "  1. A webcam is connected\n"
                "  2. Camera permissions are granted\n"
                "  3. No other application is using the camera"
            )
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
        
        # Get actual resolution
        actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        
        logger.info(f"Camera initialized: {actual_width}x{actual_height}")
    
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from the camera.
        
        Returns:
            Tuple of (success, frame)
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None
        
        return self.cap.read()
    
    def release(self) -> None:
        """Release camera resources."""
        if self.cap is not None:
            self.cap.release()
            logger.info("Camera released")


def get_model_paths() -> Tuple[str, str]:
    """
    Get absolute paths to model files.
    
    Returns:
        Tuple of (prototxt_path, model_path)
    """
    # Get script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, "models")
    
    prototxt_path = os.path.join(models_dir, "deploy.prototxt")
    model_path = os.path.join(models_dir, "res10_300x300_ssd_iter_140000.caffemodel")
    
    return prototxt_path, model_path


def run_face_detection() -> None:
    """
    Main function to run the face detection system.
    
    This function initializes all components and runs the main detection loop.
    """
    logger.info("=" * 60)
    logger.info("Real-Time Face Detection System")
    logger.info("Using OpenCV DNN with Caffe SSD Res10 Model")
    logger.info("=" * 60)
    
    # Get model paths
    prototxt_path, model_path = get_model_paths()
    
    # Initialize configuration
    config = FaceDetectionConfig()
    
    # Initialize face detector
    try:
        detector = FaceDetector(prototxt_path, model_path, config)
    except FileNotFoundError as e:
        logger.error(f"Model file error: {e}")
        logger.info("Please run 'python download_models.py' to download model files.")
        sys.exit(1)
    except RuntimeError as e:
        logger.error(f"Model loading error: {e}")
        sys.exit(1)
    
    # Initialize camera
    try:
        camera = CameraManager(
            camera_index=config.CAMERA_INDEX,
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT
        )
    except RuntimeError as e:
        logger.error(f"Camera error: {e}")
        sys.exit(1)
    
    logger.info("Starting face detection. Press 'Q' to quit.")
    
    window_name = "Real-Time Face Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(window_name, 100, 100)  # Position window on screen
    
    total_faces_saved = 0
    first_frame = True
    frame_fail_count = 0
    
    try:
        while True:
            # Read frame
            success, frame = camera.read_frame()
            
            if not success or frame is None:
                frame_fail_count += 1
                # Only log warning after multiple failures
                if frame_fail_count > 10:
                    logger.warning("Camera having issues, attempting to reconnect...")
                    frame_fail_count = 0
                time.sleep(0.1)
                continue
            
            frame_fail_count = 0  # Reset on success
            
            # Detect faces
            faces = detector.detect_faces(frame)
            
            # Calculate FPS
            fps = detector.calculate_fps()
            
            # Save faces automatically
            saved = detector.save_faces(frame, faces)
            total_faces_saved += saved
            
            # Draw detections on frame
            display_frame = detector.draw_detections(frame, faces, fps)
            
            # Show frame
            cv2.imshow(window_name, display_frame)
            
            # Bring window to front on first frame (Windows fix)
            if first_frame:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
                cv2.waitKey(100)
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)
                first_frame = False
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == ord('Q'):
                logger.info("Quit command received")
                break
            elif key == ord('s') or key == ord('S'):
                # Manual snapshot
                saved = detector.save_faces(frame, faces, force_save=True)
                if saved > 0:
                    logger.info(f"Manual snapshot: saved {saved} face(s)")
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    
    finally:
        # Cleanup
        camera.release()
        cv2.destroyAllWindows()
        
        logger.info("=" * 60)
        logger.info(f"Session ended. Total faces saved: {total_faces_saved}")
        logger.info(f"Saved faces location: {detector.save_dir}")
        logger.info("=" * 60)


def main() -> None:
    """Entry point for the face detection system."""
    try:
        run_face_detection()
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
