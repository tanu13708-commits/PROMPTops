"""
Model Download Script for Face Detection System

This script downloads the required Caffe model files for the face detection system:
- deploy.prototxt: Network architecture definition
- res10_300x300_ssd_iter_140000.caffemodel: Pre-trained weights

Author: PROMPTops
License: MIT
"""

import os
import sys
import urllib.request
import hashlib
from typing import Optional

# Model file URLs from OpenCV's GitHub repository
MODEL_FILES = {
    "deploy.prototxt": {
        "url": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
        "size_approx": "28 KB",
        "description": "Network architecture definition"
    },
    "res10_300x300_ssd_iter_140000.caffemodel": {
        "url": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
        "size_approx": "10.4 MB",
        "description": "Pre-trained model weights"
    }
}


def get_models_directory() -> str:
    """Get the absolute path to the models directory."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, "models")
    return models_dir


def download_file(url: str, destination: str, description: str = "") -> bool:
    """
    Download a file from URL to destination with progress display.
    
    Args:
        url: Source URL
        destination: Local file path
        description: File description for display
    
    Returns:
        True if download successful, False otherwise
    """
    print(f"\nDownloading: {os.path.basename(destination)}")
    if description:
        print(f"  Description: {description}")
    print(f"  URL: {url}")
    print(f"  Destination: {destination}")
    
    try:
        # Create a progress callback
        def progress_callback(block_num: int, block_size: int, total_size: int) -> None:
            if total_size > 0:
                downloaded = block_num * block_size
                percent = min(100, (downloaded / total_size) * 100)
                bar_length = 40
                filled_length = int(bar_length * percent / 100)
                bar = '█' * filled_length + '░' * (bar_length - filled_length)
                sys.stdout.write(f"\r  Progress: [{bar}] {percent:.1f}%")
                sys.stdout.flush()
        
        # Download the file
        urllib.request.urlretrieve(url, destination, progress_callback)
        print()  # New line after progress bar
        
        # Verify file exists and has content
        if os.path.exists(destination) and os.path.getsize(destination) > 0:
            file_size = os.path.getsize(destination)
            size_str = format_size(file_size)
            print(f"  ✓ Downloaded successfully ({size_str})")
            return True
        else:
            print(f"  ✗ Download failed: File is empty or missing")
            return False
            
    except urllib.error.URLError as e:
        print(f"\n  ✗ URL Error: {e.reason}")
        return False
    except urllib.error.HTTPError as e:
        print(f"\n  ✗ HTTP Error {e.code}: {e.reason}")
        return False
    except Exception as e:
        print(f"\n  ✗ Error: {e}")
        return False


def format_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def verify_models(models_dir: str) -> bool:
    """
    Verify that all model files exist and are valid.
    
    Args:
        models_dir: Path to models directory
    
    Returns:
        True if all files are valid, False otherwise
    """
    print("\nVerifying model files...")
    all_valid = True
    
    for filename in MODEL_FILES.keys():
        filepath = os.path.join(models_dir, filename)
        
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            if size > 0:
                print(f"  ✓ {filename} ({format_size(size)})")
            else:
                print(f"  ✗ {filename} (empty file)")
                all_valid = False
        else:
            print(f"  ✗ {filename} (not found)")
            all_valid = False
    
    return all_valid


def main() -> None:
    """Main function to download model files."""
    print("=" * 60)
    print("Face Detection Model Download Script")
    print("=" * 60)
    
    # Create models directory
    models_dir = get_models_directory()
    print(f"\nModels directory: {models_dir}")
    
    try:
        os.makedirs(models_dir, exist_ok=True)
        print("  ✓ Directory ready")
    except OSError as e:
        print(f"  ✗ Cannot create directory: {e}")
        sys.exit(1)
    
    # Check existing files
    existing_files = []
    missing_files = []
    
    for filename in MODEL_FILES.keys():
        filepath = os.path.join(models_dir, filename)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            existing_files.append(filename)
        else:
            missing_files.append(filename)
    
    if existing_files:
        print(f"\nExisting files: {', '.join(existing_files)}")
    
    if not missing_files:
        print("\n✓ All model files already exist!")
        if verify_models(models_dir):
            print("\nYou can now run: python face_detector.py")
            return
    
    # Download missing files
    print(f"\nFiles to download: {len(missing_files)}")
    
    success_count = 0
    for filename in missing_files:
        file_info = MODEL_FILES[filename]
        destination = os.path.join(models_dir, filename)
        
        if download_file(file_info["url"], destination, file_info["description"]):
            success_count += 1
    
    # Final verification
    print("\n" + "=" * 60)
    if verify_models(models_dir):
        print("\n✓ All models downloaded and verified successfully!")
        print("\nYou can now run: python face_detector.py")
    else:
        print("\n✗ Some files are missing or invalid.")
        print("Please check your internet connection and try again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
