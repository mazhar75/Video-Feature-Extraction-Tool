"""
Video Feature Extraction Tool

Extracts visual and temporal features from video files:
- Shot cut detection
- Motion analysis
- Text detection (OCR)
- Object vs. person dominance
"""

import cv2
import numpy as np
import json
import argparse
from pathlib import Path


def detect_shot_cuts(video_path, threshold=0.5, frame_skip=5):
    """
    Detect hard cuts in video using Histogram + Bhattacharyya Distance.
    
    Args:
        video_path: Path to video file
        threshold: BD threshold for shot cut detection (default: 0.5)
        frame_skip: Process every Nth frame (default: 1 = every frame)
    
    Returns:
        Integer count of detected shot cuts
    """
    cap = cv2.VideoCapture(str(video_path))
    shot_cuts = 0
    prev_hist = None
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_skip != 0:
            frame_count += 1
            continue
        
        # Convert to grayscale and calculate histogram
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist / (hist.sum() + 1e-7)  # Normalize
        
        if prev_hist is not None:
            # Calculate Bhattacharyya Distance
            bhatt_dist = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            
            # If distance exceeds threshold, it's a shot cut
            if bhatt_dist > threshold:
                shot_cuts += 1
        
        prev_hist = hist
        frame_count += 1
    
    cap.release()
    return shot_cuts


def analyze_motion(video_path, frame_skip=1):
    """
    Analyze motion in video using Dense Optical Flow (Farneback).
    
    Args:
        video_path: Path to video file
        frame_skip: Process every Nth frame pair (default: 1 = every frame)
    
    Returns:
        Average motion magnitude (float)
    """
    cap = cv2.VideoCapture(str(video_path))
    motion_values = []
    prev_gray = None
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_skip != 0:
            frame_count += 1
            continue
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if prev_gray is not None:
            # Calculate dense optical flow using Farneback method
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            
            # Calculate magnitude of flow vectors
            magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
            
            # Average motion magnitude for this frame pair
            avg_motion = np.mean(magnitude)
            motion_values.append(avg_motion)
        
        prev_gray = gray
        frame_count += 1
    
    cap.release()
    
    # Return average motion across all frame pairs
    return np.mean(motion_values) if motion_values else 0.0


def detect_text(video_path, frame_skip=30):
    """
    Detect text presence in video using Tesseract OCR.
    
    Args:
        video_path: Path to video file
        frame_skip: Sample every Nth frame (default: 30)
    
    Returns:
        Text present ratio (float between 0.0 and 1.0)
    """
    try:
        import pytesseract
    except ImportError:
        print("Warning: pytesseract not installed. Text detection skipped.")
        return 0.0
    
    cap = cv2.VideoCapture(str(video_path))
    frames_with_text = 0
    total_frames_analyzed = 0
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_skip == 0:
            # Convert to grayscale for OCR
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Run OCR
            text = pytesseract.image_to_string(gray)
            
            # Check if text was detected (non-empty string)
            if text.strip():
                frames_with_text += 1
            
            total_frames_analyzed += 1
        
        frame_count += 1
    
    cap.release()
    
    # Calculate text present ratio
    if total_frames_analyzed == 0:
        return 0.0
    
    return frames_with_text / total_frames_analyzed


def analyze_person_object_dominance(video_path, confidence_threshold=0.4, frame_skip=30):
    """
    Calculate ratio of people versus objects using YOLO.
    
    Args:
        video_path: Path to video file
        confidence_threshold: Confidence threshold for detections (default: 0.4)
        frame_skip: Sample every Nth frame (default: 30)
    
    Returns:
        Person ratio (float between 0.0 and 1.0)
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Warning: ultralytics not installed. Object detection skipped.")
        return 0.0
    
    # Load YOLO model (COCO pre-trained)
    model = YOLO('yolov8n.pt')  # nano model for speed
    
    cap = cv2.VideoCapture(str(video_path))
    person_count = 0
    object_count = 0
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_skip == 0:
            # Run YOLO detection
            results = model(frame, conf=confidence_threshold, verbose=False)
            
            # Count detections
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    class_id = int(box.cls[0])
                    # COCO class 0 = person
                    if class_id == 0:
                        person_count += 1
                    else:
                        object_count += 1
        
        frame_count += 1
    
    cap.release()
    
    # Calculate person ratio
    total_detections = person_count + object_count
    if total_detections == 0:
        return 0.0
    
    return person_count / total_detections


def extract_features(video_path, shot_cut_threshold=0.5):
    """
    Extract all features from video file.
    
    Args:
        video_path: Path to video file
        shot_cut_threshold: Threshold for shot cut detection
    
    Returns:
        Dictionary containing all extracted features
    """
    video_path = Path(video_path)
    
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    print(f"Processing video: {video_path}")
    print("Extracting features...")
    
    # Extract features
    print("  - Detecting shot cuts...")
    shot_cuts = detect_shot_cuts(video_path, threshold=shot_cut_threshold)
    
    print("  - Analyzing motion...")
    avg_motion = analyze_motion(video_path)
    
    print("  - Detecting text...")
    text_ratio = detect_text(video_path)
    
    print("  - Analyzing person/object dominance...")
    person_ratio = analyze_person_object_dominance(video_path)
    
    # Compile results
    features = {
        "shot_cuts": int(shot_cuts),
        "average_motion": float(avg_motion),
        "text_present_ratio": float(text_ratio),
        "person_object_ratio": float(person_ratio)
    }
    
    return features


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(description='Extract features from video files')
    parser.add_argument('video_path', type=str, help='Path to video file')
    parser.add_argument('--output', '-o', type=str, help='Output JSON file path (optional)')
    parser.add_argument('--threshold', '-t', type=float, default=0.5,
                       help='Shot cut detection threshold (default: 0.5)')
    
    args = parser.parse_args()
    
    try:
        # Extract features
        features = extract_features(args.video_path, shot_cut_threshold=args.threshold)
        
        # Print results
        print("\nExtracted Features:")
        print(json.dumps(features, indent=2))
        
        # Save to file if output path specified
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(features, f, indent=2)
            print(f"\nFeatures saved to: {args.output}")
    
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

