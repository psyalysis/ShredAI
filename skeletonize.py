#!/usr/bin/env python3
"""
Skeletonize - Extract pose landmarks from skateboarding clips using MediaPipe.

Usage:
    python skeletonize.py clips/ rigged/

This script processes video files in the input folder and outputs skeleton.json
files containing pose landmarks for each frame.
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any


class PoseExtractor:
    """Extract pose landmarks from video frames using MediaPipe."""
    
    def __init__(self):
        """Initialize MediaPipe pose detection."""
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # MediaPipe pose landmark names
        self.landmark_names = [
            "nose", "left_eye_inner", "left_eye", "left_eye_outer",
            "right_eye_inner", "right_eye", "right_eye_outer", "left_ear",
            "right_ear", "mouth_left", "mouth_right", "left_shoulder",
            "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
            "right_wrist", "left_pinky", "right_pinky", "left_index",
            "right_index", "left_thumb", "right_thumb", "left_hip",
            "right_hip", "left_knee", "right_knee", "left_ankle",
            "right_ankle", "left_heel", "right_heel", "left_foot_index",
            "right_foot_index"
        ]
    
    def extract_landmarks(self, frame: np.ndarray) -> Dict[str, List[float]]:
        """
        Extract pose landmarks from a single frame.
        
        Args:
            frame: Input video frame as numpy array
            
        Returns:
            Dictionary mapping landmark names to [x, y, visibility]
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        results = self.pose.process(rgb_frame)
        
        landmarks = {}
        
        if results.pose_landmarks:
            for i, landmark in enumerate(results.pose_landmarks.landmark):
                landmark_name = self.landmark_names[i]
                landmarks[landmark_name] = [
                    landmark.x,  # Normalized x coordinate (0-1)
                    landmark.y,  # Normalized y coordinate (0-1)
                    landmark.visibility  # MediaPipe confidence score
                ]
        else:
            # If no pose detected, return zeros for all landmarks
            for landmark_name in self.landmark_names:
                landmarks[landmark_name] = [0.0, 0.0, 0.0]
        
        return landmarks
    
    def process_video(self, video_path: str) -> Dict[str, Any]:
        """
        Process entire video and extract landmarks for each frame.
        
        Args:
            video_path: Path to input video file
            
        Returns:
            Dictionary containing video metadata and frame data
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        frames_data = []
        frame_count = 0
        
        print(f"Processing {os.path.basename(video_path)} ({total_frames} frames)...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract landmarks for current frame
            landmarks = self.extract_landmarks(frame)
            
            frame_data = {
                "frame": frame_count,
                "joints": landmarks
            }
            frames_data.append(frame_data)
            
            frame_count += 1
            
            # Progress indicator
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"  Progress: {progress:.1f}% ({frame_count}/{total_frames})")
        
        cap.release()
        
        return {
            "video": os.path.basename(video_path),
            "fps": fps,
            "frames": frames_data
        }


def process_clips(input_folder: str, output_folder: str) -> None:
    """
    Process all video clips in input folder and save skeleton data.
    
    Args:
        input_folder: Path to folder containing video clips
        output_folder: Path to folder where skeleton data will be saved
    """
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    
    # Create output folder if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Supported video formats
    video_extensions = {'.mp4', '.mov', '.avi', '.mkv', '.wmv', '.flv'}
    
    # Find all video files
    video_files = []
    for ext in video_extensions:
        video_files.extend(input_path.glob(f"*{ext}"))
        video_files.extend(input_path.glob(f"*{ext.upper()}"))
    
    if not video_files:
        print(f"No video files found in {input_folder}")
        return
    
    print(f"Found {len(video_files)} video files to process")
    
    # Initialize pose extractor
    extractor = PoseExtractor()
    
    # Process each video file
    for video_file in video_files:
        try:
            print(f"\nProcessing: {video_file.name}")
            
            # Extract pose data
            skeleton_data = extractor.process_video(str(video_file))
            
            # Create output folder for this clip
            clip_name = video_file.stem  # filename without extension
            clip_output_folder = output_path / clip_name
            clip_output_folder.mkdir(exist_ok=True)
            
            # Save skeleton data
            skeleton_file = clip_output_folder / "skeleton.json"
            with open(skeleton_file, 'w') as f:
                json.dump(skeleton_data, f, indent=2)
            
            print(f"  ✓ Saved skeleton data to {skeleton_file}")
            
        except Exception as e:
            print(f"  ✗ Error processing {video_file.name}: {str(e)}")
            continue
    
    print(f"\nProcessing complete! Check {output_folder} for results.")


def main():
    """Main entry point."""
    if len(sys.argv) != 3:
        print("Usage: python skeletonize.py <input_folder> <output_folder>")
        print("Example: python skeletonize.py clips/ rigged/")
        sys.exit(1)
    
    input_folder = sys.argv[1]
    output_folder = sys.argv[2]
    
    # Validate input folder
    if not os.path.exists(input_folder):
        print(f"Error: Input folder '{input_folder}' does not exist")
        sys.exit(1)
    
    if not os.path.isdir(input_folder):
        print(f"Error: '{input_folder}' is not a directory")
        sys.exit(1)
    
    print("Skeletonize - Pose Landmark Extractor")
    print("=" * 40)
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print()
    
    try:
        process_clips(input_folder, output_folder)
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
