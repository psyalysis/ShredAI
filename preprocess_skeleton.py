#!/usr/bin/env python3
"""
Skeleton Data Preprocessing Script

Cleans and smooths MediaPipe Pose skeleton data by:
1. Detecting and removing drastic jumps (outliers)
2. Applying smoothing filters to reduce jitter
3. Interpolating missing values

Usage:
    python preprocess_skeleton.py rigged/trick_001/skeleton.json
"""

import json
import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d


def load_skeleton(path: str) -> Dict[str, Any]:
    """Load skeleton data from JSON file"""
    try:
        with open(path, 'r') as f:
            data = json.load(f)
        print(f"[OK] Loaded skeleton data: {len(data['frames'])} frames")
        return data
    except Exception as e:
        print(f"[ERROR] Error loading skeleton data: {e}")
        return None


def save_skeleton(path: str, data: Dict[str, Any]) -> bool:
    """Save preprocessed skeleton data to JSON file"""
    try:
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[OK] Saved preprocessed skeleton: {path}")
        return True
    except Exception as e:
        print(f"[ERROR] Error saving skeleton data: {e}")
        return False


def calculate_frame_dimensions(frames: List[Dict]) -> Tuple[float, float]:
    """Calculate frame width and height from skeleton data"""
    if not frames:
        return 1.0, 1.0
    
    # Get all x, y coordinates to determine bounds
    all_x, all_y = [], []
    for frame in frames:
        for joint_name, joint_data in frame['joints'].items():
            if len(joint_data) >= 2:
                all_x.append(joint_data[0])
                all_y.append(joint_data[1])
    
    if not all_x or not all_y:
        return 1.0, 1.0
    
    frame_width = max(all_x) - min(all_x)
    frame_height = max(all_y) - min(all_y)
    
    return frame_width, frame_height


def detect_invalid_frames(frames: List[Dict]) -> List[bool]:
    """Detect frames with all joints at (0,0) - these are invalid detections"""
    invalid_frames = []
    
    for frame in frames:
        joints = frame['joints']
        all_zero = True
        
        for joint_name, joint_data in joints.items():
            if len(joint_data) >= 2:
                x, y = joint_data[0], joint_data[1]
                # Check if joint has valid coordinates (not 0,0)
                if x != 0.0 or y != 0.0:
                    all_zero = False
                    break
        
        invalid_frames.append(all_zero)
    
    return invalid_frames


def find_first_valid_frame(frames: List[Dict]) -> int:
    """Find the first frame with valid skeleton detection"""
    invalid_frames = detect_invalid_frames(frames)
    
    for i, is_invalid in enumerate(invalid_frames):
        if not is_invalid:
            return i
    
    return len(frames) - 1  # If no valid frames found, return last frame


def handle_initial_invalid_frames(frames: List[Dict], strategy: str = 'stable_center') -> List[Dict]:
    """Handle initial frames with invalid skeleton detection"""
    invalid_frames = detect_invalid_frames(frames)
    first_valid_idx = find_first_valid_frame(frames)
    
    if first_valid_idx == 0:
        print("  All frames have valid skeleton data")
        return frames
    
    print(f"  Found {first_valid_idx} invalid initial frames, first valid frame: {first_valid_idx}")
    
    if strategy == 'hide':
        # Keep invalid frames as (0,0) - they won't be drawn
        print("  Strategy: Hide invalid frames (keep as 0,0)")
        return frames
    elif strategy == 'extend_first_valid':
        # Extend the first valid frame backwards to fill invalid frames
        print("  Strategy: Extend first valid frame backwards")
        processed_frames = frames.copy()
        
        if first_valid_idx < len(frames):
            first_valid_frame = frames[first_valid_idx]
            
            for i in range(first_valid_idx):
                processed_frames[i] = first_valid_frame.copy()
                processed_frames[i]['frame'] = i
        
        return processed_frames
    elif strategy == 'interpolate_from_first_valid':
        # Interpolate from first valid frame to a reasonable starting position
        print("  Strategy: Interpolate from first valid frame")
        processed_frames = frames.copy()
        
        if first_valid_idx < len(frames):
            first_valid_frame = frames[first_valid_idx]
            
            # Create a starting position (e.g., slightly offset from first valid)
            for i in range(first_valid_idx):
                processed_frames[i] = first_valid_frame.copy()
                processed_frames[i]['frame'] = i
                
                # Optionally adjust the starting position
                for joint_name, joint_data in processed_frames[i]['joints'].items():
                    if len(joint_data) >= 2:
                        # Move skeleton slightly up and center for a more natural start
                        joint_data[0] = 0.5  # Center horizontally
                        joint_data[1] = 0.3  # Start higher up
        
        return processed_frames
    elif strategy == 'stable_center':
        # Create a stable centered starting position for better animation start
        print("  Strategy: Create stable centered starting position")
        processed_frames = frames.copy()
        
        if first_valid_idx < len(frames):
            first_valid_frame = frames[first_valid_idx]
            
            # Calculate average position from first few valid frames for stability
            valid_positions = []
            for i in range(first_valid_idx, min(first_valid_idx + 5, len(frames))):
                if not invalid_frames[i]:
                    frame_joints = frames[i]['joints']
                    positions = []
                    for joint_name, joint_data in frame_joints.items():
                        if len(joint_data) >= 2 and joint_data[0] != 0.0 and joint_data[1] != 0.0:
                            positions.append((joint_data[0], joint_data[1]))
                    if positions:
                        valid_positions.append(positions)
            
            # Create stable starting position
            for i in range(first_valid_idx):
                processed_frames[i] = first_valid_frame.copy()
                processed_frames[i]['frame'] = i
                
                # Use average position if available, otherwise center
                if valid_positions:
                    # Calculate average position across all valid frames
                    all_x = [pos[0] for positions in valid_positions for pos in positions]
                    all_y = [pos[1] for positions in valid_positions for pos in positions]
                    avg_x = np.mean(all_x) if all_x else 0.5
                    avg_y = np.mean(all_y) if all_y else 0.4
                else:
                    avg_x, avg_y = 0.5, 0.4  # Default centered position
                
                # Apply stable starting position with slight variation for natural look
                for joint_name, joint_data in processed_frames[i]['joints'].items():
                    if len(joint_data) >= 2:
                        # Start with stable center position
                        joint_data[0] = avg_x
                        joint_data[1] = avg_y
                        
                        # Add slight random variation for more natural start
                        joint_data[0] += np.random.uniform(-0.05, 0.05)
                        joint_data[1] += np.random.uniform(-0.05, 0.05)
                        
                        # Clamp to valid range
                        joint_data[0] = max(0.0, min(1.0, joint_data[0]))
                        joint_data[1] = max(0.0, min(1.0, joint_data[1]))
        
        return processed_frames
    
    return frames


def detect_outliers(frames: List[Dict], threshold: float = 0.25) -> List[bool]:
    """Detect frames with drastic jumps in joint positions"""
    if len(frames) < 2:
        return [False] * len(frames)
    
    frame_width, frame_height = calculate_frame_dimensions(frames)
    outlier_frames = [False] * len(frames)
    
    # Get all joint names from first frame
    joint_names = list(frames[0]['joints'].keys())
    
    for joint_name in joint_names:
        # Extract x, y coordinates for this joint across all frames
        joint_positions = []
        for frame in frames:
            joint_data = frame['joints'].get(joint_name, [0, 0, 0])
            if len(joint_data) >= 2:
                joint_positions.append([joint_data[0], joint_data[1]])
            else:
                joint_positions.append([0, 0])
        
        joint_positions = np.array(joint_positions)
        
        # Calculate movement between consecutive frames
        for i in range(1, len(joint_positions)):
            prev_pos = joint_positions[i-1]
            curr_pos = joint_positions[i]
            
            # Calculate movement as percentage of frame dimensions
            x_movement = abs(curr_pos[0] - prev_pos[0]) / frame_width
            y_movement = abs(curr_pos[1] - prev_pos[1]) / frame_height
            
            # Mark as outlier if movement exceeds threshold
            if x_movement > threshold or y_movement > threshold:
                outlier_frames[i] = True
    
    return outlier_frames


def remove_outliers(frames: List[Dict], threshold: float = 0.25) -> List[Dict]:
    """Remove drastic jumps using linear interpolation"""
    if len(frames) < 3:
        return frames
    
    print(f"  Detecting outliers with threshold: {threshold}")
    outlier_frames = detect_outliers(frames, threshold)
    outlier_count = sum(outlier_frames)
    
    if outlier_count == 0:
        print("  No outliers detected")
        return frames
    
    print(f"  Found {outlier_count} outlier frames, interpolating...")
    
    # Get all joint names
    joint_names = list(frames[0]['joints'].keys())
    cleaned_frames = frames.copy()
    
    for joint_name in joint_names:
        # Extract coordinates for this joint
        joint_data = []
        valid_indices = []
        
        for i, frame in enumerate(frames):
            joint_info = frame['joints'].get(joint_name, [0, 0, 0])
            if len(joint_info) >= 3:
                joint_data.append(joint_info)
                if not outlier_frames[i]:
                    valid_indices.append(i)
            else:
                joint_data.append([0, 0, 0])
        
        if len(valid_indices) < 2:
            continue
        
        joint_data = np.array(joint_data)
        valid_indices = np.array(valid_indices)
        
        # Interpolate x, y coordinates for outlier frames
        for coord_idx in [0, 1]:  # x and y coordinates
            valid_coords = joint_data[valid_indices, coord_idx]
            
            if len(valid_coords) > 1:
                # Create interpolation function
                interp_func = interp1d(valid_indices, valid_coords, 
                                     kind='linear', 
                                     bounds_error=False, 
                                     fill_value='extrapolate')
                
                # Interpolate for all frames
                interpolated_coords = interp_func(np.arange(len(frames)))
                
                # Update only the outlier frames
                for i in range(len(frames)):
                    if outlier_frames[i]:
                        cleaned_frames[i]['joints'][joint_name][coord_idx] = float(interpolated_coords[i])
    
    return cleaned_frames


def smooth_skeleton(frames: List[Dict], window_size: int = 5, method: str = 'savgol') -> List[Dict]:
    """Apply smoothing to reduce jitter"""
    if len(frames) < window_size:
        print(f"  Not enough frames for smoothing (need {window_size}, have {len(frames)})")
        return frames
    
    print(f"  Applying {method} smoothing with window size {window_size}")
    
    # Get all joint names
    joint_names = list(frames[0]['joints'].keys())
    smoothed_frames = frames.copy()
    
    for joint_name in joint_names:
        # Extract coordinates for this joint
        joint_data = []
        for frame in frames:
            joint_info = frame['joints'].get(joint_name, [0, 0, 0])
            if len(joint_info) >= 3:
                joint_data.append(joint_info)
            else:
                joint_data.append([0, 0, 0])
        
        joint_data = np.array(joint_data)
        
        # Apply smoothing to x and y coordinates (not visibility)
        for coord_idx in [0, 1]:  # x and y coordinates
            coords = joint_data[:, coord_idx]
            
            if method == 'savgol':
                # Savitzky-Golay filter for more natural smoothing
                if len(coords) >= window_size:
                    smoothed_coords = savgol_filter(coords, 
                                                  min(window_size, len(coords) if len(coords) % 2 == 1 else len(coords) - 1), 
                                                  3)  # polynomial order 3
                else:
                    smoothed_coords = coords
            else:
                # Moving average filter
                if len(coords) >= window_size:
                    smoothed_coords = np.convolve(coords, np.ones(window_size)/window_size, mode='same')
                else:
                    smoothed_coords = coords
            
            # Update the smoothed coordinates
            for i in range(len(frames)):
                smoothed_frames[i]['joints'][joint_name][coord_idx] = float(smoothed_coords[i])
    
    return smoothed_frames


def preprocess_skeleton(input_path: str, threshold: float = 0.25, 
                       window_size: int = 5, method: str = 'savgol',
                       invalid_strategy: str = 'hide') -> bool:
    """Main preprocessing function"""
    print(f"Preprocessing skeleton: {input_path}")
    
    # Load skeleton data
    skeleton_data = load_skeleton(input_path)
    if not skeleton_data:
        return False
    
    frames = skeleton_data['frames']
    if not frames:
        print("[ERROR] No frames found in skeleton data")
        return False
    
    print(f"Processing {len(frames)} frames...")
    
    # Step 0: Handle initial invalid frames
    print("Step 0: Handling initial invalid frames...")
    initial_processed_frames = handle_initial_invalid_frames(frames, invalid_strategy)
    
    # Step 1: Remove outliers
    print("Step 1: Removing outliers...")
    cleaned_frames = remove_outliers(initial_processed_frames, threshold)
    
    # Step 2: Apply smoothing
    print("Step 2: Applying smoothing...")
    smoothed_frames = smooth_skeleton(cleaned_frames, window_size, method)
    
    # Create output data
    output_data = skeleton_data.copy()
    output_data['frames'] = smoothed_frames
    output_data['preprocessing'] = {
        'outlier_threshold': threshold,
        'smoothing_window': window_size,
        'smoothing_method': method,
        'original_frames': len(frames),
        'processed_frames': len(smoothed_frames)
    }
    
    # Save preprocessed data
    input_path_obj = Path(input_path)
    output_path = input_path_obj.parent / "skeleton_preprocessed.json"
    
    return save_skeleton(str(output_path), output_data)


def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(description='Preprocess MediaPipe skeleton data')
    parser.add_argument('input_file', help='Path to skeleton.json file')
    parser.add_argument('--threshold', type=float, default=0.25, 
                       help='Outlier detection threshold (default: 0.25)')
    parser.add_argument('--window', type=int, default=5,
                       help='Smoothing window size (default: 5)')
    parser.add_argument('--method', choices=['savgol', 'moving_avg'], default='savgol',
                       help='Smoothing method (default: savgol)')
    parser.add_argument('--invalid-strategy', choices=['hide', 'extend_first_valid', 'interpolate_from_first_valid', 'stable_center'], 
                       default='stable_center', help='Strategy for handling initial invalid frames (default: stable_center)')
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.input_file):
        print(f"[ERROR] Input file not found: {args.input_file}")
        sys.exit(1)
    
    # Process the skeleton data
    success = preprocess_skeleton(args.input_file, args.threshold, args.window, args.method, args.invalid_strategy)
    
    if success:
        print("[OK] Preprocessing completed successfully!")
        sys.exit(0)
    else:
        print("[ERROR] Preprocessing failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
