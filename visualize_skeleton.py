#!/usr/bin/env python3
"""
Skeleton Visualization Tool

Displays preprocessed skeleton data as a stick figure on a black background.
Can be used for real-time visualization or frame-by-frame export.
"""

import json
import os
import sys
import argparse
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional


class SkeletonVisualizer:
    """Visualizes MediaPipe skeleton data as stick figures"""
    
    def __init__(self, frame_width: int = 1600, frame_height: int = 1200, 
                 enable_dynamic_zoom: bool = True, padding: float = 0.25, 
                 smoothing_alpha: float = 0.3, visibility_threshold: float = 0.5,
                 warmup_frames: int = 10, min_scale: float = 0.3, max_scale: float = 0.5,
                 max_scale_change: float = 0.05, horizontal_stretch: float = 1.0):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.enable_dynamic_zoom = enable_dynamic_zoom
        self.padding = padding  # Normalized padding (0.15 = 15% of frame)
        self.smoothing_alpha = smoothing_alpha  # Temporal smoothing factor
        self.visibility_threshold = visibility_threshold  # Joint visibility threshold
        self.warmup_frames = warmup_frames  # Frames to gradually build up smoothing
        self.min_scale = min_scale  # Minimum scale factor
        self.max_scale = max_scale  # Maximum scale factor
        self.max_scale_change = max_scale_change  # Maximum scale change per frame
        self.horizontal_stretch = horizontal_stretch  # Horizontal stretch multiplier
        
        # Smoothing state for dynamic zoom
        self.smoothed_center_x = None
        self.smoothed_center_y = None
        self.smoothed_scale = None
        self.frame_count = 0  # Track current frame for warmup
        
        # MediaPipe pose connections (indices based on MediaPipe pose landmarks)
        self.connections = [
            # Face outline
            (0, 1), (1, 2), (2, 3), (3, 7),  # left eye
            (0, 4), (4, 5), (5, 6), (6, 8),  # right eye
            (9, 10),  # mouth
            
            # Torso
            (11, 12),  # shoulders
            (11, 23), (12, 24),  # shoulders to hips
            (23, 24),  # hips
            
            # Left arm
            (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (19, 21),
            
            # Right arm  
            (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20), (20, 22),
            
            # Left leg
            (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
            
            # Right leg
            (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
        ]
        
        # Joint names in MediaPipe order
        self.joint_names = [
            "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", 
            "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left", 
            "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
            "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
            "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
            "right_heel", "left_foot_index", "right_foot_index"
        ]
        
        # Colors for different body parts
        self.colors = {
            'face': (255, 255, 255),      # White
            'torso': (0, 255, 255),       # Yellow
            'left_arm': (0, 255, 0),      # Green
            'right_arm': (255, 0, 0),     # Blue
            'left_leg': (255, 0, 255),    # Magenta
            'right_leg': (0, 165, 255),   # Orange
        }
    
    def load_skeleton_data(self, json_path: str) -> Optional[Dict[str, Any]]:
        """Load preprocessed skeleton data from JSON file"""
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            print(f"[OK] Loaded skeleton data: {len(data['frames'])} frames")
            return data
        except Exception as e:
            print(f"[ERROR] Error loading skeleton data: {e}")
            return None
    
    def has_valid_skeleton_data(self, frame_data: Dict) -> bool:
        """Check if frame has valid skeleton data (not all zeros)"""
        joints = frame_data['joints']
        
        for joint_name in self.joint_names:
            if joint_name in joints and len(joints[joint_name]) >= 2:
                x, y = joints[joint_name][0], joints[joint_name][1]
                if x != 0.0 or y != 0.0:
                    return True
        return False
    
    def get_visible_joints(self, frame_data: Dict) -> List[Tuple[float, float]]:
        """Get visible joints with sufficient confidence"""
        joints = frame_data['joints']
        visible_joints = []
        
        for joint_name in self.joint_names:
            if joint_name in joints and len(joints[joint_name]) >= 3:
                x, y, visibility = joints[joint_name][0], joints[joint_name][1], joints[joint_name][2]
                if visibility >= self.visibility_threshold and (x != 0.0 or y != 0.0):
                    visible_joints.append((x, y))
        
        return visible_joints
    
    def calculate_bounding_box(self, visible_joints: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
        """Calculate bounding box for visible joints with padding"""
        if not visible_joints:
            return 0.0, 0.0, 1.0, 1.0  # Default full frame
        
        xs, ys = zip(*visible_joints)
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        # Add padding
        width = max_x - min_x
        height = max_y - min_y
        padding_x = width * self.padding
        padding_y = height * self.padding
        
        return (min_x - padding_x, min_y - padding_y, 
                max_x + padding_x, max_y + padding_y)
    
    def calculate_stable_bounding_box(self, visible_joints: List[Tuple[float, float]], 
                                     frame_idx: int) -> Tuple[float, float, float, float]:
        """Calculate bounding box with stability improvements"""
        if not visible_joints:
            return 0.0, 0.0, 1.0, 1.0
        
        xs, ys = zip(*visible_joints)
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        # Add adaptive padding based on skeleton size
        width = max_x - min_x
        height = max_y - min_y
        avg_size = (width + height) / 2
        
        # Adaptive padding: larger skeletons get less padding
        adaptive_padding = max(0.05, min(0.2, 0.15 - (avg_size - 0.3) * 0.1))
        
        padding_x = width * adaptive_padding
        padding_y = height * adaptive_padding
        
        # Ensure minimum padding
        min_padding = 0.05
        padding_x = max(padding_x, min_padding)
        padding_y = max(padding_y, min_padding)
        
        return (min_x - padding_x, min_y - padding_y, 
                max_x + padding_x, max_y + padding_y)
    
    def initialize_stable_bounds(self, frames: List[Dict], warmup_frames: int = 10) -> Tuple[float, float, float]:
        """Calculate stable initial bounds from first few valid frames"""
        valid_frames = []
        for frame in frames[:warmup_frames]:
            if self.has_valid_skeleton_data(frame):
                visible_joints = self.get_visible_joints(frame)
                if visible_joints:
                    bbox = self.calculate_bounding_box(visible_joints)
                    valid_frames.append(bbox)
        
        if not valid_frames:
            return 0.5, 0.5, 1.0  # Default center and scale
        
        # Calculate average bounds for stability
        avg_min_x = np.mean([bbox[0] for bbox in valid_frames])
        avg_min_y = np.mean([bbox[1] for bbox in valid_frames])
        avg_max_x = np.mean([bbox[2] for bbox in valid_frames])
        avg_max_y = np.mean([bbox[3] for bbox in valid_frames])
        
        center_x = (avg_min_x + avg_max_x) / 2
        center_y = (avg_min_y + avg_max_y) / 2
        
        # Calculate conservative scale
        width = avg_max_x - avg_min_x
        height = avg_max_y - avg_min_y
        scale = min(1.0 / width, 1.0 / height) * 0.8  # Conservative scaling
        
        return center_x, center_y, scale
    
    def calculate_center_and_scale(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float]:
        """Calculate center and scale for dynamic zoom"""
        min_x, min_y, max_x, max_y = bbox
        
        # Calculate center
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        
        # Calculate scale to fit in frame
        bbox_width = max_x - min_x
        bbox_height = max_y - min_y
        
        if bbox_width <= 0 or bbox_height <= 0:
            return center_x, center_y, 1.0
        
        # Proper aspect ratio scaling
        frame_aspect = self.frame_width / self.frame_height
        bbox_aspect = bbox_width / bbox_height

        if bbox_aspect > frame_aspect:
            # Bounding box is wider than frame - scale by width
            scale = 1.0 / bbox_width
        else:
            # Bounding box is taller than frame - scale by height  
            scale = 1.0 / bbox_height
        
        return center_x, center_y, scale
    
    def calculate_stable_scale_factor(self, bbox: Tuple[float, float, float, float]) -> float:
        """Calculate scale factor with stability constraints"""
        min_x, min_y, max_x, max_y = bbox
        bbox_width = max_x - min_x
        bbox_height = max_y - min_y
        
        if bbox_width <= 0 or bbox_height <= 0:
            return 1.0
        
        # Calculate scale to fit with padding
        frame_aspect = self.frame_width / self.frame_height
        bbox_aspect = bbox_width / bbox_height
        
        if bbox_aspect > frame_aspect:
            scale = (1.0 - 2 * self.padding) / bbox_width
        else:
            scale = (1.0 - 2 * self.padding) / bbox_height
        
        # Apply stability constraints
        scale = max(self.min_scale, min(self.max_scale, scale))
        
        # Gradual scaling to prevent jumps
        if self.smoothed_scale is not None:
            scale_diff = scale - self.smoothed_scale
            if abs(scale_diff) > self.max_scale_change:
                scale = self.smoothed_scale + np.sign(scale_diff) * self.max_scale_change
        
        return scale
    
    def apply_gradual_smoothing(self, center_x: float, center_y: float, scale: float, 
                               frame_idx: int) -> Tuple[float, float, float]:
        """Apply gradual smoothing that builds up over warmup period"""
        if frame_idx < self.warmup_frames:
            # During warmup, use more aggressive smoothing
            alpha = min(0.9, 0.3 + (frame_idx / self.warmup_frames) * 0.6)
        else:
            alpha = self.smoothing_alpha
        
        if self.smoothed_center_x is None:
            self.smoothed_center_x = center_x
            self.smoothed_center_y = center_y
            self.smoothed_scale = scale
        else:
            self.smoothed_center_x = alpha * center_x + (1 - alpha) * self.smoothed_center_x
            self.smoothed_center_y = alpha * center_y + (1 - alpha) * self.smoothed_center_y
            self.smoothed_scale = alpha * scale + (1 - alpha) * self.smoothed_scale
        
        return self.smoothed_center_x, self.smoothed_center_y, self.smoothed_scale
    
    def apply_temporal_smoothing(self, center_x: float, center_y: float, scale: float) -> Tuple[float, float, float]:
        """Apply temporal smoothing to center and scale values"""
        if self.smoothed_center_x is None:
            # Initialize with first values
            self.smoothed_center_x = center_x
            self.smoothed_center_y = center_y
            self.smoothed_scale = scale
        else:
            # Apply exponential smoothing
            self.smoothed_center_x = (self.smoothing_alpha * center_x + 
                                    (1 - self.smoothing_alpha) * self.smoothed_center_x)
            self.smoothed_center_y = (self.smoothing_alpha * center_y + 
                                    (1 - self.smoothing_alpha) * self.smoothed_center_y)
            self.smoothed_scale = (self.smoothing_alpha * scale + 
                                 (1 - self.smoothing_alpha) * self.smoothed_scale)
        
        return self.smoothed_center_x, self.smoothed_center_y, self.smoothed_scale
    
    def transform_joints(self, frame_data: Dict) -> Dict[str, List[float]]:
        """Transform joints for dynamic zoom and centering with stability improvements"""
        if not self.enable_dynamic_zoom:
            return frame_data['joints']
        
        # Get visible joints and calculate bounding box
        visible_joints = self.get_visible_joints(frame_data)
        if not visible_joints:
            return frame_data['joints']  # Return original if no visible joints
        
        # Use enhanced bounding box calculation
        bbox = self.calculate_stable_bounding_box(visible_joints, self.frame_count)
        center_x, center_y, scale = self.calculate_center_and_scale(bbox)
        
        # Use stable scale calculation
        stable_scale = self.calculate_stable_scale_factor(bbox)
        
        # Apply gradual smoothing with warmup
        smoothed_center_x, smoothed_center_y, smoothed_scale = self.apply_gradual_smoothing(
            center_x, center_y, stable_scale, self.frame_count)
        
        # Transform all joints
        transformed_joints = {}
        for joint_name, joint_data in frame_data['joints'].items():
            if len(joint_data) >= 3:
                x, y, visibility = joint_data[0], joint_data[1], joint_data[2]
                
                # Apply transformation with stability
                tx = (x - smoothed_center_x) * smoothed_scale + 0.5
                ty = (y - smoothed_center_y) * smoothed_scale + 0.5
                
                # Apply horizontal stretch
                tx = (tx - 0.5) * self.horizontal_stretch + 0.5
                
                # Clamp to valid range
                tx = max(0.0, min(1.0, tx))
                ty = max(0.0, min(1.0, ty))
                
                transformed_joints[joint_name] = [tx, ty, visibility]
            else:
                transformed_joints[joint_name] = joint_data
        
        # Increment frame counter
        self.frame_count += 1
        
        return transformed_joints
    
    def find_first_valid_frame(self, frames: List[Dict]) -> int:
        """Find the first frame with valid skeleton detection"""
        for i, frame_data in enumerate(frames):
            if self.has_valid_skeleton_data(frame_data):
                return i
        return len(frames)  # If no valid frames found
    
    
    def normalize_coordinates(self, x: float, y: float, frame_width: int, frame_height: int) -> Tuple[int, int]:
        """Convert normalized coordinates to pixel coordinates with fixed viewport"""
        # Convert to pixel coordinates directly (no dynamic scaling or offset)
        pixel_x = int(x * frame_width)
        pixel_y = int(y * frame_height)
        return pixel_x, pixel_y
    
    def get_joint_color(self, joint_idx: int) -> Tuple[int, int, int]:
        """Get color for a specific joint based on body part"""
        if joint_idx <= 10:  # Face
            return self.colors['face']
        elif joint_idx in [11, 12, 23, 24]:  # Torso
            return self.colors['torso']
        elif joint_idx in [13, 15, 17, 19, 21]:  # Left arm
            return self.colors['left_arm']
        elif joint_idx in [14, 16, 18, 20, 22]:  # Right arm
            return self.colors['right_arm']
        elif joint_idx in [23, 25, 27, 29, 31]:  # Left leg
            return self.colors['left_leg']
        elif joint_idx in [24, 26, 28, 30, 32]:  # Right leg
            return self.colors['right_leg']
        else:
            return (255, 255, 255)  # Default white
    
    def draw_skeleton_frame(self, frame_data: Dict, frame_width: int, frame_height: int) -> np.ndarray:
        """Draw a single skeleton frame with dynamic zoom and centering"""
        # Create black background
        frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
        
        # Check if frame has valid skeleton data
        if not self.has_valid_skeleton_data(frame_data):
            # Return empty frame for invalid data
            return frame
        
        # Get transformed joints (with dynamic zoom and centering)
        joints = self.transform_joints(frame_data)
        joint_positions = []
        
        # Convert joint names to positions array with dynamic viewport
        for joint_name in self.joint_names:
            if joint_name in joints and len(joints[joint_name]) >= 2:
                x, y = joints[joint_name][0], joints[joint_name][1]
                pixel_x, pixel_y = self.normalize_coordinates(x, y, frame_width, frame_height)
                joint_positions.append((pixel_x, pixel_y))
            else:
                joint_positions.append((0, 0))  # Invalid position
        
        # Draw connections
        for connection in self.connections:
            start_idx, end_idx = connection
            if (start_idx < len(joint_positions) and end_idx < len(joint_positions) and
                joint_positions[start_idx] != (0, 0) and joint_positions[end_idx] != (0, 0)):
                
                start_pos = joint_positions[start_idx]
                end_pos = joint_positions[end_idx]
                
                # Get color based on body part
                color = self.get_joint_color(start_idx)
                
                # Draw line
                cv2.line(frame, start_pos, end_pos, color, 2)
        
        # Draw joints as circles
        for i, (x, y) in enumerate(joint_positions):
            if (x, y) != (0, 0):
                color = self.get_joint_color(i)
                cv2.circle(frame, (x, y), 3, color, -1)
        
        return frame
    
    def create_skeleton_video(self, skeleton_data: Dict[str, Any], output_path: str, 
                            fps: float = 30.0, overlay_video: str = None) -> bool:
        """Create a video from skeleton frames, optionally overlaying on existing video"""
        try:
            frames = skeleton_data['frames']
            if not frames:
                print("[ERROR] No frames found in skeleton data")
                return False
            
            # Find first valid frame to start the video
            first_valid_frame = self.find_first_valid_frame(frames)
            if first_valid_frame >= len(frames):
                print("[ERROR] No valid skeleton frames found")
                return False
            
            # Use only frames from first valid frame onwards
            valid_frames = frames[first_valid_frame:]
            
            # Calculate warmup period for bounds calculation
            warmup_frames = min(self.warmup_frames, len(valid_frames))
            display_frames = valid_frames[warmup_frames:] if warmup_frames < len(valid_frames) else valid_frames
            
            print(f"Starting video at frame {first_valid_frame} (first valid skeleton detection)")
            print(f"Using {warmup_frames} frames for warmup (not included in video)")
            print(f"Video will contain {len(display_frames)} frames")
            
            # Initialize stable bounds using warmup frames for better starting position
            if self.enable_dynamic_zoom and len(valid_frames) > 0:
                # Use warmup frames for bounds calculation
                warmup_data = valid_frames[:warmup_frames] if warmup_frames > 0 else valid_frames
                init_center_x, init_center_y, init_scale = self.initialize_stable_bounds(warmup_data)
                self.smoothed_center_x = init_center_x
                self.smoothed_center_y = init_center_y
                self.smoothed_scale = init_scale
                print(f"Initialized stable bounds: center=({init_center_x:.3f}, {init_center_y:.3f}), scale={init_scale:.3f}")
            
            # Reset frame counter for this video (start from warmup_frames to account for skipped frames)
            self.frame_count = warmup_frames
            
            # Use original FPS if available
            if 'fps' in skeleton_data:
                fps = skeleton_data['fps']
            
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (self.frame_width, self.frame_height))
            
            if overlay_video and os.path.exists(overlay_video):
                print(f"Creating skeleton overlay video: {len(display_frames)} frames at {fps} FPS")
                print(f"Overlaying on: {overlay_video}")
                
                # Open the overlay video
                cap = cv2.VideoCapture(overlay_video)
                overlay_fps = cap.get(cv2.CAP_PROP_FPS)
                overlay_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                # Calculate frame ratio for synchronization
                # Account for the fact that skeleton video starts at first_valid_frame + warmup_frames
                frame_ratio = overlay_frame_count / len(frames)
                
                for i, frame_data in enumerate(display_frames):
                    # Calculate corresponding frame in overlay video
                    # Add first_valid_frame + warmup_frames offset to align with skeleton start
                    skeleton_frame_idx = first_valid_frame + warmup_frames + i
                    overlay_frame_idx = int(skeleton_frame_idx * frame_ratio)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, overlay_frame_idx)
                    
                    # Read overlay frame
                    ret, overlay_frame = cap.read()
                    if not ret:
                        # If we can't read the overlay frame, use black background
                        overlay_frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
                    else:
                        # Resize overlay frame to match skeleton frame size
                        overlay_frame = cv2.resize(overlay_frame, (self.frame_width, self.frame_height))
                    
                    # Draw skeleton on overlay frame
                    skeleton_frame = self.draw_skeleton_frame(frame_data, self.frame_width, self.frame_height)
                    
                    # Blend skeleton with overlay (skeleton on top)
                    # Use alpha blending for better visibility
                    alpha = 0.8  # Skeleton opacity
                    composite_frame = cv2.addWeighted(overlay_frame, 1-alpha, skeleton_frame, alpha, 0)
                    
                    out.write(composite_frame)
                    
                    if i % 10 == 0:
                        print(f"  Processed frame {i+1}/{len(display_frames)}")
                
                cap.release()
            else:
                print(f"Creating skeleton video: {len(display_frames)} frames at {fps} FPS")
                
                for i, frame_data in enumerate(display_frames):
                    skeleton_frame = self.draw_skeleton_frame(frame_data, self.frame_width, self.frame_height)
                    out.write(skeleton_frame)
                    
                    if i % 10 == 0:
                        print(f"  Processed frame {i+1}/{len(display_frames)}")
            
            out.release()
            print(f"[OK] Skeleton video saved: {output_path}")
            return True
            
        except Exception as e:
            print(f"[ERROR] Error creating skeleton video: {e}")
            return False
    
    def create_skeleton_frames(self, skeleton_data: Dict[str, Any], output_dir: str) -> bool:
        """Create individual skeleton frame images"""
        try:
            frames = skeleton_data['frames']
            if not frames:
                print("[ERROR] No frames found in skeleton data")
                return False
            
            os.makedirs(output_dir, exist_ok=True)
            
            print(f"Creating skeleton frames: {len(frames)} frames")
            
            for i, frame_data in enumerate(frames):
                skeleton_frame = self.draw_skeleton_frame(frame_data, self.frame_width, self.frame_height)
                
                frame_filename = f"skeleton_frame_{i:04d}.png"
                frame_path = os.path.join(output_dir, frame_filename)
                cv2.imwrite(frame_path, skeleton_frame)
                
                if i % 10 == 0:
                    print(f"  Processed frame {i+1}/{len(frames)}")
            
            print(f"[OK] Skeleton frames saved to: {output_dir}")
            return True
            
        except Exception as e:
            print(f"[ERROR] Error creating skeleton frames: {e}")
            return False
    
    def show_skeleton_animation(self, skeleton_data: Dict[str, Any], delay: int = 100) -> None:
        """Display skeleton animation in a window"""
        frames = skeleton_data['frames']
        if not frames:
            print("✗ No frames found in skeleton data")
            return
        
        # Find first valid frame to start animation
        first_valid_frame = self.find_first_valid_frame(frames)
        if first_valid_frame >= len(frames):
            print("✗ No valid skeleton frames found")
            return
        
        # Use only frames from first valid frame onwards
        valid_frames = frames[first_valid_frame:]
        
        # Calculate warmup period for bounds calculation
        warmup_frames = min(self.warmup_frames, len(valid_frames))
        display_frames = valid_frames[warmup_frames:] if warmup_frames < len(valid_frames) else valid_frames
        
        print(f"Displaying skeleton animation: {len(display_frames)} frames (starting from frame {first_valid_frame + warmup_frames})")
        print(f"Using {warmup_frames} frames for warmup (not displayed)")
        print("Press 'q' to quit, 'space' to pause/resume")
        
        # Initialize stable bounds using warmup frames for better starting position
        if self.enable_dynamic_zoom and len(valid_frames) > 0:
            # Use warmup frames for bounds calculation
            warmup_data = valid_frames[:warmup_frames] if warmup_frames > 0 else valid_frames
            init_center_x, init_center_y, init_scale = self.initialize_stable_bounds(warmup_data)
            self.smoothed_center_x = init_center_x
            self.smoothed_center_y = init_center_y
            self.smoothed_scale = init_scale
            print(f"Initialized stable bounds: center=({init_center_x:.3f}, {init_center_y:.3f}), scale={init_scale:.3f}")
        
        # Reset frame counter for this animation (start from warmup_frames to account for skipped frames)
        self.frame_count = warmup_frames
        
        paused = False
        frame_idx = 0
        
        while True:
            if not paused:
                frame_data = display_frames[frame_idx]
                skeleton_frame = self.draw_skeleton_frame(frame_data, self.frame_width, self.frame_height)
                
                # Add frame info
                actual_frame_num = first_valid_frame + warmup_frames + frame_idx + 1
                info_text = f"Frame: {actual_frame_num}/{len(frames)} (Display: {frame_idx+1}/{len(display_frames)})"
                cv2.putText(skeleton_frame, info_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow('Skeleton Animation', skeleton_frame)
                
                frame_idx = (frame_idx + 1) % len(display_frames)
            
            key = cv2.waitKey(delay) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                paused = not paused
        
        cv2.destroyAllWindows()


def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(description='Visualize preprocessed skeleton data')
    parser.add_argument('input_file', help='Path to skeleton_preprocessed.json file')
    parser.add_argument('--output', '-o', help='Output video file path')
    parser.add_argument('--overlay', help='Video file to overlay skeleton on top of')
    parser.add_argument('--frames', '-f', help='Output directory for individual frames')
    parser.add_argument('--show', '-s', action='store_true', help='Show animation in window')
    parser.add_argument('--width', type=int, default=1600, help='Frame width (default: 1600)')
    parser.add_argument('--height', type=int, default=1200, help='Frame height (default: 1200)')
    parser.add_argument('--delay', type=int, default=100, help='Animation delay in ms (default: 100)')
    
    # Dynamic zoom options
    parser.add_argument('--no-dynamic-zoom', action='store_true', 
                       help='Disable dynamic zoom and centering')
    parser.add_argument('--padding', type=float, default=0.25, 
                       help='Padding around skeleton as fraction of frame (default: 0.25)')
    parser.add_argument('--smoothing', type=float, default=0.3, 
                       help='Temporal smoothing factor (0.0-1.0, default: 0.3)')
    parser.add_argument('--visibility-threshold', type=float, default=0.5, 
                       help='Minimum joint visibility for bounding box calculation (default: 0.5)')
    parser.add_argument('--warmup-frames', type=int, default=10,
                       help='Number of frames for gradual smoothing warmup (default: 10)')
    parser.add_argument('--min-scale', type=float, default=0.3,
                       help='Minimum scale factor (default: 0.3)')
    parser.add_argument('--max-scale', type=float, default=0.5,
                       help='Maximum scale factor (default: 0.5)')
    parser.add_argument('--max-scale-change', type=float, default=0.05,
                       help='Maximum scale change per frame (default: 0.05)')
    parser.add_argument('--horizontal-stretch', type=float, default=1.0,
                       help='Horizontal stretch multiplier (default: 1.0)')
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.input_file):
        print(f"[ERROR] Input file not found: {args.input_file}")
        sys.exit(1)
    
    # Create visualizer with dynamic zoom options
    visualizer = SkeletonVisualizer(
        frame_width=args.width, 
        frame_height=args.height,
        enable_dynamic_zoom=not args.no_dynamic_zoom,
        padding=args.padding,
        smoothing_alpha=args.smoothing,
        visibility_threshold=args.visibility_threshold,
        warmup_frames=args.warmup_frames,
        min_scale=args.min_scale,
        max_scale=args.max_scale,
        max_scale_change=args.max_scale_change,
        horizontal_stretch=args.horizontal_stretch
    )
    
    # Load skeleton data
    skeleton_data = visualizer.load_skeleton_data(args.input_file)
    if not skeleton_data:
        sys.exit(1)
    
    success = True
    
    # Show animation if requested
    if args.show:
        visualizer.show_skeleton_animation(skeleton_data, args.delay)
    
    # Create video if output specified
    if args.output:
        success &= visualizer.create_skeleton_video(skeleton_data, args.output, overlay_video=args.overlay)
    
    # Create individual frames if directory specified
    if args.frames:
        success &= visualizer.create_skeleton_frames(skeleton_data, args.frames)
    
    # If no specific output requested, show animation by default
    if not args.output and not args.frames and not args.show:
        visualizer.show_skeleton_animation(skeleton_data, args.delay)
    
    if success:
        print("[OK] Visualization completed successfully!")
        sys.exit(0)
    else:
        print("[ERROR] Visualization failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
