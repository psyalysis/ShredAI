#!/usr/bin/env python3
"""
Skateboarding Trick Labeling Tool

A tool for manually labeling skateboarding tricks in videos by pressing keys while watching.
Saves metadata immediately and exports clips using ffmpeg on quit.
"""

import cv2
import json
import os
import subprocess
import sys
import mediapipe as mp
import numpy as np
from pathlib import Path
import tkinter as tk
from tkinter import simpledialog, filedialog


class TrickLabeler:
    """Interactive tool for labeling skateboarding tricks in videos."""
    
    def __init__(self, video_path):
        """Initialize the trick labeler with video path."""
        self.video_path = video_path
        self.cap = None
        self.clips_dir = "clips"
        self.rigged_dir = "rigged"
        
        # Video properties
        self.current_frame = 0
        self.total_frames = 0
        self.fps = 0
        self.current_time = 0.0
        
        # Clip marking
        self.start_time = None
        self.end_time = None
        self.clip_counter = 1
        
        # Skeleton display
        self.skeleton_cap = None
        self.current_skeleton_video = None
        self.skeleton_frame = None
        self.sidebar_width = 400
        self.skeleton_frame_counter = 0
        self.skeleton_playback_speed = 0.5
        self.current_skeleton_frame = None
        
        # Tracking
        self.tracking_history = []
        self.max_tracking_history = 5
        self.smoothed_head_pos = None
        
        # UI controls
        self.hotbar_height = 60
        self.key_states = {
            'c': False,  # Jump back 300 frames
            'v': False,  # Previous frame
            'b': False,  # Mark clip
            'n': False,  # Next frame
            'm': False,  # Jump forward 300 frames
            'f': False,  # Select input video
            'x': False   # Quit application
        }
        self.key_reset_counter = 0
        
        # Initialize MediaPipe pose detection
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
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
        
        # Create output directories
        Path(self.clips_dir).mkdir(exist_ok=True)
    
    def load_skeleton_video(self, skeleton_video_path):
        """Load skeleton video for display in sidebar."""
        try:
            if self.skeleton_cap:
                self.skeleton_cap.release()
            
            self.skeleton_cap = cv2.VideoCapture(skeleton_video_path)
            if self.skeleton_cap.isOpened():
                self.current_skeleton_video = skeleton_video_path
                self.skeleton_frame_counter = 0
                self.current_skeleton_frame = None
                print(f"Loaded skeleton video: {skeleton_video_path}")
                return True
            else:
                print(f"Failed to load skeleton video: {skeleton_video_path}")
                return False
        except Exception as e:
            print(f"Error loading skeleton video: {e}")
            return False
    
    
    def get_skeleton_frame(self):
        """Get current skeleton frame for display with tracking."""
        if not self.skeleton_cap or not self.skeleton_cap.isOpened():
            return None
        
        # Get skeleton replay speed multiplier from settings
        try:
            from settings_loader import get_setting
            speed_multiplier = get_setting('skeleton_visualizer.animation.replay_speed_multiplier', 1.0)
        except ImportError:
            speed_multiplier = 1.0
        
        # Calculate effective frame skip based on speed multiplier
        effective_skip = max(1, int(1.0 / speed_multiplier)) if speed_multiplier > 0 else 1
        
        # Advance skeleton video frame
        if self.skeleton_frame_counter % (self.skeleton_playback_speed * effective_skip) == 0:
            ret, frame = self.skeleton_cap.read()
            if ret:
                self.current_skeleton_frame = frame
            else:
                # Loop video from beginning
                self.skeleton_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.skeleton_cap.read()
                if ret:
                    self.current_skeleton_frame = frame
                else:
                    return None
        
        self.skeleton_frame_counter += 1
        
        # Process and return frame
        if hasattr(self, 'current_skeleton_frame') and self.current_skeleton_frame is not None:
            # Use the full skeleton frame without forced aspect ratio
            # Let the _fit_skeleton_to_sidebar method handle proper scaling
            return self.current_skeleton_frame
        
        return None
    
    
    def track_and_center_skeleton(self, frame, target_height=None):
        """Track skeleton and center it in the sidebar frame."""
        frame_height, frame_width = frame.shape[:2]
        
        if target_height is None:
            target_height = int(self.sidebar_width * 9 / 16)
        
        skeleton_bbox = self.find_skeleton_bounding_box(frame)
        if skeleton_bbox is None:
            return cv2.resize(frame, (self.sidebar_width, target_height))
        
        bbox_x, bbox_y, bbox_w, bbox_h = skeleton_bbox
        skeleton_center = (bbox_x + bbox_w // 2, bbox_y + bbox_h // 2)
        
        # Update tracking history and calculate smoothed position
        self._update_tracking_history(skeleton_center)
        track_x, track_y = self._get_smoothed_position(skeleton_center)
        
        # Calculate centering offset
        target_center = (self.sidebar_width // 2, target_height // 2)
        offset_x = target_center[0] - track_x
        offset_y = target_center[1] - track_y
        
        # Calculate and apply scaling
        scale_factor = self.calculate_adaptive_scale_factor(
            frame, bbox_x, bbox_y, bbox_w, bbox_h, self.sidebar_width, target_height)
        
        if scale_factor != 1.0:
            return self._apply_scaled_centering(frame, scale_factor, offset_x, offset_y, target_height)
        else:
            return self._apply_simple_centering(frame, offset_x, offset_y, target_height)
    
    def _update_tracking_history(self, skeleton_center):
        """Update tracking history for smoothing."""
        self.tracking_history.append(skeleton_center)
        if len(self.tracking_history) > 3:
            self.tracking_history.pop(0)
    
    def _get_smoothed_position(self, skeleton_center):
        """Get smoothed position from tracking history."""
        if len(self.tracking_history) >= 2:
            weights = np.linspace(0.5, 1.0, len(self.tracking_history))
            weights = weights / np.sum(weights)
            smoothed_x = int(np.average([pos[0] for pos in self.tracking_history], weights=weights))
            smoothed_y = int(np.average([pos[1] for pos in self.tracking_history], weights=weights))
            self.smoothed_head_pos = (smoothed_x, smoothed_y)
        else:
            self.smoothed_head_pos = skeleton_center
        
        return self.smoothed_head_pos
    
    def _apply_scaled_centering(self, frame, scale_factor, offset_x, offset_y, target_height):
        """Apply scaling and centering to frame."""
        frame_height, frame_width = frame.shape[:2]
        new_width = int(frame_width * scale_factor)
        new_height = int(frame_height * scale_factor)
        scaled_frame = cv2.resize(frame, (new_width, new_height))
        
        # Adjust offset for scaled frame
        track_x_scaled = int(self.smoothed_head_pos[0] * scale_factor)
        track_y_scaled = int(self.smoothed_head_pos[1] * scale_factor)
        offset_x = (self.sidebar_width // 2) - track_x_scaled
        offset_y = (target_height // 2) - track_y_scaled
        
        return self._copy_frame_region(scaled_frame, offset_x, offset_y, target_height)
    
    def _apply_simple_centering(self, frame, offset_x, offset_y, target_height):
        """Apply simple centering without scaling."""
        return self._copy_frame_region(frame, offset_x, offset_y, target_height)
    
    def _copy_frame_region(self, source_frame, offset_x, offset_y, target_height):
        """Copy a region of source frame to result frame with centering."""
        result_frame = np.zeros((target_height, self.sidebar_width, 3), dtype=np.uint8)
        source_height, source_width = source_frame.shape[:2]
        
        # Calculate source and destination regions
        src_x1 = max(0, -offset_x)
        src_y1 = max(0, -offset_y)
        src_x2 = min(source_width, self.sidebar_width - offset_x)
        src_y2 = min(source_height, target_height - offset_y)
        
        dst_x1 = max(0, offset_x)
        dst_y1 = max(0, offset_y)
        dst_x2 = min(self.sidebar_width, offset_x + source_width)
        dst_y2 = min(target_height, offset_y + source_height)
        
        # Copy region if valid
        if (src_x2 > src_x1 and src_y2 > src_y1 and 
            dst_x2 > dst_x1 and dst_y2 > dst_y1):
            result_frame[dst_y1:dst_y2, dst_x1:dst_x2] = source_frame[src_y1:src_y2, src_x1:src_x2]
        
        return result_frame
    
    def find_skeleton_bounding_box(self, frame):
        """Find bounding box of skeleton in the frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Add padding
            padding = 10
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(frame.shape[1] - x, w + 2 * padding)
            h = min(frame.shape[0] - y, h + 2 * padding)
            
            return (x, y, w, h)
        
        # Fallback: find non-black pixels
        non_zero = cv2.findNonZero(gray)
        if non_zero is not None:
            return cv2.boundingRect(non_zero)
        
        return None
    
    
    def calculate_adaptive_scale_factor(self, frame, bbox_x, bbox_y, bbox_w, bbox_h, target_w, target_h):
        """Calculate scale factor to fit skeleton with padding."""
        skeleton_extent = self.find_skeleton_extent(frame)
        if skeleton_extent is None:
            return self.calculate_scale_factor(bbox_w, bbox_h, target_w, target_h)
        
        min_x, min_y, max_x, max_y = skeleton_extent
        actual_width = max_x - min_x
        actual_height = max_y - min_y
        
        # Add padding
        padding_pixels = 10
        padded_width = actual_width + (2 * padding_pixels)
        padded_height = actual_height + (2 * padding_pixels)
        
        # Calculate scale factors
        scale_w = target_w / padded_width if padded_width > 0 else 1.0
        scale_h = target_h / padded_height if padded_height > 0 else 1.0
        scale_factor = min(scale_w, scale_h)
        
        # Apply bounds and multiplier
        scale_factor = max(0.3, min(4.0, scale_factor))
        scale_factor *= 1
        
        return scale_factor
    
    def find_skeleton_extent(self, frame):
        """Find the actual extent of skeleton pixels in all directions."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        
        # Clean up skeleton
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        non_zero = cv2.findNonZero(binary)
        if non_zero is None:
            return None
        
        points = non_zero.reshape(-1, 2)
        if len(points) == 0:
            return None
        
        # Find extent
        min_x, min_y = np.min(points, axis=0)
        max_x, max_y = np.max(points, axis=0)
        
        # Add margin
        margin = 5
        min_x = max(0, min_x - margin)
        min_y = max(0, min_y - margin)
        max_x = min(frame.shape[1], max_x + margin)
        max_y = min(frame.shape[0], max_y + margin)
        
        return (min_x, min_y, max_x, max_y)
    
    def calculate_scale_factor(self, bbox_w, bbox_h, target_w, target_h):
        """Calculate scale factor to fit skeleton in sidebar (fallback method)."""
        scale_w = target_w / bbox_w if bbox_w > 0 else 1.0
        scale_h = target_h / bbox_h if bbox_h > 0 else 1.0
        scale_factor = min(scale_w, scale_h)
        
        # Apply conservative bounds
        scale_factor = max(0.3, min(1.5, scale_factor))
        
        # No scaling for small differences
        if 0.8 <= scale_factor <= 1.2:
            scale_factor = 1.0
        
        return scale_factor
    
    def create_hotbar(self, main_frame_width):
        """Create the hotbar with control keys visualization."""
        hotbar_width = min(400, main_frame_width - 20)
        hotbar = np.zeros((self.hotbar_height, hotbar_width, 3), dtype=np.uint8)
        
        keys = [
            ('c', '<<', '-5'),
            ('v', '<', 'Previous frame'),
            ('b', 'Clip', 'Mark clip'),
            ('n', '>', 'Next frame'),
            ('m', '>>', '+5'),
            ('f', 'File', 'Select video'),
            ('x', 'Exit', 'Quit')
        ]
        
        button_size = min(60, hotbar_width // len(keys) - 10)
        button_y = (self.hotbar_height - button_size) // 2
        total_width = len(keys) * button_size + (len(keys) - 1) * 5
        start_x = (hotbar_width - total_width) // 2
        
        for i, (key, symbol, desc) in enumerate(keys):
            button_x = start_x + i * (button_size + 5)
            button_x2 = button_x + button_size
            button_y2 = button_y + button_size
            
            # Choose colors based on key state
            if self.key_states[key]:
                color = (0, 200, 0)
                border_color = (0, 255, 0)
            else:
                color = (50, 50, 50)
                border_color = (100, 100, 100)
            
            # Draw button
            cv2.rectangle(hotbar, (button_x, button_y), (button_x2, button_y2), color, -1)
            cv2.rectangle(hotbar, (button_x, button_y), (button_x2, button_y2), border_color, 2)
            
            # Add 3D effect
            cv2.line(hotbar, (button_x, button_y), (button_x2, button_y), (255, 255, 255), 1)
            cv2.line(hotbar, (button_x, button_y), (button_x, button_y2), (255, 255, 255), 1)
            cv2.line(hotbar, (button_x2, button_y), (button_x2, button_y2), (0, 0, 0), 1)
            cv2.line(hotbar, (button_x, button_y2), (button_x2, button_y2), (0, 0, 0), 1)
            
            # Draw symbol and key text
            self._draw_button_text(hotbar, button_x, button_y, button_size, symbol, key.upper())
        
        return hotbar
    
    def _draw_button_text(self, hotbar, button_x, button_y, button_size, symbol, key_text):
        """Draw symbol and key text on button."""
        # Draw symbol
        symbol_size = cv2.getTextSize(symbol, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        symbol_x = button_x + (button_size - symbol_size[0]) // 2
        symbol_y = button_y + button_size // 2 + 2
        cv2.putText(hotbar, symbol, (symbol_x, symbol_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw key letter
        key_size = cv2.getTextSize(key_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
        key_x = button_x + (button_size - key_size[0]) // 2
        key_y = button_y + button_size - 8
        cv2.putText(hotbar, key_text, (key_x, key_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    def add_hotbar_overlay(self, main_frame):
        """Add hotbar as a semi-transparent overlay on the main frame."""
        result_frame = main_frame.copy()
        
        # Check if hotbar is enabled in settings
        try:
            from settings_loader import get_setting
            hotbar_enabled = get_setting('label_tricks.ui.hotbar.enabled', True)
        except ImportError:
            hotbar_enabled = True  # Default to enabled if settings not available
        
        if not hotbar_enabled:
            return result_frame
        
        frame_height, frame_width = main_frame.shape[:2]
        
        # Position hotbar at bottom
        hotbar_y = frame_height - self.hotbar_height - 10
        hotbar_x = 10
        
        hotbar = self.create_hotbar(frame_width)
        
        # Place hotbar on overlay
        if hotbar_y >= 0 and hotbar_y + self.hotbar_height <= frame_height:
            overlay = result_frame.copy()
            overlay[hotbar_y:hotbar_y + self.hotbar_height, hotbar_x:hotbar_x + hotbar.shape[1]] = hotbar
            result_frame = cv2.addWeighted(result_frame, 0.2, overlay, 0.8, 0)
        
        return result_frame
    
    def set_key_pressed(self, key, pressed=True):
        """Set key state for visualization."""
        if key in self.key_states:
            self.key_states[key] = pressed
    
    def reset_all_keys(self):
        """Reset all key states to unpressed."""
        for key in self.key_states:
            self.key_states[key] = False
    
    def create_sidebar_layout(self, main_frame):
        """Create the combined layout with skeleton sidebar and main video."""
        skeleton_frame = self.get_skeleton_frame()
        sidebar_height = main_frame.shape[0]
        sidebar = np.zeros((sidebar_height, self.sidebar_width, 3), dtype=np.uint8)
        
        if skeleton_frame is not None:
            sidebar = self._fit_skeleton_to_sidebar(skeleton_frame, sidebar_height)
            cv2.putText(sidebar, "Skeleton", (10, 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        main_with_hotbar = self.add_hotbar_overlay(main_frame)
        return np.hstack([sidebar, main_with_hotbar])
    
    def _fit_skeleton_to_sidebar(self, skeleton_frame, sidebar_height):
        """Fit skeleton frame to sidebar dimensions with proper aspect ratio handling."""
        if skeleton_frame is None:
            return np.zeros((sidebar_height, self.sidebar_width, 3), dtype=np.uint8)
            
        skeleton_height, skeleton_width = skeleton_frame.shape[:2]
        
        if skeleton_height == sidebar_height and skeleton_width == self.sidebar_width:
            return skeleton_frame
        
        # Calculate scale factors for both dimensions
        scale_x = self.sidebar_width / skeleton_width
        scale_y = sidebar_height / skeleton_height
        
        # Use the smaller scale to ensure the entire skeleton fits
        scale_factor = min(scale_x, scale_y)
        
        # Calculate new dimensions
        new_width = int(skeleton_width * scale_factor)
        new_height = int(skeleton_height * scale_factor)
        
        # Resize the skeleton frame
        skeleton_resized = cv2.resize(skeleton_frame, (new_width, new_height))
        
        # Create sidebar with black background
        sidebar = np.zeros((sidebar_height, self.sidebar_width, 3), dtype=np.uint8)
        
        # Center the resized skeleton in the sidebar
        start_x = (self.sidebar_width - new_width) // 2
        start_y = (sidebar_height - new_height) // 2
        
        # Ensure we don't go out of bounds
        start_x = max(0, start_x)
        start_y = max(0, start_y)
        end_x = min(self.sidebar_width, start_x + new_width)
        end_y = min(sidebar_height, start_y + new_height)
        
        # Copy the resized skeleton to the sidebar
        if end_x > start_x and end_y > start_y:
            sidebar[start_y:end_y, start_x:end_x] = skeleton_resized[:end_y-start_y, :end_x-start_x]
        
        return sidebar
        
    
    def open_video(self):
        """Open video file and get properties."""
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            print(f"Error: Could not open video file {self.video_path}")
            return False
        
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.current_frame = 0
        
        print(f"Video loaded: {self.total_frames} frames at {self.fps:.2f} FPS")
        self._print_controls()
        return True
    
    def _print_controls(self):
        """Print control instructions."""
        print("\nControls:")
        print("Spacebar: Play/Pause")
        print("C: Jump back 300 frames")
        print("M: Jump forward 300 frames")
        print("V: Previous frame")
        print("N: Next frame")
        print("B: Mark clip (1 second before and after current frame)")
        print("Q: Quit and export clips")
        print("\nPress any key to start...")
    
    def get_current_time(self):
        """Get current time in seconds."""
        return self.current_frame / self.fps if self.fps > 0 else 0
    
    def jump_to_time(self, target_time):
        """Jump to specific time in video."""
        target_frame = int(target_time * self.fps)
        target_frame = max(0, min(target_frame, self.total_frames - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        self.current_frame = target_frame
        self.current_time = self.get_current_time()
    
    def jump_seconds(self, seconds):
        """Jump forward or backward by specified seconds."""
        new_time = self.current_time + seconds
        new_time = max(0, min(new_time, (self.total_frames - 1) / self.fps))
        self.jump_to_time(new_time)

    def jump_frames(self, frames):
        """Jump forward or backward by specified number of frames."""
        target_frame = self.current_frame + frames
        target_frame = max(0, min(target_frame, self.total_frames - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        self.current_frame = target_frame
        self.current_time = self.get_current_time()
    
    def jump_seconds(self, seconds):
        """Jump forward or backward by specified number of seconds."""
        if self.fps > 0:
            frames = int(seconds * self.fps)
            self.jump_frames(frames)
        else:
            print("Warning: Cannot jump by time - FPS not available")
    
    def get_trick_name(self):
        """Get trick name from user input."""
        import tkinter as tk
        from tkinter import simpledialog
        import re
        
        root = tk.Tk()
        root.withdraw()
        
        trick_name = simpledialog.askstring(
            "Trick Name", 
            f"Enter trick name for clip {self.clip_counter}:\n(Time: {self.start_time:.2f}s - {self.end_time:.2f}s)",
            initialvalue="Trick"
        )
        
        root.destroy()
        
        if trick_name is None or trick_name.strip() == "":
            return None
        
        # Clean filename
        clean_name = re.sub(r'[<>:"/\\|?*]', '_', trick_name.strip())
        return clean_name
    
    def mark_clip(self): 
        """Mark clip from -1 second to +1 second from current frame."""
        start_time = max(0, self.current_time - 1.0)
        end_time = min((self.total_frames - 2) / self.fps, self.current_time + 1.5)
        
        self.start_time = round(start_time, 2)
        self.end_time = round(end_time, 2)
        
        trick_name = self.get_trick_name()
        if trick_name is None:
            return
        
        clip_filename = f"{trick_name}_{self.clip_counter:03d}.mp4"
        clip_entry = {
            "start": self.start_time,
            "end": self.end_time,
            "file": clip_filename,
            "trick_name": trick_name
        }
        
        print(f"✓ Clip marked: {self.start_time:.2f}s - {self.end_time:.2f}s")
        print(f"Clip {self.clip_counter} saved: {self.start_time:.2f}s - {self.end_time:.2f}s -> {clip_filename}")
        
        self.export_single_clip(clip_entry)
        
        # Reset for next clip
        self.start_time = None
        self.end_time = None
        self.clip_counter += 1
    
    
    def export_single_clip(self, clip_entry):
        """Export a single clip using ffmpeg and immediately skeletonize it."""
        start_time = clip_entry["start"]
        end_time = clip_entry["end"]
        filename = clip_entry["file"]
        output_path = os.path.join(self.clips_dir, filename)
        
        start_buffer = max(0, start_time - 0.1)
        cmd = [
            "ffmpeg", "-i", self.video_path,
            "-ss", str(start_buffer), "-to", str(end_time),
            "-c:v", "libx264", "-c:a", "aac",
            "-avoid_negative_ts", "make_zero", "-y", output_path
        ]
        
        print(f"Exporting clip: {filename}")
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✓ {filename} exported successfully")
                self.skeletonize_single_clip(output_path, filename)
            else:
                print(f"✗ Error exporting {filename}: {result.stderr}")
        except FileNotFoundError:
            print("Error: ffmpeg not found. Please install ffmpeg and ensure it's in your PATH.")
    
    def skeletonize_single_clip(self, clip_path, clip_filename):
        """Process a single clip and extract skeleton data immediately."""
        try:
            skeleton_data = self.process_clip_skeleton(clip_path)
            
            if skeleton_data:
                clip_name = os.path.splitext(clip_filename)[0]
                clip_output_folder = os.path.join(self.rigged_dir, clip_name)
                os.makedirs(clip_output_folder, exist_ok=True)
                
                # Save skeleton data
                skeleton_file = os.path.join(clip_output_folder, "skeleton.json")
                with open(skeleton_file, 'w') as f:
                    json.dump(skeleton_data, f, indent=2)
                
                print(f"✓ Skeleton data saved: {skeleton_file}")
                
                # Preprocess and visualize
                self._preprocess_and_visualize_skeleton(skeleton_file, clip_output_folder)
            else:
                print(f"✗ Failed to process skeleton for: {clip_filename}")
                
        except Exception as e:
            print(f"✗ Error processing skeleton for {clip_filename}: {str(e)}")
    
    def _preprocess_and_visualize_skeleton(self, skeleton_file, clip_output_folder):
        """Preprocess skeleton data and create visualization."""
        try:
            result = subprocess.run([
                sys.executable, 'preprocess_skeleton.py', skeleton_file,
                '--invalid-strategy', 'stable_center'
            ], capture_output=True, text=True, cwd=os.getcwd())
            
            if result.returncode == 0:
                print("✓ Skeleton data preprocessed successfully")
                self._create_skeleton_visualization(clip_output_folder)
            else:
                print(f"⚠ Warning: Skeleton preprocessing failed: {result.stderr}")
        except Exception as e:
            print(f"⚠ Warning: Could not preprocess skeleton: {str(e)}")
    
    def _create_skeleton_visualization(self, clip_output_folder):
        """Create skeleton visualization video."""
        preprocessed_file = os.path.join(clip_output_folder, "skeleton_preprocessed.json")
        if os.path.exists(preprocessed_file):
            skeleton_video = os.path.join(clip_output_folder, "skeleton_animation.mp4")
            
            # Get skeleton visualizer settings
            try:
                from settings_loader import get_setting
                width = get_setting('skeleton_visualizer.frame_dimensions.width', 1200)
                height = get_setting('skeleton_visualizer.frame_dimensions.height', 1800)
                padding = get_setting('skeleton_visualizer.dynamic_zoom.padding', 0.15)
                smoothing = get_setting('skeleton_visualizer.dynamic_zoom.smoothing_alpha', 0.3)
                warmup_frames = get_setting('skeleton_visualizer.dynamic_zoom.warmup_frames', 15)
                min_scale = get_setting('skeleton_visualizer.dynamic_zoom.min_scale', 0.4)
                max_scale = get_setting('skeleton_visualizer.dynamic_zoom.max_scale', 1.8)
                max_scale_change = get_setting('skeleton_visualizer.dynamic_zoom.max_scale_change', 0.1)
            except ImportError:
                width, height = 1200, 1800
                padding, smoothing = 0.15, 0.3
                warmup_frames, min_scale, max_scale, max_scale_change = 15, 0.4, 1.8, 0.1
            
            vis_result = subprocess.run([
                sys.executable, 'visualize_skeleton.py', preprocessed_file,
                '--output', skeleton_video,
                '--width', str(width), '--height', str(height),
                '--padding', str(padding), '--smoothing', str(smoothing),
                '--warmup-frames', str(warmup_frames),
                '--min-scale', str(min_scale), '--max-scale', str(max_scale),
                '--max-scale-change', str(max_scale_change)
            ], capture_output=True, text=True, cwd=os.getcwd())
            
            if vis_result.returncode == 0:
                print(f"✓ Skeleton visualization created: {skeleton_video}")
                self.load_skeleton_video(skeleton_video)
            else:
                print(f"⚠ Warning: Skeleton visualization failed: {vis_result.stderr}")
    
    def extract_landmarks(self, frame):
        """Extract pose landmarks from a single frame."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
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
            # Return zeros for all landmarks if no pose detected
            for landmark_name in self.landmark_names:
                landmarks[landmark_name] = [0.0, 0.0, 0.0]
        
        return landmarks
    
    def process_clip_skeleton(self, clip_path):
        """Process a single clip and extract skeleton data."""
        cap = cv2.VideoCapture(clip_path)
        
        if not cap.isOpened():
            print(f"Could not open clip: {clip_path}")
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        frames_data = []
        frame_count = 0
        
        print(f"  Processing skeleton for {os.path.basename(clip_path)} ({total_frames} frames)...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            landmarks = self.extract_landmarks(frame)
            frame_data = {
                "frame": frame_count,
                "joints": landmarks
            }
            frames_data.append(frame_data)
            frame_count += 1
        
        cap.release()
        
        return {
            "video": os.path.basename(clip_path),
            "fps": fps,
            "frames": frames_data
        }
    
    
    def run(self):
        """Main loop for video playback and labeling."""
        if not self.open_video():
            return
        
        # Create window
        cv2.namedWindow("Trick Labeler", cv2.WINDOW_NORMAL)
        cv2.waitKey(0)  # Wait for initial key press
        
        paused = True
        current_frame = None
        window_initialized = False
        
        while True:
            frame = self._get_current_frame(paused, current_frame)
            if frame is None:
                break
            
            current_frame = frame
            self._display_frame(frame, paused)
            
            # Initialize window size after first frame is displayed
            if not window_initialized:
                # Get window open size from settings
                try:
                    from settings_loader import get_setting
                    open_width = get_setting('label_tricks.ui.window.open_size.width', 1200)
                    open_height = get_setting('label_tricks.ui.window.open_size.height', 1800)
                except ImportError:
                    open_width, open_height = 1200, 1800
                
                cv2.resizeWindow("Trick Labeler", open_width, open_height)
                window_initialized = True
            
            # Get frame delay from settings
            try:
                from settings_loader import get_setting
                frame_delay = get_setting('label_tricks.video.playback.frame_delay_ms', 30)
            except ImportError:
                frame_delay = 30
            
            key = cv2.waitKey(frame_delay) & 0xFF
            new_paused, force_refresh = self._handle_key_input(key, paused, current_frame)
            if new_paused is None:  # Exit signal
                break
            elif new_paused != paused:  # State changed
                paused = new_paused
                if not paused:  # Started playing, clear current frame
                    current_frame = None
            elif force_refresh:  # Force frame refresh after navigation
                current_frame = None  # Force reading new frame
            
            self._update_key_states(key)
        
        self._cleanup()
    
    def _get_current_frame(self, paused, current_frame):
        """Get the current frame to display."""
        if not paused:
            ret, frame = self.cap.read()
            if not ret:
                print("End of video reached.")
                return None
            self.current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            self.current_time = self.get_current_time()
            return frame
        else:
            if current_frame is None:
                ret, frame = self.cap.read()
                if not ret:
                    print("End of video reached.")
                    return None
                self.current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
                self.current_time = self.get_current_time()
                return frame
            return current_frame
    
    def _update_frame_info(self, paused):
        """Update frame information display."""
        info_text = f"Time: {self.current_time:.2f}s | Frame: {self.current_frame}/{self.total_frames}"
        if self.start_time is not None:
            info_text += f" | Start: {self.start_time:.2f}s"
        if paused:
            info_text += " | PAUSED"
        
        return info_text
    
    def _display_frame(self, frame, paused):
        """Display the current frame with overlay."""
        # Create a copy to avoid modifying the original frame
        display_frame = frame.copy()
        
        # Update frame info and draw on copy
        info_text = self._update_frame_info(paused)
        cv2.putText(display_frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        combined_frame = self.create_sidebar_layout(display_frame)
        cv2.imshow("Trick Labeler", combined_frame)
    
    def _handle_key_input(self, key, paused, current_frame):
        """Handle keyboard input and return (new_paused_state, force_refresh)."""
        if key == ord('q') or key == 27:  # Q or Escape
            return (None, False)  # Exit signal
        elif key == ord('c'):  # Jump back
            self.set_key_pressed('c', True)
            try:
                from settings_loader import get_setting
                jump_seconds = get_setting('label_tricks.video.navigation.jump_back_seconds', 5)
            except ImportError:
                jump_seconds = 5
            self.jump_seconds(-jump_seconds)
            return (True, True)  # Pause after jump, force refresh
        elif key == ord('m'):  # Jump forward
            self.set_key_pressed('m', True)
            try:
                from settings_loader import get_setting
                jump_seconds = get_setting('label_tricks.video.navigation.jump_forward_seconds', 5)
            except ImportError:
                jump_seconds = 5
            self.jump_seconds(jump_seconds)
            return (True, True)  # Pause after jump, force refresh
        elif key == ord('v'):  # Previous frame
            self.set_key_pressed('v', True)
            self.jump_frames(-2)
            return (True, True)  # Pause after jump, force refresh
        elif key == ord('n'):  # Next frame
            self.set_key_pressed('n', True)
            self.jump_frames(2)
            return (True, True)  # Pause after jump, force refresh
        elif key == ord('b'):  # Mark clip
            self.set_key_pressed('b', True)
            self.mark_clip()
            return (paused, False)  # Keep current state
        elif key == ord('f'):  # Select input video
            self.set_key_pressed('f', True)
            if self.select_input_video():
                return (True, True)  # Pause and refresh after video change
            return (paused, False)  # Keep current state if no video selected
        elif key == ord('x'):  # Quit application
            self.set_key_pressed('x', True)
            return (None, False)  # Exit signal
        elif key == 32:  # Spacebar - play/pause toggle
            return (not paused, False)  # Toggle paused state
        
        return (paused, False)  # No change
    
    def _update_key_states(self, key):
        """Update key states for visual feedback."""
        if key != -1:
            # Reset counter when any key is pressed
            self.key_reset_counter = 2  # Shorter delay for better responsiveness
        else:
            # No key pressed, countdown to reset
            if self.key_reset_counter > 0:
                self.key_reset_counter -= 1
                if self.key_reset_counter == 0:
                    self.reset_all_keys()
    
    def select_input_video(self):
        """Open file dialog to select a new input video."""
        try:
            # Create a hidden root window for the file dialog
            root = tk.Tk()
            root.withdraw()  # Hide the root window
            
            # Open file dialog
            file_path = filedialog.askopenfilename(
                title="Select Input Video",
                filetypes=[
                    ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
                    ("All files", "*.*")
                ]
            )
            
            root.destroy()  # Clean up the root window
            
            if file_path:
                # Update the input video path
                self.input_video = file_path
                print(f"Selected new input video: {file_path}")
                
                # Reload the video capture
                if hasattr(self, 'cap') and self.cap is not None:
                    self.cap.release()
                
                self.cap = cv2.VideoCapture(self.input_video)
                if not self.cap.isOpened():
                    print(f"Error: Could not open video {self.input_video}")
                    return False
                
                # Reset frame position
                self.current_frame_num = 0
                self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.fps = self.cap.get(cv2.CAP_PROP_FPS)
                
                print(f"Video loaded: {self.total_frames} frames at {self.fps:.2f} FPS")
                return True
            else:
                print("No file selected")
                return False
                
        except Exception as e:
            print(f"Error selecting video: {e}")
            return False
    
    def _cleanup(self):
        """Clean up resources."""
        self.cap.release()
        if self.skeleton_cap:
            self.skeleton_cap.release()
        cv2.destroyAllWindows()


def main():
    """Main entry point for the trick labeling tool."""
    video_path = "input/100Tricks.mp4"
    
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found.")
        sys.exit(1)
    
    if not video_path.lower().endswith(('.mp4', '.mov')):
        print("Error: Only .mp4 and .mov files are supported.")
        sys.exit(1)
    
    labeler = TrickLabeler(video_path)
    labeler.run()


if __name__ == "__main__":
    main()
