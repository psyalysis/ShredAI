#!/usr/bin/env python3
"""
Main Skeleton Processing Pipeline

Handles 2D skeleton processing using MediaPipe.

Usage:
    python skeletonize_main.py clips/ rigged/
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, Any

# Import processing modules
sys.path.append('MP2D')

try:
    from MP2D.skeletonize import process_clips as process_clips_2d
    from MP2D.preprocess_skeleton import preprocess_skeleton
    from MP2D.visualize_skeleton import SkeletonVisualizer
except ImportError as e:
    print(f"Warning: Could not import 2D processing modules: {e}")


def load_settings(settings_path: str = "settings.json") -> Dict[str, Any]:
    """Load settings from JSON file"""
    try:
        with open(settings_path, 'r') as f:
            settings = json.load(f)
        return settings
    except Exception as e:
        print(f"Warning: Could not load settings from {settings_path}: {e}")
        return {}


# Removed 3D processing mode detection - only 2D processing supported


def process_skeleton_pipeline(input_folder: str, output_folder: str) -> None:
    """
    Main skeleton processing pipeline for 2D processing.
    
    Args:
        input_folder: Path to folder containing video clips
        output_folder: Path to folder where skeleton data will be saved
    """
    print("Skeleton Processing Pipeline")
    print("=" * 40)
    print("Mode: 2D")
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print()
    
    try:
        print("Starting 2D skeleton processing...")
        process_clips_2d(input_folder, output_folder)
        
        print(f"\n✓ Skeleton processing completed successfully!")
        
    except Exception as e:
        print(f"✗ Error during skeleton processing: {str(e)}")
        raise


def preprocess_skeleton_pipeline(skeleton_file: str, threshold: float = 0.25, 
                                window_size: int = 5, method: str = 'savgol', 
                                invalid_strategy: str = 'stable_center') -> bool:
    """
    Preprocess 2D skeleton data.
    
    Args:
        skeleton_file: Path to skeleton JSON file
        threshold: Outlier detection threshold
        window_size: Smoothing window size
        method: Smoothing method
        invalid_strategy: Strategy for handling invalid frames
        
    Returns:
        True if successful, False otherwise
    """
    try:
        print(f"Preprocessing 2D skeleton: {skeleton_file}")
        return preprocess_skeleton(skeleton_file, threshold, window_size, method, invalid_strategy)
    except Exception as e:
        print(f"Error during preprocessing: {str(e)}")
        return False


def visualize_skeleton(skeleton_file: str, **kwargs) -> None:
    """
    Visualize 2D skeleton data.
    
    Args:
        skeleton_file: Path to preprocessed skeleton JSON file
        **kwargs: Additional visualization parameters
    """
    try:
        print(f"Visualizing 2D skeleton: {skeleton_file}")
        visualizer = SkeletonVisualizer(**kwargs)
        
        # Load skeleton data
        skeleton_data = visualizer.load_skeleton_data(skeleton_file)
        if not skeleton_data:
            return
        
        # Show animation
        visualizer.show_skeleton_animation(skeleton_data)
            
    except Exception as e:
        print(f"Error during visualization: {str(e)}")


def find_skeleton_files(output_folder: str) -> list:
    """Find 2D skeleton files in the output folder"""
    output_path = Path(output_folder)
    skeleton_files = []
    
    pattern = "skeleton.json"
    
    for clip_folder in output_path.iterdir():
        if clip_folder.is_dir():
            skeleton_file = clip_folder / pattern
            if skeleton_file.exists():
                skeleton_files.append(str(skeleton_file))
    
    return skeleton_files


def main():
    """Main entry point with command line interface"""
    parser = argparse.ArgumentParser(description='Main skeleton processing pipeline')
    parser.add_argument('input_folder', help='Path to folder containing video clips')
    parser.add_argument('output_folder', help='Path to folder where skeleton data will be saved')
    
    # Removed 3D mode selection - only 2D processing supported
    
    # Processing options
    parser.add_argument('--preprocess', action='store_true', help='Run preprocessing after skeleton extraction')
    parser.add_argument('--visualize', action='store_true', help='Show visualization after processing')
    parser.add_argument('--settings', default='settings.json', help='Path to settings file (default: settings.json)')
    
    # Preprocessing options
    parser.add_argument('--threshold', type=float, default=0.25, 
                       help='Outlier detection threshold (default: 0.25)')
    parser.add_argument('--window', type=int, default=5,
                       help='Smoothing window size (default: 5)')
    parser.add_argument('--method', choices=['savgol', 'moving_avg'], default='savgol',
                       help='Smoothing method (default: savgol)')
    parser.add_argument('--invalid-strategy', 
                       choices=['hide', 'extend_first_valid', 'interpolate_from_first_valid', 'stable_center'], 
                       default='stable_center', 
                       help='Strategy for handling initial invalid frames (default: stable_center)')
    
    # Visualization options
    parser.add_argument('--width', type=int, default=1600, help='Frame width (default: 1600)')
    parser.add_argument('--height', type=int, default=1200, help='Frame height (default: 1200)')
    parser.add_argument('--delay', type=int, default=100, help='Animation delay in ms (default: 100)')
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
    
    # Removed 3D specific options
    
    args = parser.parse_args()
    
    # Validate input folder
    if not os.path.exists(args.input_folder):
        print(f"Error: Input folder '{args.input_folder}' does not exist")
        sys.exit(1)
    
    if not os.path.isdir(args.input_folder):
        print(f"Error: '{args.input_folder}' is not a directory")
        sys.exit(1)
    
    # Load settings
    settings = load_settings(args.settings)
    
    try:
        # Step 1: Extract skeleton data
        process_skeleton_pipeline(args.input_folder, args.output_folder)
        
        # Step 2: Preprocess if requested
        if args.preprocess:
            print("\n" + "="*50)
            print("PREPROCESSING SKELETON DATA")
            print("="*50)
            
            skeleton_files = find_skeleton_files(args.output_folder)
            
            if not skeleton_files:
                print("No skeleton files found for preprocessing")
            else:
                for skeleton_file in skeleton_files:
                    success = preprocess_skeleton_pipeline(
                        skeleton_file, 
                        args.threshold, args.window, args.method, args.invalid_strategy
                    )
                    if success:
                        print(f"✓ Preprocessed: {skeleton_file}")
                    else:
                        print(f"✗ Failed to preprocess: {skeleton_file}")
        
        # Step 3: Visualize if requested
        if args.visualize:
            print("\n" + "="*50)
            print("VISUALIZING SKELETON DATA")
            print("="*50)
            
            # Look for preprocessed files first, then raw files
            pattern = "skeleton_preprocessed.json"
            fallback_pattern = "skeleton.json"
            
            output_path = Path(args.output_folder)
            skeleton_files = []
            
            for clip_folder in output_path.iterdir():
                if clip_folder.is_dir():
                    preprocessed_file = clip_folder / pattern
                    raw_file = clip_folder / fallback_pattern
                    
                    if preprocessed_file.exists():
                        skeleton_files.append(str(preprocessed_file))
                    elif raw_file.exists():
                        skeleton_files.append(str(raw_file))
            
            if not skeleton_files:
                print("No skeleton files found for visualization")
            else:
                # Visualize the first file found
                skeleton_file = skeleton_files[0]
                print(f"Visualizing: {skeleton_file}")
                
                # Prepare visualization parameters
                viz_params = {
                    'frame_width': args.width,
                    'frame_height': args.height,
                    'enable_dynamic_zoom': not args.no_dynamic_zoom,
                    'padding': args.padding,
                    'smoothing_alpha': args.smoothing,
                    'visibility_threshold': args.visibility_threshold,
                    'warmup_frames': args.warmup_frames,
                    'min_scale': args.min_scale,
                    'max_scale': args.max_scale,
                    'max_scale_change': args.max_scale_change,
                    'horizontal_stretch': args.horizontal_stretch
                }
                
                visualize_skeleton(skeleton_file, **viz_params)
        
        print(f"\n✓ Pipeline completed successfully!")
        
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
