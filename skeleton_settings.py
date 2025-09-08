#!/usr/bin/env python3
"""
Skeleton Settings Utility

Provides easy access to skeleton processing settings and mode detection.
"""

import json
import os
from typing import Dict, Any, Optional


class SkeletonSettings:
    """Manages skeleton processing settings and mode detection"""
    
    def __init__(self, settings_path: str = "settings.json"):
        self.settings_path = settings_path
        self.settings = self._load_settings()
    
    def _load_settings(self) -> Dict[str, Any]:
        """Load settings from JSON file"""
        try:
            with open(self.settings_path, 'r') as f:
                settings = json.load(f)
            return settings
        except Exception as e:
            print(f"Warning: Could not load settings from {self.settings_path}: {e}")
            return {}
    
    def get_processing_mode(self) -> bool:
        """Get the current processing mode (always False for 2D only)"""
        return False  # Only 2D processing supported
    
    def set_processing_mode(self, use_3d: bool) -> None:
        """Set the processing mode (always 2D)"""
        print("Note: Only 2D processing is supported. 3D processing has been removed.")
    
    def get_file_patterns(self, use_3d: Optional[bool] = None) -> Dict[str, str]:
        """Get file patterns for 2D processing mode"""
        return {
            'raw': 'skeleton.json',
            'preprocessed': 'skeleton_preprocessed.json',
            'video': 'skeleton_animation.mp4'
        }
    
    def get_processing_info(self) -> Dict[str, Any]:
        """Get information about the current processing configuration"""
        patterns = self.get_file_patterns()
        
        return {
            'mode': '2D',
            'use_3d': False,
            'file_patterns': patterns,
            'description': '2D skeleton processing with MediaPipe 2D landmarks'
        }
    
    def print_status(self) -> None:
        """Print current processing status"""
        info = self.get_processing_info()
        print("Skeleton Processing Configuration")
        print("=" * 40)
        print(f"Mode: {info['mode']}")
        print(f"Description: {info['description']}")
        print(f"Raw file pattern: {info['file_patterns']['raw']}")
        print(f"Preprocessed file pattern: {info['file_patterns']['preprocessed']}")
        print(f"Video file pattern: {info['file_patterns']['video']}")


def main():
    """Command line interface for settings management"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Manage skeleton processing settings')
    parser.add_argument('--settings', default='settings.json', help='Path to settings file')
    parser.add_argument('--mode', choices=['2d'], help='Set processing mode (only 2D supported)')
    parser.add_argument('--status', action='store_true', help='Show current status')
    
    args = parser.parse_args()
    
    settings = SkeletonSettings(args.settings)
    
    if args.mode:
        if args.mode == '2d':
            settings.set_processing_mode(False)
        else:
            print("Only 2D mode is supported. 3D processing has been removed.")
    
    if args.status or not args.mode:
        settings.print_status()


if __name__ == "__main__":
    main()
