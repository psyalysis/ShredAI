#!/usr/bin/env python3
"""
Settings Loader Utility

Loads configuration from settings.json and provides easy access to all settings.
"""

import json
import os
from typing import Dict, Any, Optional


class SettingsLoader:
    """Loads and manages application settings from settings.json"""
    
    def __init__(self, settings_file: str = "settings.json"):
        self.settings_file = settings_file
        self.settings = self._load_settings()
    
    def _load_settings(self) -> Dict[str, Any]:
        """Load settings from JSON file."""
        if not os.path.exists(self.settings_file):
            print(f"Warning: Settings file {self.settings_file} not found. Using defaults.")
            return self._get_default_settings()
        
        try:
            with open(self.settings_file, 'r') as f:
                settings = json.load(f)
            print(f"✓ Loaded settings from {self.settings_file}")
            return settings
        except Exception as e:
            print(f"Error loading settings: {e}. Using defaults.")
            return self._get_default_settings()
    
    def _get_default_settings(self) -> Dict[str, Any]:
        """Return default settings if file loading fails."""
        return {
            "skeleton_visualizer": {
                "frame_dimensions": {"width": 1600, "height": 1200},
                "dynamic_zoom": {"enabled": True, "padding": 0.25, "smoothing_alpha": 0.3, "visibility_threshold": 0.5, "warmup_frames": 10, "min_scale": 0.3, "max_scale": 0.5, "max_scale_change": 0.05},
                "animation": {"delay_ms": 100, "replay_speed_multiplier": 0.5}
            },
            "label_tricks": {
                "ui": {"window": {"width": 1200, "height": 1800, "resizable": True, "open_size": {"width": 1200, "height": 1800}}, "sidebar": {"width": 300}, "hotbar": {"height": 60, "enabled": True}},
                "video": {"playback": {"frame_delay_ms": 30, "playback_speed": 1}, "navigation": {"jump_back_seconds": 5, "jump_forward_seconds": 5, "step_back_frames": 2, "step_forward_frames": 2}},
                "skeleton": {"tracking": {"max_history": 5, "key_reset_delay": 2}, "display": {"aspect_ratio": "16:9"}},
                "clips": {"export": {"quality": "high", "codec": "mp4v"}}
            },
            "file_paths": {"clips_directory": "clips", "rigged_directory": "rigged", "metadata_file": "metadata.json"},
            "colors": {"skeleton": {"face": [255, 255, 255], "torso": [0, 255, 255], "left_arm": [0, 255, 0], "right_arm": [255, 0, 0], "left_leg": [255, 0, 255], "right_leg": [0, 165, 255]}, "ui": {"button_pressed": [0, 200, 0], "button_unpressed": [50, 50, 50], "button_border_pressed": [0, 255, 0], "button_border_unpressed": [100, 100, 100], "text_info": [0, 255, 0], "text_skeleton": [255, 255, 255]}},
            "keyboard_shortcuts": {"play_pause": "space", "quit": "q", "jump_back": "c", "jump_forward": "m", "step_back": "v", "step_forward": "n", "mark_clip": "b"},
            "advanced": {"debug": {"enabled": False, "verbose_logging": False}, "performance": {"max_fps": 60, "memory_limit_mb": 1024}}
        }
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """Get a setting value using dot notation (e.g., 'skeleton_visualizer.frame_dimensions.width')."""
        keys = key_path.split('.')
        value = self.settings
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_skeleton_visualizer_config(self) -> Dict[str, Any]:
        """Get skeleton visualizer configuration."""
        return self.get('skeleton_visualizer', {})
    
    def get_label_tricks_config(self) -> Dict[str, Any]:
        """Get label tricks configuration."""
        return self.get('label_tricks', {})
    
    def get_colors(self) -> Dict[str, Any]:
        """Get color configuration."""
        return self.get('colors', {})
    
    def get_file_paths(self) -> Dict[str, str]:
        """Get file path configuration."""
        return self.get('file_paths', {})
    
    def get_keyboard_shortcuts(self) -> Dict[str, str]:
        """Get keyboard shortcuts configuration."""
        return self.get('keyboard_shortcuts', {})
    
    def reload(self) -> None:
        """Reload settings from file."""
        self.settings = self._load_settings()
    
    def save(self) -> bool:
        """Save current settings to file."""
        try:
            with open(self.settings_file, 'w') as f:
                json.dump(self.settings, f, indent=2)
            print(f"✓ Settings saved to {self.settings_file}")
            return True
        except Exception as e:
            print(f"Error saving settings: {e}")
            return False


# Global settings instance
settings = SettingsLoader()


def get_setting(key_path: str, default: Any = None) -> Any:
    """Convenience function to get a setting value."""
    return settings.get(key_path, default)


def reload_settings() -> None:
    """Convenience function to reload settings."""
    settings.reload()


if __name__ == "__main__":
    # Test the settings loader
    print("Settings Loader Test")
    print("===================")
    
    # Test getting various settings
    print(f"Skeleton width: {get_setting('skeleton_visualizer.frame_dimensions.width')}")
    print(f"Sidebar width: {get_setting('label_tricks.ui.sidebar.width')}")
    print(f"Jump back frames: {get_setting('label_tricks.video.navigation.jump_back_frames')}")
    print(f"Torso color: {get_setting('colors.skeleton.torso')}")
    print(f"Play/pause key: {get_setting('keyboard_shortcuts.play_pause')}")
    
    # Test getting non-existent setting
    print(f"Non-existent setting: {get_setting('non.existent.setting', 'default_value')}")
