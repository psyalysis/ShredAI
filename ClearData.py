#!/usr/bin/env python3
"""
Clear Script for ShredAIV2

Clears all data from the project:
- Empties metadata.json
- Removes all clips from clips folder
- Removes all rigged data
"""

import os
import json
import shutil
from pathlib import Path


def clear_metadata():
    """Clear the metadata.json file"""
    metadata_file = "metadata.json"
    
    if os.path.exists(metadata_file):
        try:
            # Create empty metadata structure
            empty_metadata = {
                "clips": [],
                "total_clips": 0,
                "last_updated": None
            }
            
            with open(metadata_file, 'w') as f:
                json.dump(empty_metadata, f, indent=2)
            
            print(f"✓ Cleared metadata.json")
            return True
        except Exception as e:
            print(f"✗ Error clearing metadata.json: {e}")
            return False
    else:
        print("⚠ metadata.json not found, creating empty one")
        try:
            empty_metadata = {
                "clips": [],
                "total_clips": 0,
                "last_updated": None
            }
            
            with open(metadata_file, 'w') as f:
                json.dump(empty_metadata, f, indent=2)
            
            print(f"✓ Created empty metadata.json")
            return True
        except Exception as e:
            print(f"✗ Error creating metadata.json: {e}")
            return False


def clear_clips_folder():
    """Remove all files from the clips folder"""
    clips_dir = "clips"
    
    if os.path.exists(clips_dir):
        try:
            # Get list of files in clips directory
            files = os.listdir(clips_dir)
            
            if not files:
                print("✓ Clips folder is already empty")
                return True
            
            # Remove all files
            removed_count = 0
            for file in files:
                file_path = os.path.join(clips_dir, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                    removed_count += 1
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
                    removed_count += 1
            
            print(f"✓ Removed {removed_count} items from clips folder")
            return True
        except Exception as e:
            print(f"✗ Error clearing clips folder: {e}")
            return False
    else:
        print("⚠ Clips folder not found, creating empty one")
        try:
            os.makedirs(clips_dir, exist_ok=True)
            print(f"✓ Created empty clips folder")
            return True
        except Exception as e:
            print(f"✗ Error creating clips folder: {e}")
            return False


def clear_rigged_data():
    """Remove all rigged data"""
    rigged_dir = "rigged"
    
    if os.path.exists(rigged_dir):
        try:
            # Get list of directories in rigged folder
            items = os.listdir(rigged_dir)
            
            if not items:
                print("✓ Rigged folder is already empty")
                return True
            
            # Remove all directories and files
            removed_count = 0
            for item in items:
                item_path = os.path.join(rigged_dir, item)
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                    removed_count += 1
                elif os.path.isfile(item_path):
                    os.remove(item_path)
                    removed_count += 1
            
            print(f"✓ Removed {removed_count} items from rigged folder")
            return True
        except Exception as e:
            print(f"✗ Error clearing rigged folder: {e}")
            return False
    else:
        print("⚠ Rigged folder not found, creating empty one")
        try:
            os.makedirs(rigged_dir, exist_ok=True)
            print(f"✓ Created empty rigged folder")
            return True
        except Exception as e:
            print(f"✗ Error creating rigged folder: {e}")
            return False


def main():
    """Main clear function"""
    print("🧹 Clearing ShredAIV2 data...")
    print("=" * 40)
    
    success = True
    
    # Clear metadata
    print("\n1. Clearing metadata...")
    success &= clear_metadata()
    
    # Clear clips folder
    print("\n2. Clearing clips folder...")
    success &= clear_clips_folder()
    
    # Clear rigged data
    print("\n3. Clearing rigged data...")
    success &= clear_rigged_data()
    
    print("\n" + "=" * 40)
    
    if success:
        print("✅ All data cleared successfully!")
        print("\nProject is now clean and ready for new data.")
    else:
        print("❌ Some errors occurred during clearing.")
        print("Please check the error messages above.")
    
    return success


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
