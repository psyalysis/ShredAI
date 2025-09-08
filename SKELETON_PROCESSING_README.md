# Skeleton Processing Pipeline

This project supports 2D skeleton processing using MediaPipe.

## File Structure

```
├── skeletonize_main.py          # Main processing script
├── skeleton_settings.py         # Settings utility
├── settings.json               # Configuration file
└── MP2D/                       # 2D processing modules
    ├── skeletonize.py          # 2D skeleton extraction
    ├── preprocess_skeleton.py  # 2D preprocessing
    └── visualize_skeleton.py   # 2D visualization
```

## Configuration

### Settings File (settings.json)

The project uses 2D processing with MediaPipe 2D landmarks:

```json
{
  "skeleton_processing": {
    "useMediaPipe3D": false,
    "description": "2D skeleton processing with MediaPipe 2D landmarks (3D processing removed)"
  }
}
```

## Usage

### Main Processing Script

```bash
# Process skeleton data
python skeletonize_main.py clips/ rigged/

# With preprocessing and visualization
python skeletonize_main.py clips/ rigged/ --preprocess --visualize
```

### Settings Management

```bash
# Check current status
python skeleton_settings.py --status

# Set to 2D mode (only mode supported)
python skeleton_settings.py --mode 2d
```

### Direct Module Usage

```bash
# Extract 2D skeletons
python MP2D/skeletonize.py clips/ rigged/

# Preprocess 2D data
python MP2D/preprocess_skeleton.py rigged/trick_001/skeleton.json

# Visualize 2D data
python MP2D/visualize_skeleton.py rigged/trick_001/skeleton_preprocessed.json --show
```

## File Naming Conventions

- Raw data: `skeleton.json`
- Preprocessed: `skeleton_preprocessed.json`
- Video: `skeleton_animation.mp4`

## Data Format

```json
{
  "joints": {
    "nose": [x, y, visibility],
    "left_shoulder": [x, y, visibility],
    ...
  }
}
```

## Features

- Standard MediaPipe 2D pose landmarks
- 2D coordinate transformations
- 2D dynamic zoom and centering
- Optimized for flat video analysis

## Command Line Options

The main script supports extensive command line options:

```bash
python skeletonize_main.py input/ output/ [options]

Mode Selection:
  --3d                    Force 3D processing mode
  --2d                    Force 2D processing mode

Processing Options:
  --preprocess            Run preprocessing after skeleton extraction
  --visualize             Show visualization after processing
  --settings SETTINGS     Path to settings file (default: settings.json)

Preprocessing Options:
  --threshold FLOAT       Outlier detection threshold (default: 0.25)
  --window INT            Smoothing window size (default: 5)
  --method {savgol,moving_avg}  Smoothing method (default: savgol)
  --invalid-strategy {hide,extend_first_valid,interpolate_from_first_valid,stable_center}
                          Strategy for handling invalid frames (default: stable_center)

Visualization Options:
  --width INT             Frame width (default: 1200)
  --height INT            Frame height (default: 1800)
  --delay INT             Animation delay in ms (default: 100)
  --no-dynamic-zoom       Disable dynamic zoom and centering
  --padding FLOAT         Padding around skeleton (default: 0.15)
  --smoothing FLOAT       Temporal smoothing factor (default: 0.3)
  --visibility-threshold FLOAT  Minimum joint visibility (default: 0.5)
  --warmup-frames INT     Frames for smoothing warmup (default: 15)
  --min-scale FLOAT       Minimum scale factor (default: 0.4)
  --max-scale FLOAT       Maximum scale factor (default: 1.8)
  --max-scale-change FLOAT  Maximum scale change per frame (default: 0.1)

3D Specific Options:
  --perspective-factor FLOAT  3D perspective strength (default: 0.5)
```

## Integration

The main script automatically:
1. Loads settings from `settings.json`
2. Determines processing mode based on `useMediaPipe3D` setting
3. Routes to appropriate 2D or 3D processing modules
4. Handles file naming conventions automatically
5. Provides unified command line interface

This ensures seamless switching between 2D and 3D modes without breaking existing functionality.
