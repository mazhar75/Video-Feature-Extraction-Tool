# Video Feature Extraction Tool

A Python-based tool that analyzes video files and extracts key visual and temporal features using computer vision and pre-trained machine learning models.

## Features

The tool extracts the following features from video files:

1. **Shot Cut Detection**: Detects hard cuts (instantaneous scene transitions) using Histogram comparison with Bhattacharyya Distance
2. **Motion Analysis**: Quantifies average motion using Dense Optical Flow (Farneback algorithm)
3. **Text Detection (OCR)**: Calculates text presence ratio using Tesseract OCR
4. **Object vs. Person Dominance**: Determines the ratio of people versus objects using YOLO (pre-trained COCO model)

All features are extracted using classical computer vision techniques and publicly available pre-trained models without any training or fine-tuning.

## Requirements

- Python 3.8 or higher
- Tesseract OCR engine (system installation required)

## Installation

### 1. Clone or download this repository

```bash
git clone <repository-url>
cd Video-Feature-Extraction-Tool
```

### 2. Create and activate virtual environment

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**On macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Tesseract OCR

**Windows:**
- Download from: https://github.com/UB-Mannheim/tesseract/wiki
- Or use Chocolatey: `choco install tesseract`
- **Default installation path**: `C:\Program Files\Tesseract-OCR`
- The code automatically detects Tesseract at the default location
- **Optional**: Add Tesseract to PATH for system-wide access:
  1. Press `Win + R`, type `sysdm.cpl`, press Enter
  2. Go to "Advanced" tab → "Environment Variables"
  3. Under "System variables", select "Path" → "Edit"
  4. Click "New" and add: `C:\Program Files\Tesseract-OCR`
  5. Click "OK" on all windows and restart terminal

**macOS:**
```bash
brew install tesseract
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install tesseract-ocr
```

**Note**: The first time you run object detection, YOLO will automatically download the pre-trained model weights (~6MB for YOLOv8n).

## Usage

### Basic Usage

```bash
python video_feature_extractor.py <video_path>
```

### Save Output to JSON File

```bash
python video_feature_extractor.py <video_path> --output results.json
```

### Custom Shot Cut Detection Threshold

```bash
python video_feature_extractor.py <video_path> --threshold 0.6
```

### Command Line Options

```
positional arguments:
  video_path            Path to video file

optional arguments:
  -h, --help           Show help message
  -o, --output OUTPUT  Output JSON file path (optional)
  -t, --threshold THRESHOLD
                       Shot cut detection threshold (default: 0.5)
```

### Example

```bash
python video_feature_extractor.py sample_video.mp4 --output features.json
```

## Output Format

The tool outputs a JSON dictionary with the following structure:
I have tested it  with a movie trailer : https://youtu.be/fJaAYcERf3Y
The output looks like:

```json
{
  "shot_cuts": 78,
  "average_motion": 0.5735983848571777,
  "text_present_ratio": 0.7676470588235295,
  "person_object_ratio": 0.90527950310559
}

```

### Output Fields

- **shot_cuts** (integer): Number of hard cuts detected in the video
- **average_motion** (float): Average motion magnitude across all frames
- **text_present_ratio** (float): Ratio of frames containing text (0.0 to 1.0)
- **person_object_ratio** (float): Ratio of person detections to total detections (0.0 to 1.0)

## How It Works

### Shot Cut Detection
- Computes histogram for each frame
- Calculates Bhattacharyya Distance between consecutive frame histograms
- Detects cuts when distance exceeds threshold (default: 0.5, range: 0.4-0.6)

### Motion Analysis
- Uses Dense Optical Flow (Farneback algorithm) to measure pixel displacement
- Calculates motion magnitude for each pixel
- Reports average motion magnitude across all frames

### Text Detection
- Samples frames at regular intervals (every 30 frames)
- Converts frames to grayscale
- Runs Tesseract OCR to detect text presence
- Calculates ratio of frames with detected text

### Object vs. Person Dominance
- Samples frames at regular intervals (every 30 frames)
- Uses YOLO (YOLOv8n) pre-trained on COCO dataset
- Detects objects with confidence threshold > 0.4
- Calculates ratio: person_count / (person_count + object_count)
- COCO class 0 = person, classes 1-79 = objects

## Supported Video Formats

Common video formats supported by OpenCV:
- MP4
- AVI
- MOV
- MKV
- And other formats supported by your system's codecs

## Notes

- Processing time depends on video length, resolution, and frame sampling rates
- Text detection and object detection use sparse sampling (every 30 frames) for efficiency
- Shot cut detection and motion analysis can process more frames for accuracy
- First run may take longer as YOLO downloads model weights

## Troubleshooting

**Tesseract not found:**
- Make sure Tesseract OCR is installed and added to system PATH
- On Windows, you may need to restart your terminal after installation

**YOLO model download issues:**
- Ensure you have internet connection for first-time model download
- Model weights are cached after first download

**Video file not found:**
- Verify the video file path is correct
- Use absolute paths if relative paths don't work

## License

See LICENSE file for details.
