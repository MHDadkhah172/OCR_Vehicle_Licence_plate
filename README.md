# Iranian License Plate Recognition (ANPR)

A clean, **3-stage Automatic Number Plate Recognition (ANPR)** pipeline for Iranian vehicles. It detects vehicles, extracts license plates using a **dual-model fallback strategy**, reads Persian characters with a lightweight **YOLOv8 ONNX** model, validates the Iranian plate format, and saves results to both annotated images and an **SQLite** database.

## Key Features

* **3-Stage Modular Pipeline:** Vehicle Detection → Dual-Model Plate Detection → Persian Character Recognition.
* **Smart Fallback Mechanism:** Uses a primary Iranian plate detector (`shalchianmh/YOLOv8m`) and automatically falls back to a secondary detector (`Koushim/YOLOv8`) only when a plate is missed or fails OCR validation.
* **High-Accuracy YOLO OCR:** Replaced traditional OCR (`Hezar`) with a YOLOv8 character detector (`ONNX`), improving valid recognition by **~4x** on small, low-resolution plates.
* **Strict Format Validation:** Filters out noise by enforcing the standard Iranian plate format (`2 digits + 1 Persian letter + 3 digits + 2-digit city code`).
* **Realistic Visual Output:** Draws a compact Iranian-style plate badge (with flag, `IR` strip, and vehicle ID) inside the top-left corner of each detected vehicle.
* **Built-in Persistence & Debugging:** Saves valid plates to `SQLite` (`anpr_database.db`) and logs every detection attempt to a `CSV` report (`3_ocr_report.csv`).

## Pipeline Architecture

```text
Input Image
    │
    ▼
[Stage 1] Vehicle Detection (YOLO11n)
    │  Detects cars, buses, and trucks
    ▼
[Stage 2] Plate Detection (Dual-Model Fallback)
    │  1. Primary:  shalchianmh/YOLOv8m
    │  2. Fallback: Koushim/YOLOv8 (only if primary misses or OCR fails)
    ▼
[Stage 3] Character Recognition (YOLOv8 ONNX)
    │  Detects Persian characters, sorts left-to-right, validates format
    ▼
Output Image (Annotated) + SQLite Database + Debug CSV Report
```

### Models Used

| Stage | Task | Model | Source |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Vehicle Detection | `yolo11n.pt` | Ultralytics |
| **Stage 2 (Primary)** | Plate Detection | `YOLOv8m_Iran_license_plate_detection.pt` | `shalchianmh/Iran_license_plate_detection_YOLOv8m` |
| **Stage 2 (Fallback)** | Plate Detection | `best.pt` | `Koushim/yolov8-license-plate-detection` |
| **Stage 3** | Character OCR | `iran_lpr_yolov8_640.onnx` | `shahriarhd/iranian-car-plate-recognition-yolov8` |

## Sample Outputs

> **Note:** Make sure your sample images exist in the paths below so GitHub renders them automatically.

### 1. Raw Input vs. Vehicle Detection vs. Final Output

| 1. Raw Input | 2. Stage 1: Vehicle Detection |
| :---: | :---: |
| <img src="data/927416_649.jpg" width="420" alt="Raw Input" /> | <img src="data/results/debug/1_vehicles/927416_649.jpg" width="420" alt="Vehicle Detection" /> |

**3. Final Annotated Output (with Iranian Plate Badges):**

<p align="center">
  <img src="data/results/927416_649.jpg" width="850" alt="Final Annotated Output" />
</p>

### 2. Sample Extracted Plate Crops (Stage 2)

| Plate Crop 1 | Plate Crop 2 | Plate Crop 3 |
| :---: | :---: | :---: |
| <img src="data/results/debug/2_plates/927416_649_v1_shalchianmh_p1.jpg" width="260" alt="Plate Crop 1" /> | <img src="data/results/debug/2_plates/927416_649_v2_shalchianmh_p1.jpg" width="260" alt="Plate Crop 2" /> | <img src="data/results/debug/2_plates/927416_649_v3_shalchianmh_p1.jpg" width="260" alt="Plate Crop 3" /> |

### 3. Sample CSV Debug Report

| image_name | vehicle_id | plate_model | plate_conf | plate_size_WxH | raw_ocr_text | format_valid |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `927416_649.jpg` | 1 | `shalchianmh` | 0.87 | `50x13` | `77ب59555` | `VALID` |
| `927416_649.jpg` | 2 | `shalchianmh` | 0.85 | `38x10` | `59س76911` | `VALID` |
| `927416_649.jpg` | 3 | `shalchianmh` | 0.81 | `49x14` | `16س19755` | `VALID` |

## Project Structure

```text
.
├── data/
│   ├── *.jpg                        # Raw input images
│   └── results/
│       ├── *.jpg                    # Final annotated images
│       ├── anpr_database.db         # SQLite database of valid plates
│       └── debug/
│           ├── 1_vehicles/          # Stage 1 vehicle detection outputs
│           ├── 2_plates/            # Stage 2 cropped plate images
│           └── 3_ocr_report.csv     # Detailed CSV report of all detections
├── models/                          # Auto-downloaded YOLO & ONNX weights
├── sample.ipynb                     # Main ANPR pipeline notebook
├── ANPR_Report_Simple.ipynb         # Project report & visual showcase notebook
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install Dependencies

```bash
pip install ultralytics onnxruntime huggingface_hub opencv-python pillow arabic-reshaper python-bidi pandas matplotlib
```

### 3. Run the Pipeline

1. Place your input images inside the `data/` folder.
2. Open and run **`sample.ipynb`** in Jupyter Notebook or VS Code.
   * Required models from Hugging Face will be downloaded automatically into `models/`.
3. Check the results in `data/results/` (annotated images, `anpr_database.db`, and `debug/3_ocr_report.csv`).
4. Open **`ANPR_Report_Simple.ipynb`** to view a visual summary of the results.

## Current Limitations

* **Low-Resolution Plates:** Plates smaller than ~10–12 pixels in height do not contain enough detail for reliable reading.
* **Angled Plates:** Standard rectangular bounding boxes include bumper/background noise on strongly angled vehicles.
* **Similar Persian Letters:** Blurry crops can occasionally confuse visually similar letters (e.g., `س` vs. `ص`).
* **Stage 1 Dependency:** If a vehicle is missed or tightly cropped in Stage 1, its plate will not be detected.
* **CPU Overhead:** Running the fallback plate model adds extra processing time on CPU-only machines.

## Future Improvements

* **4-Corner Detection & Deskewing:** Use a keypoint/pose model to straighten angled plates before character recognition.
* **Local Fine-Tuning:** Fine-tune the plate and character models on local camera data (nighttime, motion blur, extreme angles).
* **Sliced Full-Image Detection (`SAHI`):** Detect plates directly on sliced full images to catch distant cars missed in Stage 1.
* **Super-Resolution:** Upscale small plates (10–20 px height) with lightweight models (e.g., `FSRCNN`) prior to OCR.
* **Video Tracking & Multi-Frame Voting:** Integrate `ByteTrack` on video streams to vote across multiple frames for higher accuracy.