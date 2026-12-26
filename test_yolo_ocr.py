import os
import re
import csv
import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from hezar.models import Model

# Paths
PLATES_DIR = "data/results/debug/2_plates"
HEZAR_MODEL_DIR = "models/plate_ocr"
REPORT_PATH = "data/results/debug/hezar_vs_yolo_ocr.csv"

# Download YOLOv8 Iranian character detector (ONNX)
YOLO_CHAR_PATH = hf_hub_download(
    repo_id="shahriarhd/iranian-car-plate-recognition-yolov8",
    filename="iran_lpr_yolov8_640.onnx",
    local_dir="models"
)

# Class ID -> Persian character mapping for shahriarhd/iranian-car-plate-recognition-yolov8
# Class 0 is 'plate' (ignored), 1-10 are digits, 11-34 are Persian letters
CHAR_MAP = {
    1: "۰", 2: "۱", 3: "۲", 4: "۳", 5: "۴",
    6: "۵", 7: "۶", 8: "۷", 9: "۸", 10: "۹",
    11: "الف", 12: "ب", 13: "پ", 14: "ت", 15: "ث",
    16: "ج", 17: "د", 18: "س", 19: "ش", 20: "ص",
    21: "ط", 22: "ظ", 23: "ع", 24: "ف", 25: "ق",
    26: "ک", 27: "گ", 28: "ل", 29: "م", 30: "ن",
    31: "و", 32: "ه", 33: "ی", 34: "ز",
    36: "ژ",  # disabled marker
}


def parse_iranian_plate(raw_text):
    """Validate standard Iranian plate format: 2 digits + letter + 3 digits + 2 digits."""
    fa_to_en = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
    clean = raw_text.translate(fa_to_en).replace(" ", "")
    match = re.match(r"(\d{2})([^\d]+)(\d{3})(\d{2})", clean)
    return match.groups() if match else None


def read_plate_yolo(char_model, img_bgr, conf=0.25):
    """Detect individual characters with YOLO and sort them left-to-right by x_center."""
    res = char_model(img_bgr, conf=conf, imgsz=640, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return ""

    detections = []
    boxes = res.boxes.xyxy.cpu().numpy()
    classes = res.boxes.cls.cpu().numpy().astype(int)
    confs = res.boxes.conf.cpu().numpy()

    for (x1, y1, x2, y2), cls_id, c in zip(boxes, classes, confs):
        if cls_id in CHAR_MAP:
            x_center = (x1 + x2) / 2.0
            detections.append((x_center, CHAR_MAP[cls_id], float(c)))

    # Sort characters from left to right
    detections.sort(key=lambda item: item[0])
    return "".join(ch for _, ch, _ in detections)


def main():
    print("Loading Hezar & YOLO Character models...")
    hezar_model = Model.load(HEZAR_MODEL_DIR)
    yolo_char_model = YOLO(YOLO_CHAR_PATH, task="detect")

    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    plate_files = sorted([
        f for f in os.listdir(PLATES_DIR)
        if f.lower().endswith(valid_exts) and os.path.isfile(os.path.join(PLATES_DIR, f))
    ])

    if not plate_files:
        print(f"No plate images found in '{PLATES_DIR}'.")
        return

    hezar_valid = 0
    yolo_valid = 0

    with open(REPORT_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "size", "hezar_text", "hezar_valid", "yolo_text", "yolo_valid"])

        for filename in plate_files:
            img_bgr = cv2.imread(os.path.join(PLATES_DIR, filename))
            if img_bgr is None:
                continue

            h, w = img_bgr.shape[:2]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            h_text = hezar_model.predict([img_rgb])[0]["text"].strip()
            y_text = read_plate_yolo(yolo_char_model, img_bgr, conf=0.25)

            h_ok = parse_iranian_plate(h_text) is not None
            y_ok = parse_iranian_plate(y_text) is not None

            hezar_valid += int(h_ok)
            yolo_valid += int(y_ok)

            writer.writerow([
                filename, f"{w}x{h}",
                h_text, "VALID" if h_ok else "INVALID",
                y_text, "VALID" if y_ok else "INVALID"
            ])

            print(f"{filename:25s} ({w}x{h:>2}) | "
                  f"HEZAR: {h_text:12s} ({'OK' if h_ok else 'X '}) | "
                  f"YOLO: {y_text:12s} ({'OK' if y_ok else 'X '})")

    total = len(plate_files)
    print("\n" + "=" * 65)
    print(f"Total plates: {total}")
    print(f"Hezar VALID:  {hezar_valid}/{total} ({hezar_valid / total * 100:.1f}%)")
    print(f"YOLO VALID:   {yolo_valid}/{total} ({yolo_valid / total * 100:.1f}%)")
    print(f"Report saved: {REPORT_PATH}")


if __name__ == "__main__":
    main()