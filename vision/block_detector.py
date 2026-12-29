import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ── Load Model ──────────────────────────────────────────────
# Since all blocks have the exact same physical shape,
# we only need ONE YOLO model to act as a "Shape Detector". 
# Load the combined YOLOv8 model (trained on red, green, blue, and black block shapes)
# Note: The model was trained with a single class (0: block) so it detects the shape of ANY block.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "runs" / "detect" / "runs" / "train_combined" / "blocks_v1-2" / "weights" / "best.pt"

# ── HSV Color Profiles ──────────────────────────────────────
# We define the HSV bounds for all current and future colors here.
COLOR_PROFILES = {
    "red": [
        (np.array([0, 120, 50]), np.array([10, 255, 255])),
        (np.array([160, 120, 50]), np.array([180, 255, 255]))
    ],
    "green": [
        (np.array([35, 60, 40]), np.array([85, 255, 255])),    # Standard green
        (np.array([35, 30, 20]), np.array([90, 255, 255])),    # Dark forest green
        (np.array([75, 40, 40]), np.array([105, 255, 255]))    # Teal/cyan green
    ],
    "blue": [
        (np.array([100, 60, 40]), np.array([135, 255, 255])),  # Standard blue
        (np.array([95, 30, 20]), np.array([140, 255, 255]))    # Dark cracked blue
    ],
    "black": [
        (np.array([0, 0, 0]), np.array([180, 80, 50])),        # Standard black
        (np.array([0, 0, 0]), np.array([180, 120, 35]))        # Deep black
    ]
}

# Drawing colors for the bounding boxes (BGR format)
BOX_COLORS = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "black": (0, 0, 0),
    "unknown": (255, 255, 255)
}

# What fraction of the bounding box must match the color to count
COLOR_PIXEL_RATIO = 0.10  # at least 10% of the box pixels


def classify_color(frame_hsv, x1, y1, x2, y2):
    """
    Looks inside the bounding box and checks which color has the most pixels.
    Returns the color name (e.g., "red", "green") if it passes the 10% threshold,
    otherwise returns None (meaning it's a false positive like a face/phone).
    """
    roi = frame_hsv[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    total_pixels = roi.shape[0] * roi.shape[1]
    best_color = None
    highest_ratio = 0.0

    # Test the box against every color profile we know
    for color_name, ranges in COLOR_PROFILES.items():
        combined_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        
        for lower, upper in ranges:
            mask = cv2.inRange(roi, lower, upper)
            combined_mask = cv2.bitwise_or(combined_mask, mask)
            
        color_pixels = cv2.countNonZero(combined_mask)
        ratio = color_pixels / total_pixels
        
        if ratio > highest_ratio:
            highest_ratio = ratio
            best_color = color_name

    # If the winning color makes up at least 10% of the box, return it!
    if highest_ratio >= COLOR_PIXEL_RATIO:
        return best_color
    
    return None


def main():
    model = YOLO(str(MODEL_PATH))
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open camera.")
        return

    while True:
        success, frame = camera.read()
        if not success:
            break
        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        results = model(frame, conf=0.25, verbose=False)
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            detected_color = classify_color(frame_hsv, x1, y1, x2, y2)
            if detected_color:
                draw_color = BOX_COLORS.get(detected_color, (255, 255, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), draw_color, 2)
                cv2.putText(frame, f"{detected_color} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, draw_color, 2)
        cv2.imshow("Multi-Color Block Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
