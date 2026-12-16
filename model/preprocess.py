import re
import cv2

ALLOWED = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PLATE_FORMAT = "UK"
UK_PATTERN = "LLDDLLL"
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}


def preprocess_plate(crop, height=100):
    """Upscale, grayscale, denoise, contrast; returns (gray, threshold)."""
    scale = height / crop.shape[0]
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray, thresh


def clean_text(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def fix_format(text):
    """Fix confusable characters using the plate format. Returns (text, is_valid)."""
    if PLATE_FORMAT != "UK":
        return text, 4 <= len(text) <= 9
    if len(text) != len(UK_PATTERN):
        return text, False
    fixed = "".join(TO_DIGIT.get(c, c) if k == "D" else TO_LETTER.get(c, c) for c, k in zip(text, UK_PATTERN))
    valid = all(c.isdigit() if k == "D" else c.isalpha() for c, k in zip(fixed, UK_PATTERN))
    return fixed, valid
