from pathlib import Path
import numpy as np
from model.preprocess import ALLOWED, preprocess_plate, clean_text, fix_format

MODEL_PATH = Path(__file__).parent / "plate_best.pt"
_detector, _reader = None, None


def _load():
    global _detector, _reader
    if _detector is None:
        from ultralytics import YOLO
        import easyocr
        _detector = YOLO(str(MODEL_PATH))
        _reader = easyocr.Reader(["en"], gpu=False)
    return _detector, _reader


def inference(image, conf=0.3):
    """image: BGR numpy array. Returns a list of dicts: box, det_conf, text, ocr_conf, valid, crop."""
    detector, reader = _load()
    res = detector.predict(image, conf=conf, verbose=False)[0]
    plates = []
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        crop = image[max(y1, 0):y2, max(x1, 0):x2]
        if crop.size == 0:
            continue
        best = ("", 0.0, False)
        for img in preprocess_plate(crop):
            out = sorted(reader.readtext(img, allowlist=ALLOWED), key=lambda r: r[0][0][0])
            if not out:
                continue
            text, valid = fix_format(clean_text("".join(r[1] for r in out)))
            ocr_conf = float(np.mean([r[2] for r in out]))
            if (valid, ocr_conf) > (best[2], best[1]):
                best = (text, ocr_conf, valid)
        plates.append({"box": (x1, y1, x2, y2), "det_conf": float(b.conf), "text": best[0],
                       "ocr_conf": best[1], "valid": best[2], "crop": crop})
    return plates
