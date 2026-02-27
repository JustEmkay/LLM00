import pytesseract
import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any, Optional, Tuple, Callable, List, Union
from dataclasses import dataclass
import logging
import re

# ────────────────────────────────────────────────
# Logging (configure in your main app as needed)
# ────────────────────────────────────────────────
logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)   # or DEBUG in dev

# Set Tesseract path — better to use environment variable in production
# os.environ["TESSDATA_PREFIX"] = "/usr/share/tesseract-ocr/5/tessdata"  # example
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'  # ← change / remove

# ────────────────────────────────────────────────
# Result structure — flexible for any use case
# ────────────────────────────────────────────────
@dataclass
class FieldResult:
    field_name: str
    value: str                      # final (cleaned) value
    raw_value: str                  # before post-processing
    confidence: float               # 0–100 average
    status: str                     # 'high' / 'medium' / 'low' / 'error' / 'empty'
    word_count: int = 0
    word_details: List[Dict] = None # optional: [{"text":.., "conf":..}, ...]
    error: Optional[str] = None


@dataclass
class ExtractionResult:
    fields: Dict[str, FieldResult]
    overall_status: str             # 'success', 'partial', 'mostly_errors'
    error: Optional[str] = None


# ────────────────────────────────────────────────
# Default preprocess — override per field if needed
# ────────────────────────────────────────────────
def default_preprocess(
    region: np.ndarray,
    scale: float = 2.0,
    blur: Tuple[int, int] = (3, 3),
    block_size: int = 31,
    constant: int = 2,
    use_otsu: bool = True
) -> np.ndarray:
    if scale != 1.0:
        region = cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, blur, 0)

    method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    thresh_type = cv2.THRESH_BINARY
    if use_otsu:
        thresh_type |= cv2.THRESH_OTSU

    thresh = cv2.adaptiveThreshold(gray, 255, method, thresh_type, block_size, constant)
    return thresh


# ────────────────────────────────────────────────
# Core OCR with confidence
# ────────────────────────────────────────────────
def ocr_region_with_conf(
    img: np.ndarray,
    lang: str = "eng",
    psm: int = 6,
    oem: int = 3,
    whitelist: Optional[str] = None,
    min_word_conf: int = 40,
    config_extra: str = ""
) -> Tuple[str, float, List[Dict]]:
    config = f"--oem {oem} --psm {psm} {config_extra}"
    if whitelist:
        config += f" -c tessedit_char_whitelist={whitelist}"

    try:
        data = pytesseract.image_to_data(
            img, lang=lang, config=config, output_type=pytesseract.Output.DICT
        )

        words = []
        confs = []
        details = []

        for i in range(len(data["text"])):
            txt = (data["text"][i] or "").strip()
            conf = int(data["conf"][i])
            if conf >= min_word_conf and txt:
                words.append(txt)
                confs.append(conf)
                details.append({"text": txt, "conf": conf})

        if not words:
            return "", 0.0, []

        text = " ".join(words)
        avg_conf = sum(confs) / len(confs)
        return text, avg_conf, details

    except Exception as e:
        logger.error(f"OCR execution failed: {e}", exc_info=True)
        return "", 0.0, []


# ────────────────────────────────────────────────
# Main flexible function
# ────────────────────────────────────────────────
def extract_from_regions(
    image: Union[Image.Image, np.ndarray],
    config: Dict[str, Dict[str, Any]],
    # Global defaults — can be overridden per field
    default_preprocess_fn: Callable = default_preprocess,
    default_scale: float = 2.0,
    default_min_word_conf: int = 40,
    confidence_thresholds: Tuple[float, float] = (85.0, 65.0),  # high / medium
) -> ExtractionResult:
    """
    General-purpose configurable OCR extraction.

    config = {
        "invoice_number": {
            "rel_coords":   (left, top, right, bottom),     # 0.0–1.0
            "lang":         "eng",
            "psm":          7,
            "whitelist":    "0123456789/-",
            "scale":        2.5,
            "preprocess":   custom_preprocess_fn,           # optional
            "post_process": lambda x: x.strip().upper(),    # optional
            "min_conf_word":45,
        },
        "date": {
            "rel_coords": (0.05, 0.15, 0.35, 0.22),
            "lang": "eng",
            "psm": 8,
            "post_process": lambda s: re.sub(r'[^0-9/-]', '', s),
        },
        "total_amount": {...},
        "malayalam_name": {
            "rel_coords": ...,
            "lang": "mal+eng",
            "psm": 6,
            "post_process": lambda x: "\n".join(line.strip() for line in x.splitlines() if line.strip())
        }
    }

    Returns ExtractionResult with structured FieldResult objects.
    """
    if isinstance(image, Image.Image):
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    else:
        img_cv = image

    h, w = img_cv.shape[:2]
    results = {}
    error_count = 0

    for field, field_cfg in config.items():
        coords = field_cfg.get("rel_coords")
        if not coords or len(coords) != 4:
            results[field] = FieldResult(
                field_name=field,
                value="",
                raw_value="",
                confidence=0.0,
                status="error",
                error="Invalid or missing rel_coords"
            )
            error_count += 1
            continue

        left, top, right, bottom = [float(c) for c in coords]
        x1 = max(0, int(w * left))
        y1 = max(0, int(h * top))
        x2 = min(w, int(w * right))
        y2 = min(h, int(h * bottom))

        if x2 <= x1 or y2 <= y1:
            results[field] = FieldResult(
                field_name=field, value="", raw_value="", confidence=0.0,
                status="error", error="Empty/invalid region after clamping"
            )
            error_count += 1
            continue

        crop = img_cv[y1:y2, x1:x2]

        # Field-specific overrides
        preprocess_fn = field_cfg.get("preprocess", default_preprocess_fn)
        scale = field_cfg.get("scale", default_scale)
        min_word_conf = field_cfg.get("min_word_conf", default_min_word_conf)

        try:
            processed = preprocess_fn(crop, scale=scale)
        except Exception as e:
            logger.warning(f"Preprocessing failed for {field}: {e}")
            processed = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)  # emergency fallback

        raw_text, avg_conf, word_details = ocr_region_with_conf(
            processed,
            lang=field_cfg.get("lang", "eng"),
            psm=field_cfg.get("psm", 6),
            oem=field_cfg.get("oem", 3),
            whitelist=field_cfg.get("whitelist"),
            min_word_conf=min_word_conf,
            config_extra=field_cfg.get("config_extra", "")
        )

        post_fn = field_cfg.get("post_process")
        final_value = post_fn(raw_text) if post_fn and raw_text else raw_text

        high_th, med_th = confidence_thresholds
        if avg_conf >= high_th:
            status = "high"
        elif avg_conf >= med_th:
            status = "medium"
        elif avg_conf > 0:
            status = "low"
        else:
            status = "empty" if not raw_text else "low"

        results[field] = FieldResult(
            field_name=field,
            value=final_value,
            raw_value=raw_text,
            confidence=round(avg_conf, 1),
            status=status,
            word_count=len(word_details),
            word_details=word_details if field_cfg.get("return_word_details", False) else None
        )

        if status in ("low", "empty", "error"):
            error_count += 1
            logger.info(f"{field} → {status} ({avg_conf:.1f}%)")

    overall = "success" if error_count == 0 else \
              "partial" if error_count < len(config) else "mostly_errors"

    return ExtractionResult(
        fields=results,
        overall_status=overall,
        error=None
    )