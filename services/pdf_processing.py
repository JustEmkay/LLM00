import cv2
import numpy as np
from PIL import Image
from typing import List, Dict
import fitz  # PyMuPD
import io
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=100)
def pdf_to_images_page_range(pdf_path: Path):
    """
    Convert PDF pages from:
    Page 3 → One page before last page

    Returns list of PIL Images.
    """

    doc = fitz.open(pdf_path)
    total_pages = len(doc)

    # If less than 4 pages, nothing to process
    if total_pages < 4:
        return []

    images = []

    # Page 3 index = 2
    # One before last = total_pages - 2
    for page_index in range(2, total_pages - 1):

        page = doc.load_page(page_index)
        pix = page.get_pixmap(dpi=300)

        img = Image.open(io.BytesIO(pix.tobytes("png")))
        images.append({
            "page_number": page_index + 1,  # human-readable
            "image": img
        })

    return images


def split_cards_opencv(image: Image.Image) -> List[Dict]:
    """
    Detect rectangular card boxes using OpenCV contour detection.
    Returns detected card images sorted row-wise.
    """

    # Convert PIL → OpenCV
    open_cv_image = np.array(image)
    open_cv_image = cv2.cvtColor(open_cv_image, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)

    # Blur to reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blur, 50, 150)

    # Dilate edges to close gaps
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(
        dilated,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cards = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        # Filter small noise boxes
        if w < 300 or h < 200:
            continue

        # Filter extremely large (whole page)
        if w > image.size[0] * 0.95:
            continue

        card_img = open_cv_image[y:y+h, x:x+w]
        card_img = cv2.cvtColor(card_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(card_img)

        cards.append({
            "x": x,
            "y": y,
            "image": pil_img
        })

    # Sort top to bottom, then left to right
    cards = sorted(cards, key=lambda c: (c["y"], c["x"]))

    # Assign row/col numbers
    final_cards = []
    current_row = 1
    col_count = 0
    last_y = -1
    row_threshold = 50  # pixels

    for card in cards:
        if last_y == -1:
            last_y = card["y"]

        if abs(card["y"] - last_y) > row_threshold:
            current_row += 1
            col_count = 0
            last_y = card["y"]

        col_count += 1

        final_cards.append({
            "row": current_row,
            "col": col_count,
            "image": card["image"]
        })

    return final_cards