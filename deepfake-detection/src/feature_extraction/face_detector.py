from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


class FaceDetector:
    """Haar-cascade based face detector placeholder."""

    def __init__(self, cascade_path: str | None = None):
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)

    def detect(self, image_path: str | Path) -> List[Tuple[int, int, int, int]]:
        image = cv2.imread(str(image_path))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    def crop_face(self, image_path: str | Path) -> np.ndarray | None:
        faces = self.detect(image_path)
        if not faces:
            return None
        x, y, w, h = faces[0]
        image = cv2.imread(str(image_path))
        return image[y : y + h, x : x + w]
