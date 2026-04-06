import cv2
import numpy as np

def score_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Sharpness (Laplacian)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Brightness
    brightness = np.mean(gray)

    return sharpness * 0.7 + brightness * 0.3


def select_best_frame(image_paths):
    best_score = -1
    best_path = None

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue

        score = score_image(img)

        if score > best_score:
            best_score = score
            best_path = path

    return best_path