import numpy as np
import cv2

def extract_image_data(originalImage: np.array):
    if originalImage.ndim == 2:
        return cv2.cvtColor(originalImage, cv2.COLOR_GRAY2RGBA)
    elif originalImage.shape[2] == 3:
        return cv2.cvtColor(originalImage, cv2.COLOR_BGR2RGBA)
    elif originalImage.shape[2] == 4:
        return originalImage.copy()
    else:
        raise ValueError(f"Unsupported image shape: {originalImage.shape}")

def extract_video_file(videoPath):

    individualFrames = []
    video = cv2.VideoCapture(videoPath)
    i = 0

    # This isnt good but it'll have to do..
    while True:
        success, frame = video.read()

        if not success:
            break

        individualFrames.append(frame)

        i += 1

    video.release()

    return individualFrames

def circlize_image(rgba):
    h, w = rgba.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    center = (w // 2, h // 2)
    radius = min(w, h) // 2
    cv2.circle(mask, center, radius, 255, thickness=-1, lineType=cv2.LINE_AA)

    rgba[:, :, 3] = mask
    
    return rgba