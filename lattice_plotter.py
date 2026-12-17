import cv2
import numpy as np

# CONSTANTS #
DEBUG = False

def plot_lattice_points_by_image(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]

    _, mask = cv2.threshold(hue, 50, 255, cv2.THRESH_BINARY)

    if DEBUG:
        print("Saving a copy for inspection puporses...")
        cv2.imwrite("output/pointHue.png", mask)

    # Clean up tiny noise
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    output = image.copy()
    allBlobPoints = []
    
    successful_contoure_id = 0
    for blob_idx, contour in enumerate(contours):
        if cv2.contourArea(contour) < 200:
            continue

        perimeter = cv2.arcLength(contour, closed=True)
        numPoints = max(8, int(perimeter / 25))

        indices = np.linspace(0, len(contour) - 1, numPoints, dtype=int)
        edgePoints = contour[indices].reshape(-1, 2)
        allBlobPoints.append(edgePoints)

        if DEBUG:
            colors = [(0, 255, 0), (0, 255, 255), (0, 0, 255)]
            color = colors[successful_contoure_id % len(colors)]
            for (x, y) in edgePoints:
                cv2.circle(output, (x, y), radius=3, color=color, thickness=-1)
        
        successful_contoure_id += 1

    if DEBUG:
        print(f"Detected {len(allBlobPoints)} separate purple blobs.")
    
    combined = np.vstack(allBlobPoints)
    
    lowestPointIndex = combined[:, 1].argmax()
    lowestPoint = combined[lowestPointIndex]

    if DEBUG:
        cv2.circle(output, tuple(lowestPoint), radius=3, color=(255, 0, 255), thickness=-1)

    hull = []
    currentIndex = lowestPointIndex

    while True:
        hull.append(combined[currentIndex])
        nextIndex = (currentIndex + 1) % len(combined)

        for i in range(len(combined)):
            p1 = combined[currentIndex]
            p2 = combined[nextIndex]
            p3 = combined[i]
            cross = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

            if cross < 0:
                nextIndex = i

        currentIndex = nextIndex
        if currentIndex == lowestPointIndex:
            break

    if DEBUG:
        hullPoints = np.asarray(hull, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(output, [hullPoints], isClosed=True, color=(0, 0, 255, 255), thickness=2)
        cv2.imwrite("output/pointTest.png", output)
    
    hull = np.array(hull)
    center = hull.mean(axis=0)
    angles = np.arctan2(hull[:, 1] - center[1], hull[:, 0] - center[0]) % (2 * np.pi)
    sorted_indices = np.argsort(angles)

    return hull[sorted_indices]

if __name__ == "__main__":
    # We do a lil testing
    plot_lattice_points(cv2.imread("frames/frame41.png"))