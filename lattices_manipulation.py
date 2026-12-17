import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from media_manipulation import extract_image_data
from PIL import Image

# CONSTANTS #
MIN_DIST = 10.0
QUALITY_SCALE = 0.25

# THIS LATTICE IS NOT NORMALIZED, REMEMBER THAT!
def create_circular_lattice(center, radius=100, pointsPerRing=8) -> np.ndarray:
  cx, cy = center[0], center[1]
  points = []

  for point in range(pointsPerRing):
    theta = 2 * np.pi * point / pointsPerRing

    x = cx + radius * np.cos(theta)
    y = cy + radius * np.sin(theta)

    points.append([x, y])

  return np.array(points, dtype=np.float32)

def lattice_deform_image(
    originalImage: np.array,
    originalLattice: np.array,
    deformedLattice: np.array,
    radius=50,
    steps: int = 5,
    softness: float = 0.001
) -> np.array:

    if originalImage is None:
        raise ValueError(originalImage, "is null!")

    bgra = extract_image_data(originalImage)
    height, width = bgra.shape[:2]

    # start with an identity coordinate map (every pixel at its own location)
    gridX, gridY = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )

    currentX, currentY = gridX.copy(), gridY.copy()

    cleanedVertices = []

    for i, pt in enumerate(deformedLattice):
        if not cleanedVertices:
            cleanedVertices.append(i)
        else:
            # Check distance to all already-kept points
            dists = np.linalg.norm(deformedLattice[cleanedVertices] - pt, axis=1)
            if np.all(dists >= MIN_DIST):
                cleanedVertices.append(i)

    # Makes sure that no vertices are too near
    originalCleanedLattice = originalLattice[cleanedVertices]
    deformedCleanedLattice = deformedLattice[cleanedVertices]

    totalDelta = deformedCleanedLattice - originalCleanedLattice
    inverseDelta = originalCleanedLattice - deformedCleanedLattice

    # Makes a smaller grid
    smallH, smallW = int(height * QUALITY_SCALE), int(width * QUALITY_SCALE)
    smallX, smallY = np.meshgrid(
        np.linspace(0, width - 1, smallW, dtype=np.float32),
        np.linspace(0, height - 1, smallH, dtype=np.float32),
    )

    coarse_points = np.column_stack([smallX.ravel(), smallY.ravel()])

    # Adds progressively lesser moves like its deaccelerating???
    dt = 1.0 / steps
    for s in range(steps, 0, -1):

        currentLattice = originalCleanedLattice + totalDelta * (s / steps)

        tps = RBFInterpolator(
            currentLattice,
            inverseDelta * dt,
            kernel="thin_plate_spline",
            smoothing=softness,
        )

        deltas = tps(coarse_points)
        velX = deltas[:, 0].reshape(smallH, smallW).astype(np.float32)
        velY = deltas[:, 1].reshape(smallH, smallW).astype(np.float32)

        stepDx = cv2.remap(velX, currentX * QUALITY_SCALE, currentY * QUALITY_SCALE, cv2.INTER_LINEAR)
        stepDy = cv2.remap(velY, currentX * QUALITY_SCALE, currentY * QUALITY_SCALE, cv2.INTER_LINEAR)

        currentX += stepDx
        currentY += stepDy

    # Remap using the currentX and currentY
    return cv2.remap(
        bgra,
        currentX,
        currentY,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    ), deformedCleanedLattice