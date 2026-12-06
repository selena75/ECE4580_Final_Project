from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUTPUT = ROOT / 'results'
CALIB_DIR = DATA / 'calibration'
PATTERN = (9, 6)  # Inner corners, not squares
SQUARE_MM = 25.0  
TRANSLATION_VIDEO = DATA / 'clips_processed/translation.mp4'
ROTATION_VIDEO = DATA / 'clips_processed/rotation.mp4'
STRIDE = 10
RATIO = 0.75
# TUM RGB-D Freiburg 1 XYZ
PUBLIC_RGB = DATA / 'public' / 'rgb'
PUBLIC_K = [
    [517.3,   0.0, 318.6],
    [  0.0, 516.5, 255.3],
    [  0.0,   0.0,   1.0]
]

PUBLIC_DIST = [
    0.2624, -0.9531, -0.0054, 0.0026, 1.1633
]
F_INLIERS = None  # Stage 3 callback: points1, points2 -> Boolean mask
H_INLIERS = None

PUBLIC_GROUNDTRUTH = DATA / 'public' / 'rgbd_dataset_freiburg1_xyz' / 'groundtruth.txt'
PUBLIC_RGB_TXT = DATA / 'public' / 'rgbd_dataset_freiburg1_xyz' / 'rgb.txt'
