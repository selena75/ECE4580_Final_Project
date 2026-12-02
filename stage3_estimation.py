# Stage 3: Robust two-view estimation
import numpy as np
import cv2
import sys

# Stage 3
def ransac_line(pts, thresh, iters, seed=0):
    """
    Returns (line, inlier_mask): the line refit on the best consensus set, and the inliers of that refit line.

    RANSAC: hypothesize-and-verify with:
        1. Sample minimal number of points
        2. Fit model to minimal sample
        3. Score by counting inliers into a consensus set
        4. Keep model with largest consensus set
        5. Repeat N iterations
        6. Refit the best model using all inliers
    """
    # Copied and modified from lecture 13 notebook
    pts = np.asarray(pts, dtype=float)
    rng = np.random.default_rng(seed)
    best_inliers = None
    n = len(pts)
    for _ in range(iters):
        if n < 2: # Check in case there are fewer than 2 points
            return None, np.zeros(n, dtype=bool)
        i, j = rng.choice(n, 2, replace=False)
        lp = line_through(pts[i], pts[j])
        if lp is None:
            continue
        inliers = point_line_dist(pts, lp) <= thresh
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < 2:
        return None, np.zeros(n, dtype=bool)

    line = fit_line_ls(pts[best_inliers]) # Refit the line using total least squares

    inlier_mask = point_line_dist(pts, line) <= thresh # Recompute the inlier mask after refitting

    return line, inlier_mask

def line_through(p1, p2):
    """Line (n, c) through two points, n a unit normal; None if the points coincide."""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    # Direction vector between the points
    d = p2 - p1

    # Return None if the points coincide
    length = np.linalg.norm(d)
    if length == 0:
        return None

    # Unit normal perpendicular to the direction vector
    n = np.array([-d[1], d[0]]) / length

    # Find c so that n.T @ p1 + c = 0
    c = -np.dot(n, p1)

    return n, c

def point_line_dist(pts, line):
    """Perpendicular distance of each row of pts (N, 2) to the line (n, c)."""
    pts = np.asarray(pts, dtype=float)
    n, c = line

    # Calculate the dot product of every pt with normal vector, then evaluate the line equation for each point
    return np.abs(pts @ n + c)

def fit_line_ls(pts):
    """Total-least-squares line (n, c) through pts (N, 2)."""
    pts = np.asarray(pts, dtype=float)

    # Center the points
    mean = np.mean(pts, axis=0)
    centered = pts - mean

    # SVD: the right singular vector for the smallest
    # singular value is the unit normal to the best-fit line
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    n = Vt[-1]

    # Compute the offset
    c = -np.dot(n, mean)

    return n, c

def compute_iter_count(w, n, p=0.99):
    """Smallest integer N such that (1 - w**n)**N <= 1 - p."""
    # Copied and modified from lecture 13 notebook AKA ransac_iters in HW4
    w = np.clip(w, 1e-3, 0.999)
    return int(np.ceil(np.log(1 - p) / np.log(1 - w**n))) # Make sure we return the smallest integer 
                                                        # instead of a floating point number
                                                        
def msac_line(pts, thresh, iters, seed=0):
    """
    Returns (line, inlier_mask): the line refit on the best consensus set, and the inliers of that refit line.

    Compared to RANSAC, MSAC replaces the count with truncated quadratic loss by sum(min(d^2, thresh^2)). The 
    hypothesis with the lowest score in this case becomes the best since that means the overall cost is lower 
    for that set. Otherwise, this code is referenced from the RANSAC code written above.
    """
    pts = np.asarray(pts, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(pts)
    if n < 2:
        return None, np.zeros(n, dtype=bool)

    best_cost = np.inf
    best_inliers = None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        lp = line_through(pts[i], pts[j])
        if lp is None:
            continue
        d = point_line_dist(pts, lp)
        # Truncated quadratic cost: inliers pay d^2, outliers pay a flat thresh^2
        cost = np.minimum(d**2, thresh**2).sum()
        if cost < best_cost:
            best_cost = cost
            best_inliers = d <= thresh

    if best_inliers is None or best_inliers.sum() < 2:
        return None, np.zeros(n, dtype=bool)

    line = fit_line_ls(pts[best_inliers])           # Refit with total least squares
    inlier_mask = point_line_dist(pts, line) <= thresh  # Recompute the mask after refitting

    return line, inlier_mask

"""Minimal solver 1: 4-point DLT for a homography H"""
def dlt_homography(src, dst, normalize=True):
    """Estimate H with dst ~ H src from N >= 4 corresponding (N, 2) points."""
    # Copied and modified from lecture 14 notebook
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)

    if src.ndim != 2 or dst.ndim != 2 or src.shape[1:] != (2,) or dst.shape[1:] != (2,):
        raise ValueError("src and dst must have shape (N, 2).")
    if len(src) != len(dst):
        raise ValueError("src and dst must contain the same number of points.")
    if len(src) < 4:
        raise ValueError("At least 4 point correspondences are required.")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Point coordinates must be finite.")

    if normalize:
        sn, Ts = normalize_pts(src)
        dn, Td = normalize_pts(dst)
    else:
        sn  = np.asarray(src, dtype=float)
        dn = np.asarray(dst, dtype=float)
        
    A = []
    for (x, y), (u, v) in zip(sn, dn):
        A.append([-x, -y, -1, 0, 0, 0, u*x, u*y, u])
        A.append([0, 0, 0, -x, -y, -1, v*x, v*y, v])
    A = np.asarray(A)
    if np.linalg.matrix_rank(A) < 8:
        raise ValueError("Point correspondences do not determine a homography.")

    _, _, Vt = np.linalg.svd(A, full_matrices=True)
    Hn = Vt[-1].reshape(3, 3)
    
    if normalize:
        H = np.linalg.inv(Td) @ Hn @ Ts                 # denormalize
    else:
        H = Hn
        
    scale = H[2, 2]
    if abs(scale) <= np.finfo(float).eps * np.linalg.norm(H):
        scale = np.linalg.norm(H)
    if scale == 0:
        raise ValueError("Point correspondences do not determine a homography.")
    return H / scale

def four_point_dlt(src, dst):
    """Estimate a homography from exactly four point correspondences."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("src and dst must each have shape (4, 2).")
    return dlt_homography(src, dst)

"""Minimal solver 2: Normalized 8-point algorithm for fundamental matrix F (with rank-2 enforcement)"""
def normalize_pts(p):
    """Hartley normalization. Returns (p_n, T) with p_n = T applied to p; mean of p_n is 0, mean distance from origin sqrt(2)."""
    # Copied from lecture 14 notebook
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1:] != (2,) or len(p) == 0:
        raise ValueError("p must have shape (N, 2) with N > 0.")
    if not np.isfinite(p).all():
        raise ValueError("Point coordinates must be finite.")
    c = p.mean(0)
    d = np.sqrt(((p - c)**2).sum(1)).mean()
    if d <= np.finfo(float).eps:
        raise ValueError("Cannot normalize points with zero spatial extent.")
    s = np.sqrt(2)/d
    T = np.array([[s, 0, -s*c[0]], [0, s, -s*c[1]], [0, 0, 1]])
    ph = np.column_stack([p, np.ones(len(p))]) @ T.T
    return ph[:, :2], T

def eight_point_normalized(pts1, pts2):
    """Estimate a rank-2 fundamental matrix from at least eight point pairs."""
    pts1 = np.asarray(pts1, dtype=float)
    pts2 = np.asarray(pts2, dtype=float)
    if (pts1.ndim != 2 or pts2.ndim != 2
            or pts1.shape[1:] != (2,) or pts2.shape[1:] != (2,)):
        raise ValueError("pts1 and pts2 must have shape (N, 2).")
    if len(pts1) != len(pts2):
        raise ValueError("pts1 and pts2 must contain the same number of points.")
    if len(pts1) < 8:
        raise ValueError("At least 8 point correspondences are required.")
    if not np.isfinite(pts1).all() or not np.isfinite(pts2).all():
        raise ValueError("Point coordinates must be finite.")

    p1, T1 = normalize_pts(pts1)
    p2, T2 = normalize_pts(pts2)
    x, y = p1.T
    u, v = p2.T
    A = np.column_stack((
        u * x, u * y, u,
        v * x, v * y, v,
        x, y, np.ones(len(p1)),
    ))
    if np.linalg.matrix_rank(A) < 8:
        raise ValueError("Point correspondences do not determine a fundamental matrix.")

    _, _, Vt = np.linalg.svd(A, full_matrices=True)
    F_normalized = Vt[-1].reshape(3, 3)

    U, singular_values, Vt = np.linalg.svd(F_normalized)
    singular_values[-1] = 0
    F_normalized = U @ np.diag(singular_values) @ Vt

    F = T2.T @ F_normalized @ T1
    scale = np.linalg.norm(F)
    if scale <= np.finfo(float).eps:
        raise ValueError("Point correspondences do not determine a fundamental matrix.")
    return F / scale

"""Panorama stitch from rotation clip"""
def panorama_stitch():
    rot_clip = load_video_frames("./data/clips_processed/rotation.mp4")
    print("Not yet implemented") # TODO: implement

def load_video_frames(video_path: str) -> list[np.ndarray]:
    """Load keyframes (every fifth frame) as a BGR image array for Stage 3 processing."""
    # Adapted and modified from Stack Overflow:
    # https://stackoverflow.com/questions/18954889/how-to-process-images-of-a-video-frame-by-frame-in-video-streaming-using-openc
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise OSError(f"Could not open video: {video_path}")

    frames = []
    frame_index = 0
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            if frame_index % 5 == 0:
                frames.append(frame)
            frame_index += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"Video contains no readable frames: {video_path}")
    return frames

def color_pyr_blend(
    img_A: np.ndarray,
    img_B: np.ndarray,
    mask: np.ndarray,
    levels: int = 8,
) -> np.ndarray: # Returns a 3D color image with shape (height, width, 3)
    """
    Seam-aware blend of two same-sized, already-warped color images.

    `mask` is the weight for `img_A`: use a single-channel mask with 1 (or
    255 for uint8) selecting A and 0 selecting B. A gradual transition in the
    overlap produces the seam-aware multiband blend. Image channels are
    preserved (for example, OpenCV BGR stays BGR). Inputs use a 0-255
    intensity range and output is uint8.
    """
    # Modified from color_pyr_blend function in lecture 8 notes
    img_A = np.asarray(img_A)
    img_B = np.asarray(img_B)
    if img_A.ndim != 3 or img_A.shape[2] != 3:
        raise ValueError("img_A must have shape (H, W, 3).")
    if img_A.shape[0] == 0 or img_A.shape[1] == 0:
        raise ValueError("Images must have non-zero height and width.")
    if img_B.shape != img_A.shape:
        raise ValueError("img_A and img_B must have the same shape.")
    if not np.isfinite(img_A).all() or not np.isfinite(img_B).all():
        raise ValueError("Image values must be finite.")

    M = np.asarray(mask)
    integer_mask = np.issubdtype(M.dtype, np.integer)
    if M.ndim == 3 and M.shape[2] == 1:
        M = M[..., 0]
    if M.shape != img_A.shape[:2]:
        raise ValueError("mask must have shape (H, W) or (H, W, 1).")
    if not np.isfinite(M).all():
        raise ValueError("Mask values must be finite.")
    M = M.astype(np.float32)
    if M.min() < 0:
        raise ValueError("Mask values must be between 0 and 1 (or uint8 0 and 255).")
    if integer_mask and M.max() > 1:
        if M.max() > 255:
            raise ValueError("Integer mask values must not exceed 255.")
        M /= 255.0
    elif M.max() > 1:
        raise ValueError("Floating-point mask values must be between 0 and 1.")

    if not isinstance(levels, (int, np.integer)) or levels < 0:
        raise ValueError("levels must be a non-negative integer.")
    levels = min(int(levels), int(np.floor(np.log2(min(img_A.shape[:2])))))

    A = img_A.astype(np.float32)
    B = img_B.astype(np.float32)

    # Construct Gaussian pyramids for both images and the selection mask.
    gauss_A = [A]
    gauss_B = [B]
    gauss_M = [M]

    for _ in range(levels):
        gauss_A.append(cv2.pyrDown(gauss_A[-1]))
        gauss_B.append(cv2.pyrDown(gauss_B[-1]))
        gauss_M.append(cv2.pyrDown(gauss_M[-1]))

    # Construct the Laplacian pyramids.
    #
    # Each Laplacian level stores the detail lost when going from one
    # Gaussian level to the next. The final level stores the coarsest image.
    lap_A = []
    lap_B = []

    for level in range(levels):
        shape_A = (gauss_A[level].shape[1], gauss_A[level].shape[0])
        shape_B = (gauss_B[level].shape[1], gauss_B[level].shape[0])

        expanded_A = cv2.pyrUp(gauss_A[level + 1], dstsize=shape_A)
        expanded_B = cv2.pyrUp(gauss_B[level + 1], dstsize=shape_B)

        lap_A.append(gauss_A[level] - expanded_A)
        lap_B.append(gauss_B[level] - expanded_B)

    lap_A.append(gauss_A[-1])
    lap_B.append(gauss_B[-1])

    # Blend corresponding frequency bands using the mask at that scale.
    blended_lap = []

    # Mask is 2D (height, width, 1)
    for level in range(levels + 1):
        level_mask = gauss_M[level][..., None]  # H x W -> H x W x 1
        blended = level_mask*lap_A[level] + (1.0 - level_mask)*lap_B[level]
        blended_lap.append(blended)

    # Reconstruct the final image from coarse to fine.
    result = blended_lap[-1]

    for level in range(levels - 1, -1, -1):
        level_size = (blended_lap[level].shape[1], blended_lap[level].shape[0])
        result = cv2.pyrUp(result, dstsize=level_size) + blended_lap[level]

    return np.rint(np.clip(result, 0, 255)).astype(np.uint8)