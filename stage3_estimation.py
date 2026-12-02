# Stage 3: Robust two-view estimation
import numpy as np
import cv2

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
def _project_homography(points, H):
    points = np.asarray(points, dtype=float)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    projected_h = homogeneous @ H.T
    valid = np.isfinite(projected_h).all(axis=1) & (
        np.abs(projected_h[:, 2]) > np.finfo(float).eps
    )
    projected = np.full((len(points), 2), np.nan)
    projected[valid] = projected_h[valid, :2] / projected_h[valid, 2, None]
    return projected, valid


def ransac_homography(src, dst, thresh=3.0, iters=2000, seed=0):
    """Estimate a homography with 4-point RANSAC; H maps src coordinates to dst."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if (src.ndim != 2 or dst.ndim != 2
            or src.shape[1:] != (2,) or dst.shape[1:] != (2,)):
        raise ValueError("src and dst must have shape (N, 2).")
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError("At least four paired points are required.")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Point coordinates must be finite.")
    if thresh <= 0 or iters < 1:
        raise ValueError("thresh and iters must be positive.")

    rng = np.random.default_rng(seed)
    best_mask = np.zeros(len(src), dtype=bool)
    best_error = np.inf
    iteration_limit = iters
    for iteration in range(iters):
        if iteration >= iteration_limit:
            break
        sample = rng.choice(len(src), 4, replace=False)
        try:
            candidate = four_point_dlt(src[sample], dst[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue

        projected, valid = _project_homography(src, candidate)
        errors = np.full(len(src), np.inf)
        errors[valid] = np.linalg.norm(projected[valid] - dst[valid], axis=1)
        inliers = errors <= thresh
        error = errors[inliers].sum()
        if inliers.sum() > best_mask.sum() or (
            inliers.sum() == best_mask.sum() and error < best_error
        ):
            best_mask = inliers
            best_error = error
            ratio = float(inliers.mean())
            estimated_iters = compute_iter_count(ratio, 4)
            iteration_limit = min(
                iteration_limit, max(iteration + 1, estimated_iters)
            )

    if best_mask.sum() < 4:
        raise ValueError("RANSAC could not find a valid homography.")

    H = dlt_homography(src[best_mask], dst[best_mask])
    projected, valid = _project_homography(src, H)
    errors = np.full(len(src), np.inf)
    errors[valid] = np.linalg.norm(projected[valid] - dst[valid], axis=1)
    inliers = errors <= thresh
    if inliers.sum() < 4:
        raise ValueError("Homography refit has fewer than four inliers.")
    return dlt_homography(src[inliers], dst[inliers]), inliers


def _prepare_panorama_frames(frames):
    if len(frames) < 2:
        raise ValueError("At least two frames are required to make a panorama.")

    prepared = []
    for frame in frames:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Panorama frames must be color images with 3 channels.")
        height, width = frame.shape[:2]
        scale = min(1.0, 1280 / width, 720 / height)
        if scale < 1.0:
            size = (round(width * scale), round(height * scale))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        prepared.append(frame)
    return prepared

def _load_panorama_frames(video_path):
    if video_path is None:
        from config import ROTATION_VIDEO
        video_path = ROTATION_VIDEO
    return _prepare_panorama_frames(load_video_frames(str(video_path)))

def _stitch_panorama_frames(frames):
    from stage2_features import features, match_descriptors

    gray_frames = [
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames
    ]
    feature_data = [
        features(frame, "Harris", max_points=800) for frame in gray_frames
    ]

    adjacent_homographies = []
    for index in range(len(frames) - 1):
        points_prev, desc_prev = feature_data[index]
        points_curr, desc_curr = feature_data[index + 1]
        matches = match_descriptors(desc_prev, desc_curr, "Harris", ratio=0.75)
        if len(matches) < 8:
            raise ValueError(
                f"Only {len(matches)} matches between panorama frames "
                f"{index} and {index + 1}; need at least 8."
            )

        src = points_curr[matches[:, 1]]
        dst = points_prev[matches[:, 0]]
        H, inliers = ransac_homography(src, dst, thresh=3.0)
        if inliers.sum() < 8:
            raise ValueError(
                f"Only {inliers.sum()} homography inliers between panorama "
                f"frames {index} and {index + 1}."
            )
        adjacent_homographies.append(H)

    anchor = len(frames) // 2
    transforms = [None] * len(frames)
    transforms[anchor] = np.eye(3)
    for index in range(anchor + 1, len(frames)):
        transforms[index] = transforms[index - 1] @ adjacent_homographies[index - 1]
    for index in range(anchor - 1, -1, -1):
        transforms[index] = (
            transforms[index + 1] @ np.linalg.inv(adjacent_homographies[index])
        )

    height, width = frames[0].shape[:2]
    corners = np.array([
        [0, 0], [width - 1, 0],
        [width - 1, height - 1], [0, height - 1],
    ], dtype=float)
    all_corners = []
    for H in transforms:
        warped_corners, valid = _project_homography(corners, H)
        if not valid.all():
            raise ValueError("A frame projects to infinity; cannot form panorama.")
        all_corners.append(warped_corners)

    all_corners = np.concatenate(all_corners)
    min_xy = np.floor(all_corners.min(axis=0)).astype(int)
    max_xy = np.ceil(all_corners.max(axis=0)).astype(int)
    canvas_width, canvas_height = max_xy - min_xy + 1
    if (canvas_width <= 0 or canvas_height <= 0
            or canvas_width * canvas_height > 20_000_000):
        raise ValueError("Estimated panorama canvas is empty or too large.")

    translation = np.array([
        [1.0, 0.0, -min_xy[0]],
        [0.0, 1.0, -min_xy[1]],
        [0.0, 0.0, 1.0],
    ])
    canvas_size = (int(canvas_width), int(canvas_height))
    panorama = None
    valid_canvas = np.zeros((canvas_height, canvas_width), dtype=bool)

    for frame, H in zip(frames, transforms):
        canvas_H = translation @ H
        warped = cv2.warpPerspective(frame, canvas_H, canvas_size)
        source_mask = np.full(frame.shape[:2], 255, dtype=np.uint8)
        warped_mask = cv2.warpPerspective(
            source_mask, canvas_H, canvas_size, flags=cv2.INTER_NEAREST
        )
        new_valid = warped_mask > 0
        if panorama is None:
            panorama = warped
            valid_canvas = new_valid
            continue

        existing_mask = valid_canvas.astype(np.uint8) * 255
        new_mask = new_valid.astype(np.uint8) * 255
        distance_existing = cv2.distanceTransform(
            existing_mask, cv2.DIST_L2, 3
        )
        distance_new = cv2.distanceTransform(new_mask, cv2.DIST_L2, 3)

        overlap = valid_canvas & new_valid
        alpha_existing = np.zeros((canvas_height, canvas_width), dtype=np.float32)
        alpha_existing[valid_canvas & ~new_valid] = 1.0
        denominator = distance_existing + distance_new
        alpha_existing[overlap] = (
            distance_existing[overlap] / (denominator[overlap] + 1e-6)
        )
        panorama = laplacian_pyr_blend(
            panorama, warped, alpha_existing, levels=5
        )
        valid_canvas |= new_valid

    return panorama

def panorama_stitch(video_path: str | None = None) -> np.ndarray:
    """Build and return a panorama from the configured rotation video."""
    frames = _load_panorama_frames(video_path)
    return _stitch_panorama_frames(frames)

def compare_panorama_stitcher(
    video_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (project panorama, cv2.Stitcher panorama) to be able to compare qualitatively."""
    frames = _load_panorama_frames(video_path)
    project_panorama = _stitch_panorama_frames(frames)
    status, stitcher_panorama = cv2.Stitcher_create().stitch(frames)
    if status != cv2.Stitcher_OK or stitcher_panorama is None:
        raise RuntimeError(f"cv2.Stitcher comparison failed with status {status}.")
    return project_panorama, stitcher_panorama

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

def laplacian_pyr_blend(
    img_a: np.ndarray,
    img_b: np.ndarray,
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
    img_a = np.asarray(img_a)
    img_b = np.asarray(img_b)
    if img_a.ndim != 3 or img_a.shape[2] != 3:
        raise ValueError("img_A must have shape (H, W, 3).")
    if img_a.shape[0] == 0 or img_a.shape[1] == 0:
        raise ValueError("Images must have non-zero height and width.")
    if img_b.shape != img_a.shape:
        raise ValueError("img_A and img_B must have the same shape.")
    if not np.isfinite(img_a).all() or not np.isfinite(img_b).all():
        raise ValueError("Image values must be finite.")

    M = np.asarray(mask)
    integer_mask = np.issubdtype(M.dtype, np.integer)
    if M.ndim == 3 and M.shape[2] == 1:
        M = M[..., 0]
    if M.shape != img_a.shape[:2]:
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
    levels = min(int(levels), int(np.floor(np.log2(min(img_a.shape[:2])))))

    A = img_a.astype(np.float32)
    B = img_b.astype(np.float32)

    # Construct Gaussian pyramids for both images and the selection mask.
    gauss_a = [A]
    gauss_b = [B]
    gauss_m = [M]

    for _ in range(levels):
        gauss_a.append(cv2.pyrDown(gauss_a[-1]))
        gauss_b.append(cv2.pyrDown(gauss_b[-1]))
        gauss_m.append(cv2.pyrDown(gauss_m[-1]))

    # Construct the Laplacian pyramids.
    #
    # Each Laplacian level stores the detail lost when going from one
    # Gaussian level to the next. The final level stores the coarsest image.
    lap_a = []
    lap_b = []

    for level in range(levels):
        shape_a = (gauss_a[level].shape[1], gauss_a[level].shape[0])
        shape_b = (gauss_b[level].shape[1], gauss_b[level].shape[0])

        expanded_a = cv2.pyrUp(gauss_a[level + 1], dstsize=shape_a)
        expanded_b = cv2.pyrUp(gauss_b[level + 1], dstsize=shape_b)

        lap_a.append(gauss_a[level] - expanded_a)
        lap_b.append(gauss_b[level] - expanded_b)

    lap_a.append(gauss_a[-1])
    lap_b.append(gauss_b[-1])

    # Blend corresponding frequency bands using the mask at that scale.
    blended_lap = []

    # Mask is 2D (height, width, 1)
    for level in range(levels + 1):
        level_mask = gauss_m[level][..., None]  # H x W -> H x W x 1
        blended = level_mask*lap_a[level] + (1.0 - level_mask)*lap_b[level]
        blended_lap.append(blended)

    # Reconstruct the final image from coarse to fine.
    result = blended_lap[-1]

    for level in range(levels - 1, -1, -1):
        level_size = (blended_lap[level].shape[1], blended_lap[level].shape[0])
        result = cv2.pyrUp(result, dstsize=level_size) + blended_lap[level]

    return np.rint(np.clip(result, 0, 255)).astype(np.uint8)