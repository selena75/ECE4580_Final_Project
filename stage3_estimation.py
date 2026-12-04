# Stage 3: Robust two-view estimation
import numpy as np
import cv2
from stage2_features import features, match_descriptors
import csv
from pathlib import Path
from time import perf_counter
import matplotlib
import matplotlib.pyplot as plt
import config as c
from stage2_features import features, match_descriptors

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
    if not np.isfinite(w) or not 0 < w <= 1:
        raise ValueError("w must be a finite inlier ratio in (0, 1].")
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer.")
    if not np.isfinite(p) or not 0 < p < 1:
        raise ValueError("p must be a finite confidence in (0, 1).")

    success_probability = w**n
    if success_probability == 1:
        return 1
    return max(
        1,
        int(np.ceil(np.log1p(-p) / np.log1p(-success_probability))),
    )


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
        if not inliers.any():
            continue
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


def symmetric_epipolar_distance(F, pts1, pts2):
    """Return the symmetric pixel distance to the epipolar lines for paired points."""
    F = np.asarray(F, dtype=float)
    pts1 = np.asarray(pts1, dtype=float)
    pts2 = np.asarray(pts2, dtype=float)
    if F.shape != (3, 3):
        raise ValueError("F must have shape (3, 3).")
    if (pts1.ndim != 2 or pts2.ndim != 2
            or pts1.shape[1:] != (2,) or pts2.shape[1:] != (2,)):
        raise ValueError("pts1 and pts2 must have shape (N, 2).")
    if len(pts1) != len(pts2):
        raise ValueError("pts1 and pts2 must contain the same number of points.")
    if not np.isfinite(F).all() or not np.isfinite(pts1).all() or not np.isfinite(pts2).all():
        raise ValueError("F and point coordinates must be finite.")

    x1 = np.column_stack((pts1, np.ones(len(pts1))))
    x2 = np.column_stack((pts2, np.ones(len(pts2))))
    lines2 = x1 @ F.T
    lines1 = x2 @ F
    residual = np.einsum("ij,ij->i", x2, lines2)
    norm1 = np.linalg.norm(lines1[:, :2], axis=1)
    norm2 = np.linalg.norm(lines2[:, :2], axis=1)
    distance = np.full(len(pts1), np.inf)
    valid = (norm1 > np.finfo(float).eps) & (norm2 > np.finfo(float).eps)
    distance[valid] = np.sqrt(
        (residual[valid] / norm1[valid]) ** 2
        + (residual[valid] / norm2[valid]) ** 2
    )
    return distance


def ransac_fundamental(
    pts1, pts2, thresh=3.0, iters=2000, seed=0, confidence=0.99,
):
    """Estimate F with adaptive 8-point RANSAC; return (F, inlier_mask)."""
    pts1 = np.asarray(pts1, dtype=float)
    pts2 = np.asarray(pts2, dtype=float)
    if (pts1.ndim != 2 or pts2.ndim != 2
            or pts1.shape[1:] != (2,) or pts2.shape[1:] != (2,)):
        raise ValueError("pts1 and pts2 must have shape (N, 2).")
    if len(pts1) != len(pts2) or len(pts1) < 8:
        raise ValueError("At least eight paired points are required.")
    if not np.isfinite(pts1).all() or not np.isfinite(pts2).all():
        raise ValueError("Point coordinates must be finite.")
    if thresh <= 0 or iters < 1 or not 0 < confidence < 1:
        raise ValueError("thresh, iters, and confidence must be valid positive values.")

    rng = np.random.default_rng(seed)
    best_mask = np.zeros(len(pts1), dtype=bool)
    best_error = np.inf
    iteration_limit = iters
    for iteration in range(iters):
        if iteration >= iteration_limit:
            break
        sample = rng.choice(len(pts1), 8, replace=False)
        try:
            candidate = eight_point_normalized(pts1[sample], pts2[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue

        errors = symmetric_epipolar_distance(candidate, pts1, pts2)
        inliers = errors <= thresh
        if not inliers.any():
            continue
        error = errors[inliers].sum()
        if inliers.sum() > best_mask.sum() or (
            inliers.sum() == best_mask.sum() and error < best_error
        ):
            best_mask = inliers
            best_error = error
            required_iters = compute_iter_count(
                float(inliers.mean()), 8, p=confidence
            )
            iteration_limit = min(
                iteration_limit, max(iteration + 1, required_iters)
            )

    if best_mask.sum() < 8:
        raise ValueError("RANSAC could not find a valid fundamental matrix.")

    F = eight_point_normalized(pts1[best_mask], pts2[best_mask])
    errors = symmetric_epipolar_distance(F, pts1, pts2)
    inliers = errors <= thresh
    if inliers.sum() < 8:
        raise ValueError("Fundamental-matrix refit has fewer than eight inliers.")
    F = eight_point_normalized(pts1[inliers], pts2[inliers])
    inliers = symmetric_epipolar_distance(F, pts1, pts2) <= thresh
    if inliers.sum() < 8:
        raise ValueError("Final fundamental-matrix fit has fewer than eight inliers.")
    return F, inliers


def _prepare_panorama_frames(frames):
    if len(frames) < 2:
        raise ValueError("At least two frames are required to make a panorama.")

    prepared = []
    for frame in frames:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Panorama frames must be color images with 3 channels.")
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / width, 360 / height)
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


# TODO: note that these can also be used instead of cv2.warpPerspective
def bilinear_sample(img, x, y):
    """Sample a grayscale or color image at floating-point pixel coordinates."""
    img = np.asarray(img, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if img.ndim not in (2, 3) or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError("img must be a non-empty 2D or 3D image.")
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")

    height, width = img.shape[:2]
    valid = (
        np.isfinite(x) & np.isfinite(y)
        & (x >= 0) & (x <= width - 1)
        & (y >= 0) & (y <= height - 1)
    )
    safe_x = np.where(valid, x, 0)
    safe_y = np.where(valid, y, 0)
    x0 = np.floor(safe_x).astype(int)
    y0 = np.floor(safe_y).astype(int)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    dx = safe_x - x0
    dy = safe_y - y0
    if img.ndim == 3:
        dx = dx[..., None]
        dy = dy[..., None]

    values = (
        (1 - dx) * (1 - dy) * img[y0, x0]
        + dx * (1 - dy) * img[y0, x1]
        + (1 - dx) * dy * img[y1, x0]
        + dx * dy * img[y1, x1]
    )
    values = np.where(valid[..., None] if img.ndim == 3 else valid, values, 0.0)
    return values, valid


# TODO: note that these can also be used instead of cv2.warpPerspective
def warp_homography(img, H, out_shape):
    """Inverse-warp img by H onto an output of shape (height, width)."""
    img = np.asarray(img, dtype=float)
    H = np.asarray(H, dtype=float)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError("H must be a finite 3-by-3 matrix.")
    if len(out_shape) != 2:
        raise ValueError("out_shape must be (height, width).")
    out_height, out_width = out_shape
    if out_height <= 0 or out_width <= 0:
        raise ValueError("Output dimensions must be positive.")
    if img.ndim not in (2, 3) or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError("img must be a non-empty 2D or 3D image.")

    yy, xx = np.indices((out_height, out_width), dtype=float)
    output_points = np.stack(
        (xx.ravel(), yy.ravel(), np.ones(out_height * out_width))
    )
    source_points = np.linalg.inv(H) @ output_points
    denominator = source_points[2]
    finite = np.isfinite(source_points).all(axis=0) & (
        np.abs(denominator) > np.finfo(float).eps
    )
    source_x = np.full(denominator.shape, np.nan)
    source_y = np.full(denominator.shape, np.nan)
    source_x[finite] = source_points[0, finite] / denominator[finite]
    source_y[finite] = source_points[1, finite] / denominator[finite]
    sampled, valid = bilinear_sample(
        img, source_x.reshape(out_height, out_width),
        source_y.reshape(out_height, out_width),
    )
    valid &= finite.reshape(out_height, out_width)
    return sampled, valid


# TODO: note that these can also be used instead of cv2.warpPerspective
def canvas_for(items):
    """Return canvas shape and translation for (image_shape, homography) items."""
    if not items:
        raise ValueError("items must contain at least one image.")
    corners_all = []
    for (height, width), H in items:
        H = np.asarray(H, dtype=float)
        if H.shape != (3, 3) or not np.isfinite(H).all():
            raise ValueError("Each homography must be a finite 3-by-3 matrix.")
        corners = np.array([
            [0, 0, 1],
            [width - 1, 0, 1],
            [0, height - 1, 1],
            [width - 1, height - 1, 1],
        ], dtype=float).T
        warped = H @ corners
        denominator = warped[2]
        if np.any(np.abs(denominator) <= np.finfo(float).eps):
            raise ValueError("A transformed image corner lies at infinity.")
        projected = (warped[:2] / denominator).T
        if not np.isfinite(projected).all():
            raise ValueError("Transformed image corners must be finite.")
        corners_all.append(projected)

    corners_all = np.vstack(corners_all)
    min_xy = np.floor(corners_all.min(axis=0)).astype(int)
    max_xy = np.ceil(corners_all.max(axis=0)).astype(int)
    canvas_width, canvas_height = max_xy - min_xy + 1
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("Estimated panorama canvas is empty.")
    translation = np.array([
        [1.0, 0.0, -min_xy[0]],
        [0.0, 1.0, -min_xy[1]],
        [0.0, 0.0, 1.0],
    ])
    return (int(canvas_height), int(canvas_width)), translation


# TODO: note that these can also be used instead of cv2.warpPerspective
def feather_blend(imgs, masks):
    """Composite warped images using distance-to-boundary feather weights."""
    if not imgs or len(imgs) != len(masks):
        raise ValueError("imgs and masks must have the same nonzero length.")
    images = [np.asarray(img, dtype=float) for img in imgs]
    valid_masks = [np.asarray(mask, dtype=bool) for mask in masks]
    shape = images[0].shape
    if any(img.shape != shape for img in images):
        raise ValueError("All images must have the same shape.")
    if any(mask.shape != shape[:2] for mask in valid_masks):
        raise ValueError("Each mask must match the image height and width.")

    weights = []
    for mask in valid_masks:
        if mask.all():
            weight = np.ones(mask.shape, dtype=float)
        else:
            weight = cv2.distanceTransform(
                mask.astype(np.uint8), cv2.DIST_L2, 3
            )
        weights.append(weight * mask)
    weights = np.stack(weights)
    expanded_weights = weights[..., None] if len(shape) == 3 else weights
    numerator = np.sum(expanded_weights * np.stack(images), axis=0)
    denominator = weights.sum(axis=0)
    denominator_safe = np.where(denominator > 0, denominator, 1)
    if len(shape) == 3:
        denominator_safe = denominator_safe[..., None]
    blended = numerator / denominator_safe
    blended[denominator == 0] = 0
    return blended


def _cylindrical_warp_frames(frames):
    """Undistort and cylindrical-project frames using the calibrated intrinsics."""
    import config as c

    calibration_path = c.OUTPUT / "stage1" / "calibration.npz"
    if not calibration_path.is_file():
        calibration_path = c.OUTPUT / "calibration.npz"
    if not calibration_path.is_file():
        raise FileNotFoundError(
            "Stage 1 calibration is required for cylindrical panorama projection."
        )

    with np.load(calibration_path) as calibration:
        K = np.asarray(calibration["K"], dtype=float)
        distortion = np.asarray(calibration["dist"], dtype=float).ravel()
        calibration_width, calibration_height = calibration["size"]

    height, width = frames[0].shape[:2]
    scale = np.diag([
        width / calibration_width,
        height / calibration_height,
        1.0,
    ])
    K = scale @ K
    distortion = np.pad(distortion[:2], (0, 3))
    frames = [cv2.undistort(frame, K, distortion) for frame in frames]

    focal = float(K[0, 0])
    center_x = float(K[0, 2])
    center_y = float(K[1, 2])
    edge_x = np.arange(width, dtype=float)
    edge_y = np.arange(height, dtype=float)
    boundary = np.concatenate((
        np.column_stack((edge_x, np.zeros(width))),
        np.column_stack((edge_x, np.full(width, height - 1.0))),
        np.column_stack((np.zeros(height), edge_y)),
        np.column_stack((np.full(height, width - 1.0), edge_y)),
    ))
    normalized_x = (boundary[:, 0] - center_x) / focal
    cylindrical_x = focal * np.arctan(normalized_x) + center_x
    cylindrical_y = (
        (boundary[:, 1] - center_y) / np.sqrt(1.0 + normalized_x**2)
        + center_y
    )
    min_x = int(np.floor(cylindrical_x.min()))
    max_x = int(np.ceil(cylindrical_x.max()))
    min_y = int(np.floor(cylindrical_y.min()))
    max_y = int(np.ceil(cylindrical_y.max()))

    output_width = max_x - min_x + 1
    output_height = max_y - min_y + 1
    output_x, output_y = np.meshgrid(
        np.arange(output_width, dtype=np.float32) + min_x,
        np.arange(output_height, dtype=np.float32) + min_y,
    )
    theta = (output_x - center_x) / focal
    tangent = np.tan(theta)
    map_x = (focal * tangent + center_x).astype(np.float32)
    map_y = (
        (output_y - center_y) * np.sqrt(1.0 + tangent**2) + center_y
    ).astype(np.float32)
    source_mask = np.full((height, width), 255, dtype=np.uint8)

    warped_frames = []
    valid_masks = []
    for frame in frames:
        warped_frames.append(cv2.remap(
            frame, map_x, map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        ))
        warped_mask = cv2.remap(
            source_mask, map_x, map_y, cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        valid_masks.append(warped_mask > 0)
    return warped_frames, valid_masks


def _stitch_panorama_frames(frames):
    frames = _prepare_panorama_frames(frames)
    frames, frame_masks = _cylindrical_warp_frames(frames)
    gray_frames = [
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames
    ]
    feature_data = [
        features(frame, "Harris", max_points=800) for frame in gray_frames
    ]

    match_edges = []
    match_window = 3
    for first in range(len(frames)):
        for second in range(first + 1, min(len(frames), first + match_window + 1)):
            points_first, desc_first = feature_data[first]
            points_second, desc_second = feature_data[second]
            matches = match_descriptors(
                desc_first, desc_second, "Harris", ratio=0.75
            )
            if len(matches) < 8:
                if second == first + 1:
                    raise ValueError(
                        f"Only {len(matches)} matches between panorama frames "
                        f"{first} and {second}; need at least 8."
                    )
                continue

            offsets = points_first[matches[:, 0]] - points_second[matches[:, 1]]
            shift = np.median(offsets, axis=0)
            inliers = np.linalg.norm(offsets - shift, axis=1) <= 3.0
            if inliers.sum() < 8:
                shift = np.median(offsets[inliers], axis=0) if inliers.any() else shift
                inliers = np.linalg.norm(offsets - shift, axis=1) <= 3.0
            if inliers.sum() < 8:
                if second == first + 1:
                    raise ValueError(
                        f"Only {int(inliers.sum())} translation inliers between "
                        f"panorama frames {first} and {second}."
                    )
                continue
            match_edges.append((first, second, shift, int(inliers.sum())))

    if not match_edges:
        raise ValueError("No reliable feature matches found for panorama alignment.")

    anchor = len(frames) // 2
    variable_frames = [i for i in range(len(frames)) if i != anchor]
    frame_to_variable = {frame: i for i, frame in enumerate(variable_frames)}
    A = np.zeros((len(match_edges), len(variable_frames)), dtype=float)
    shifts = np.zeros((len(match_edges), 2), dtype=float)
    weights = np.zeros(len(match_edges), dtype=float)
    for edge_index, (first, second, shift, inlier_count) in enumerate(match_edges):
        if first != anchor:
            A[edge_index, frame_to_variable[first]] -= 1.0
        if second != anchor:
            A[edge_index, frame_to_variable[second]] += 1.0
        shifts[edge_index] = shift
        weights[edge_index] = np.sqrt(inlier_count)

    weighted_A = A * weights[:, None]
    weighted_shifts = shifts * weights[:, None]
    positions, _, rank, _ = np.linalg.lstsq(
        weighted_A, weighted_shifts, rcond=None
    )
    if rank < len(variable_frames):
        raise ValueError("Panorama frame-alignment graph is disconnected.")

    frame_positions = np.zeros((len(frames), 2), dtype=float)
    frame_positions[variable_frames] = positions
    corners = np.array([
        [0.0, 0.0],
        [frames[0].shape[1] - 1.0, 0.0],
        [frames[0].shape[1] - 1.0, frames[0].shape[0] - 1.0],
        [0.0, frames[0].shape[0] - 1.0],
    ])
    all_corners = np.concatenate([
        corners + position for position in frame_positions
    ])
    min_xy = np.floor(all_corners.min(axis=0)).astype(int)
    max_xy = np.ceil(all_corners.max(axis=0)).astype(int)
    canvas_width, canvas_height = max_xy - min_xy + 1
    if (canvas_width <= 0 or canvas_height <= 0
            or canvas_width * canvas_height > 20_000_000):
        raise ValueError("Estimated panorama canvas is empty or too large.")

    canvas_size = (int(canvas_width), int(canvas_height))
    panorama = None
    valid_canvas = np.zeros((canvas_height, canvas_width), dtype=bool)
    for frame, frame_mask, position in zip(frames, frame_masks, frame_positions):
        transform = np.array([
            [1.0, 0.0, position[0] - min_xy[0]],
            [0.0, 1.0, position[1] - min_xy[1]],
            [0.0, 0.0, 1.0],
        ])
        warped = cv2.warpPerspective(frame, transform, canvas_size)
        warped_mask = cv2.warpPerspective(
            frame_mask.astype(np.uint8) * 255,
            transform,
            canvas_size,
            flags=cv2.INTER_NEAREST,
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


def run_stage3(
    frames,
    ids,
    label,
    output=c.OUTPUT / 'stage3',
    ratio=0.75,
    rotation_video_path=None,
    include_panorama=True,
    stage2_pair_data=None, # If stage 2 has already done feature extraction + adjacent frame matching
):
    """Run Stage 3 estimators and save threshold-sensitivity and panorama reports."""

    matplotlib.use("Agg", force=True)

    start = perf_counter()
    if len(frames) < 2:
        raise ValueError("Stage 3 needs at least two frames.")
    if len(ids) != len(frames):
        raise ValueError("ids must contain one entry per frame.")
    if not 0 < ratio < 1:
        raise ValueError("ratio must be between 0 and 1.")

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    methods = ("Harris", "SIFT", "ORB")
    thresholds = (1.0, 2.0, 3.0, 4.0, 5.0, 8.0)
    max_iterations = 2000
    confidence = 0.99
    matched_pairs = []
    if stage2_pair_data is None:
        feature_cache = {
            method: [features(frame, method) for frame in frames]
            for method in methods
        }
        for method in methods:
            data = feature_cache[method]
            for index in range(len(frames) - 1):
                points1, descriptors1 = data[index]
                points2, descriptors2 = data[index + 1]
                matches = match_descriptors(
                    descriptors1, descriptors2, method, ratio=ratio
                )
                matched_pairs.append({
                    "method": method,
                    "index": index,
                    "points1": points1,
                    "points2": points2,
                    "matches": matches,
                })
    else:
        for method in methods:
            if method not in stage2_pair_data:
                raise ValueError(f"Stage 2 pair data is missing {method} matches.")
            pairs = stage2_pair_data[method]
            if len(pairs) != len(frames) - 1:
                raise ValueError(
                    f"Stage 2 {method} pair data does not match the frame count."
                )
            for index, pair in enumerate(pairs):
                if pair["i"] != index or pair["j"] != index + 1:
                    raise ValueError(
                        f"Stage 2 {method} pairs must be adjacent and ordered."
                    )
                matched_pairs.append({
                    "method": method,
                    "index": index,
                    "points1": pair["points1"],
                    "points2": pair["points2"],
                    "matches": pair["matches"],
                })

    pair_rows = []
    fundamental_fits = []
    sweep_pair = max(matched_pairs, key=lambda pair: len(pair["matches"]))

    for pair in matched_pairs:
        method = pair["method"]
        index = pair["index"]
        points1 = pair["points1"]
        points2 = pair["points2"]
        matches = pair["matches"]
        matched1 = points1[matches[:, 0]]
        matched2 = points2[matches[:, 1]]
        row = {
            "method": method,
            "frame1": ids[index],
            "frame2": ids[index + 1],
            "putative_matches": len(matches),
            "homography_inliers": "",
            "homography_inlier_ratio": "",
            "homography_mean_error_px": "",
            "homography_required_iterations": "",
            "homography_status": "",
            "fundamental_inliers": "",
            "fundamental_inlier_ratio": "",
            "fundamental_mean_symmetric_epipolar_distance_px": "",
            "fundamental_required_iterations": "",
            "fundamental_status": "",
        }

        if len(matches) >= 4:
            try:
                H, h_inliers = ransac_homography(
                    matched1, matched2, thresh=3.0, iters=max_iterations
                )
                projected, valid = _project_homography(matched1, H)
                h_errors = np.full(len(matches), np.inf)
                h_errors[valid] = np.linalg.norm(
                    projected[valid] - matched2[valid], axis=1
                )
                h_inliers = h_errors <= 3.0
                h_ratio = float(h_inliers.mean())
                row.update({
                    "homography_inliers": int(h_inliers.sum()),
                    "homography_inlier_ratio": h_ratio,
                    "homography_mean_error_px": float(h_errors[h_inliers].mean()),
                    "homography_required_iterations": compute_iter_count(
                        h_ratio, 4, p=confidence
                    ),
                    "homography_status": "ok",
                })
            except (ValueError, np.linalg.LinAlgError) as exc:
                row["homography_status"] = str(exc)
        else:
            row["homography_status"] = "fewer than four putative matches"

        if len(matches) >= 8:
            try:
                F, f_inliers = ransac_fundamental(
                    matched1,
                    matched2,
                    thresh=3.0,
                    iters=max_iterations,
                    seed=index,
                    confidence=confidence,
                )
                f_errors = symmetric_epipolar_distance(F, matched1, matched2)
                f_inliers = f_errors <= 3.0
                f_ratio = float(f_inliers.mean())
                mean_f_error = float(f_errors[f_inliers].mean())
                row.update({
                    "fundamental_inliers": int(f_inliers.sum()),
                    "fundamental_inlier_ratio": f_ratio,
                    "fundamental_mean_symmetric_epipolar_distance_px": mean_f_error,
                    "fundamental_required_iterations": compute_iter_count(
                        f_ratio, 8, p=confidence
                    ),
                    "fundamental_status": "ok",
                })
                fundamental_fits.append({
                    "method": method,
                    "frame1": ids[index],
                    "frame2": ids[index + 1],
                    "putative_matches": len(matches),
                    "inliers": int(f_inliers.sum()),
                    "inlier_ratio": f_ratio,
                    "mean_error": mean_f_error,
                })
            except (ValueError, np.linalg.LinAlgError) as exc:
                row["fundamental_status"] = str(exc)
        else:
            row["fundamental_status"] = "fewer than eight putative matches"
        pair_rows.append(row)

    pair_path = out / f"{label}_stage3_pairs.csv"
    with pair_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=pair_rows[0].keys())
        writer.writeheader()
        writer.writerows(pair_rows)

    if len(sweep_pair["matches"]) < 8:
        raise ValueError(
            "No adjacent pair has enough matches for the Stage 3 threshold sweep."
        )
    index = sweep_pair["index"]
    matched1 = sweep_pair["points1"][sweep_pair["matches"][:, 0]]
    matched2 = sweep_pair["points2"][sweep_pair["matches"][:, 1]]
    sweep_rows = []
    for threshold in thresholds:
        try:
            H, h_inliers = ransac_homography(
                matched1, matched2, thresh=threshold, iters=max_iterations
            )
            projected, valid = _project_homography(matched1, H)
            h_errors = np.full(len(matched1), np.inf)
            h_errors[valid] = np.linalg.norm(
                projected[valid] - matched2[valid], axis=1
            )
            h_inliers = h_errors <= threshold
            sweep_rows.append({
                "method": sweep_pair["method"],
                "frame1": ids[index],
                "frame2": ids[index + 1],
                "model": "homography",
                "threshold_px": threshold,
                "inlier_count": int(h_inliers.sum()),
                "inlier_ratio": float(h_inliers.mean()),
                "mean_inlier_error_px": float(h_errors[h_inliers].mean()),
                "sample_size": 4,
                "confidence": confidence,
                "required_iterations": compute_iter_count(
                    float(h_inliers.mean()), 4, p=confidence
                ),
                "iteration_cap": max_iterations,
                "status": "ok",
            })
        except (ValueError, np.linalg.LinAlgError) as exc:
            sweep_rows.append({
                "method": sweep_pair["method"],
                "frame1": ids[index],
                "frame2": ids[index + 1],
                "model": "homography",
                "threshold_px": threshold,
                "inlier_count": "",
                "inlier_ratio": "",
                "mean_inlier_error_px": "",
                "sample_size": 4,
                "confidence": confidence,
                "required_iterations": "",
                "iteration_cap": max_iterations,
                "status": str(exc),
            })

        try:
            F, f_inliers = ransac_fundamental(
                matched1,
                matched2,
                thresh=threshold,
                iters=max_iterations,
                seed=index,
                confidence=confidence,
            )
            f_errors = symmetric_epipolar_distance(F, matched1, matched2)
            f_inliers = f_errors <= threshold
            sweep_rows.append({
                "method": sweep_pair["method"],
                "frame1": ids[index],
                "frame2": ids[index + 1],
                "model": "fundamental",
                "threshold_px": threshold,
                "inlier_count": int(f_inliers.sum()),
                "inlier_ratio": float(f_inliers.mean()),
                "mean_inlier_error_px": float(f_errors[f_inliers].mean()),
                "sample_size": 8,
                "confidence": confidence,
                "required_iterations": compute_iter_count(
                    float(f_inliers.mean()), 8, p=confidence
                ),
                "iteration_cap": max_iterations,
                "status": "ok",
            })
        except (ValueError, np.linalg.LinAlgError) as exc:
            sweep_rows.append({
                "method": sweep_pair["method"],
                "frame1": ids[index],
                "frame2": ids[index + 1],
                "model": "fundamental",
                "threshold_px": threshold,
                "inlier_count": "",
                "inlier_ratio": "",
                "mean_inlier_error_px": "",
                "sample_size": 8,
                "confidence": confidence,
                "required_iterations": "",
                "iteration_cap": max_iterations,
                "status": str(exc),
            })

    sweep_path = out / f"{label}_stage3_threshold_sweep.csv"
    with sweep_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sweep_rows[0].keys())
        writer.writeheader()
        writer.writerows(sweep_rows)

    figure, (count_axis, error_axis) = plt.subplots(2, 1, figsize=(8, 8))
    for model in ("homography", "fundamental"):
        model_rows = [
            row for row in sweep_rows
            if row["model"] == model and row["status"] == "ok"
        ]
        if model_rows:
            x = [row["threshold_px"] for row in model_rows]
            count_axis.plot(
                x, [row["inlier_count"] for row in model_rows],
                marker="o", label=model,
            )
            error_axis.plot(
                x, [row["mean_inlier_error_px"] for row in model_rows],
                marker="o", label=model,
            )
    count_axis.set_ylabel("Inlier count")
    error_axis.set_ylabel("Mean inlier model error (pixels)")
    error_axis.set_xlabel("RANSAC pixel threshold")
    count_axis.legend()
    error_axis.legend()
    figure.suptitle(
        f"Stage 3 threshold sensitivity: {sweep_pair['method']} "
        f"frames {ids[index]}-{ids[index + 1]}"
    )
    figure.tight_layout()
    sweep_figure_path = out / f"{label}_stage3_threshold_sweep.png"
    figure.savefig(sweep_figure_path, dpi=160)
    plt.close(figure)

    if not fundamental_fits:
        raise ValueError(
            f"No valid fundamental-matrix fit was found; see {pair_path} for pair statuses."
        )
    best_fit = max(fundamental_fits, key=lambda fit: fit["inliers"])
    with (out / f"{label}_stage3_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=best_fit.keys())
        writer.writeheader()
        writer.writerow(best_fit)

    for method in methods:
        method_rows = [
            row for row in pair_rows
            if row["method"] == method and row["fundamental_inlier_ratio"] != ""
        ]
        if method_rows:
            mean_ratio = np.mean([
                row["fundamental_inlier_ratio"] for row in method_rows
            ])
            print(f"{method} mean fundamental inlier ratio: {mean_ratio:.3f}")
    print(
        "Final F:",
        best_fit["method"],
        f"frames {best_fit['frame1']}-{best_fit['frame2']},",
        f"{best_fit['inliers']}/{best_fit['putative_matches']} inliers,",
        f"mean symmetric epipolar distance "
        f"{best_fit['mean_error']:.3f} px",
    )
    print(
        f"RANSAC uses N=ceil(log(1-p)/log(1-w^n)) with p={confidence}; "
        f"the required iteration counts and {max_iterations}-iteration cap "
        "are recorded in the CSV reports."
    )

    if include_panorama:
        project_panorama, stitcher_panorama = compare_panorama_stitcher(
            rotation_video_path
        )
        project_path = out / f"{label}_stage3_panorama.png"
        stitcher_path = out / f"{label}_stage3_opencv_stitcher.png"
        if not cv2.imwrite(str(project_path), project_panorama):
            raise OSError(f"Could not write panorama image: {project_path}")
        if not cv2.imwrite(str(stitcher_path), stitcher_panorama):
            raise OSError(f"Could not write comparison image: {stitcher_path}")

        figure, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].imshow(cv2.cvtColor(project_panorama, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Project panorama")
        axes[1].imshow(cv2.cvtColor(stitcher_panorama, cv2.COLOR_BGR2RGB))
        axes[1].set_title("OpenCV Stitcher")
        for axis in axes:
            axis.axis("off")
        figure.tight_layout()
        comparison_path = out / f"{label}_stage3_panorama_comparison.png"
        figure.savefig(comparison_path, dpi=160)
        plt.close(figure)
        print("Panorama and qualitative OpenCV comparison saved to", comparison_path)

    print("Stage 3 seconds:", perf_counter() - start)
    return {
        "pairs": pair_rows,
        "threshold_sweep": sweep_rows,
        "summary": best_fit,
    }