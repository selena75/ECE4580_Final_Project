# Stage 3: Robust two-view estimation
import numpy as np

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