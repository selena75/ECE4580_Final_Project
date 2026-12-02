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

""" Minimal solver 1: 4-point DLT for a homography H """
def dlt_homography(src, dst, normalize=True):
    """Homography H (3x3, H[2,2] = 1) with dst ~ H src, from N >= 4 correspondences (N, 2) each."""
    # Copied and modified from lecture 14 notebook
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)

    # Only accept any N >= 4
    if src.shape[0] < 4 or dst.shape[0] < 4:
        raise ValueError("At least 4 point correspondences are required.")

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
        
    _, _, Vt = np.linalg.svd(np.array(A))
    Hn = Vt[-1].reshape(3, 3)
    
    if normalize:
        H = np.linalg.inv(Td) @ Hn @ Ts                 # denormalize
    else:
        H = Hn
        
    return H/H[2, 2]

def four_point_dlt():

""" Minimal solver 2: Normalized 8-point algorithm for fundamental matrix F (with rank-2 enforcement) """
def normalize_pts(p):
    """Hartley normalization. Returns (p_n, T) with p_n = T applied to p; mean of p_n is 0, mean distance from origin sqrt(2)."""
    # Copied from lecture 14 notebook
    c = p.mean(0)
    d = np.sqrt(((p - c)**2).sum(1)).mean()
    s = np.sqrt(2)/d
    T = np.array([[s, 0, -s*c[0]], [0, s, -s*c[1]], [0, 0, 1]])
    ph = np.column_stack([p, np.ones(len(p))]) @ T.T
    return ph[:, :2], T

def eight_point_normalized():