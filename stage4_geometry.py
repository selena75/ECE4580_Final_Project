# Stage 4: Camera calibration
import numpy as np

# Stage 4
def essential_from_fundamental(F, K):
    """Conversion of fundamental matrix (F) into essential matrix (E) with E = K^T F K"""
    # Copied from Maika's HW5
    E = np.asarray(K, dtype=float).T @ np.asarray(F, dtype=float) @ np.asarray(K, dtype=float)
    return E

    
def project_essential(E):
    """E (essential matrix) projected onto the essential manifold (singular values 1, 1, 0)"""
    # Copied from Maika's HW5
    U, _, Vt = np.linalg.svd(E)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt


def decompose_essential(E):
    """The four-fold decomposition into (R, t), with t unit length and det R = +1, as a list [(R, t), (R, t), (R, t), (R, t)]."""
    # Copied from Maika's HW5
    U, _, Vt = np.linalg.svd(np.asarray(E, dtype=float))
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1, :] *= -1

    W = np.array([[0.0, -1.0, 0.0],
                  [1.0,  0.0, 0.0],
                  [0.0,  0.0, 1.0]])
    rotations = (U @ W @ Vt, U @ W.T @ Vt)
    t = U[:, 2]
    return [(R, direction * t) for R in rotations for direction in (1.0, -1.0)]


def select_pose(E, K, x1, x2):
    """Cheirality test over the four candidates. Returns (R, t, X, counts): the winning pose, its triangulated points (N, 3),
    and the list of in-front-of-both-cameras counts for all four candidates."""
    K = np.asarray(K, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])

    candidates = decompose_essential(E)
    counts = []
    reconstructions = []
    for R, t in candidates:
        P2 = K @ np.hstack([R, t[:, None]])
        X = triangulate_linear(P1, P2, x1, x2)
        depth2 = (R @ X.T + t[:, None])[2]
        in_front = (X[:, 2] > 0) & (depth2 > 0)
        counts.append(int(np.count_nonzero(in_front)))
        reconstructions.append(X)

    best = int(np.argmax(counts))
    R, t = candidates[best]
    return R, t, reconstructions[best], counts


def triangulate_linear(P1, P2, x1, x2):
    """DLT triangulation of N correspondences; returns (N, 3) world points."""
    # Referenced triangulate_dlt function from lecture 17
    out = []

    # Process one pair of corresponding image points at a time.
    for (u1, v1), (u2, v2) in zip(x1, x2):

        # P1[0], P1[1], and P1[2] are the three rows of P1.
        #
        # From u = (p1 @ Xh) / (p3 @ Xh), rearrange to obtain
        #     (u*p3 - p1) @ Xh = 0.
        # The vertical coordinate gives (v*p3 - p2) @ Xh = 0.
        #
        # Two constraints per camera produce this 4-by-4 matrix.
        A = np.array([
            u1 * P1[2] - P1[0],
            v1 * P1[2] - P1[1],
            u2 * P2[2] - P2[0],
            v2 * P2[2] - P2[1]
        ])

        # NumPy returns U, singular values, and V^T.
        # Singular values are ordered largest to smallest, so the
        # last row of V^T is the required right singular vector.
        _, _, Vt = np.linalg.svd(A)
        Xh = Vt[-1]

        # Dehomogenize [Xh, Yh, Zh, W] to [Xh/W, Yh/W, Zh/W].
        # This assumes W is nonzero; points at infinity require
        # separate handling in a general implementation.
        out.append(Xh[:3] / Xh[3])

    return np.array(out)


def refine_points(P1, P2, x1, x2, X0, iters=5):
    """Gauss-Newton refinement (nonlinear refinement) of each point on its two reprojection residuals, starting from X0 (N, 3). Returns (N, 3)."""
    P1 = np.asarray(P1, dtype=float)
    P2 = np.asarray(P2, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    X = np.asarray(X0, dtype=float).copy()

    for i in range(len(X)):
        for _ in range(iters):
            Xh = np.append(X[i], 1.0)
            residuals = []
            jacobians = []
            for P, observed in ((P1, x1[i]), (P2, x2[i])):
                q = P @ Xh
                c = q[2]
                projected = q[:2] / c
                J = (c * P[:2, :3] - q[:2, None] * P[2, :3]) / c**2
                residuals.append(projected - observed)
                jacobians.append(J)

            residual = np.concatenate(residuals)
            J = np.vstack(jacobians)
            X[i] += np.linalg.lstsq(J, -residual, rcond=None)[0]

    return X