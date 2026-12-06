# Stage 4: Camera calibration
import csv
import json
import numpy as np
from pathlib import Path
from time import perf_counter
import matplotlib
import matplotlib.pyplot as plt
from stage2_features import features, match_descriptors
from stage3_estimation import ransac_fundamental, symmetric_epipolar_distance

import config as c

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
    P2 = K @ np.hstack([R, t[:, None]])
    X = refine_points(P1, P2, x1, x2, reconstructions[best])
    return R, t, X, counts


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


def run_stage4(
    frames,
    ids,
    K,
    label,
    output=c.OUTPUT / "stage4",
    stage2_pair_data=None,
    threshold=3.0,
):
    """Run two-view reconstruction and save the required Stage 4 reports."""
    matplotlib.use("Agg", force=True)

    start = perf_counter()
    K = np.asarray(K, dtype=float)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("K must be a finite 3-by-3 camera matrix.")
    if len(frames) < 2 or len(ids) != len(frames):
        raise ValueError("Stage 4 needs at least two frames and one ID per frame.")
    if threshold <= 0:
        raise ValueError("threshold must be positive.")

    methods = ("Harris", "SIFT", "ORB")
    if stage2_pair_data is None:
        feature_data = {
            method: [features(frame, method) for frame in frames]
            for method in methods
        }
        stage2_pair_data = {}
        for method in methods:
            pairs = []
            for index in range(len(frames) - 1):
                points1, descriptors1 = feature_data[method][index]
                points2, descriptors2 = feature_data[method][index + 1]
                pairs.append({
                    "i": index,
                    "j": index + 1,
                    "points1": points1,
                    "points2": points2,
                    "matches": match_descriptors(
                        descriptors1, descriptors2, method
                    ),
                })
            stage2_pair_data[method] = pairs

    candidate_fits = []
    failures = []
    for method in methods:
        if method not in stage2_pair_data:
            raise ValueError(f"Stage 2 pair data is missing {method} matches.")
        pairs = stage2_pair_data[method]
        if len(pairs) != len(frames) - 1:
            raise ValueError(
                f"Stage 2 {method} pair data does not match the frame count."
            )
        for pair in pairs:
            index = pair["i"]
            if pair["j"] != index + 1 or not 0 <= index < len(frames) - 1:
                raise ValueError(f"Stage 2 {method} pairs must be adjacent.")
            matches = np.asarray(pair["matches"], dtype=int)
            if matches.ndim != 2 or matches.shape[1:] != (2,) or len(matches) < 8:
                continue
            points1 = np.asarray(pair["points1"], dtype=float)
            points2 = np.asarray(pair["points2"], dtype=float)
            if (matches.min() < 0 or matches[:, 0].max() >= len(points1)
                    or matches[:, 1].max() >= len(points2)):
                raise ValueError(f"Stage 2 {method} match indices are invalid.")
            matched1 = points1[matches[:, 0]]
            matched2 = points2[matches[:, 1]]
            try:
                F, inliers = ransac_fundamental(
                    matched1, matched2, thresh=threshold, seed=index
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                failures.append(f"{method} frames {ids[index]}-{ids[index + 1]}: {exc}")
                continue
            distances = symmetric_epipolar_distance(F, matched1, matched2)
            mean_distance = float(distances[inliers].mean())
            candidate_fits.append({
                "method": method,
                "index": index,
                "frame1": ids[index],
                "frame2": ids[index + 1],
                "points1": matched1[inliers],
                "points2": matched2[inliers],
                "inlier_matches": matches[inliers],
                "F": F,
                "matches": int(len(matches)),
                "inliers": int(inliers.sum()),
                "inlier_ratio": float(inliers.mean()),
                "mean_symmetric_epipolar_distance": mean_distance,
            })

    if not candidate_fits:
        detail = "; ".join(failures[:5]) if failures else "no pair had eight matches"
        raise ValueError(f"Stage 4 could not estimate a fundamental matrix: {detail}")
    best = max(
        candidate_fits,
        key=lambda fit: (fit["inliers"], -fit["mean_symmetric_epipolar_distance"]),
    )
    essential_raw = essential_from_fundamental(best["F"], K)
    essential = project_essential(essential_raw)
    R, t, points_3d, front_counts = select_pose(
        essential, K, best["points1"], best["points2"]
    )

    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t[:, None]])

    def project_points(P, points):
        homogeneous = np.column_stack((points, np.ones(len(points))))
        projected = (P @ homogeneous.T).T
        valid = np.isfinite(projected).all(axis=1) & (
            np.abs(projected[:, 2]) > np.finfo(float).eps
        )
        image_points = np.full((len(points), 2), np.nan)
        image_points[valid] = projected[valid, :2] / projected[valid, 2, None]
        return image_points, valid

    depth2 = (R @ points_3d.T + t[:, None])[2]
    in_front = (points_3d[:, 2] > 0) & (depth2 > 0)
    if not in_front.any():
        raise ValueError("Selected pose has no refined points in front of both cameras.")
    square_mm = c.SQUARE_MM
    own_scale_reference = (
        f"use a known-distance checkerboard segment ({square_mm:g} mm per square) "
        "if the checkerboard is tracked in the reconstruction; otherwise, report "
        "the reconstruction scale as unknown."
        if square_mm is not None and square_mm > 0
        else "measure a checkerboard square and use its known spacing if it is "
        "tracked in the reconstruction; otherwise, report the scale as unknown."
    )
    visible_points = points_3d[in_front]
    projected1, valid1 = project_points(P1, visible_points)
    projected2, valid2 = project_points(P2, visible_points)
    valid = valid1 & valid2
    if not valid.any():
        raise ValueError("Could not project the refined points into both views.")
    reprojection_error1 = np.linalg.norm(
        projected1[valid] - best["points1"][in_front][valid], axis=1
    )
    reprojection_error2 = np.linalg.norm(
        projected2[valid] - best["points2"][in_front][valid], axis=1
    )
    mean_error1 = float(reprojection_error1.mean())
    mean_error2 = float(reprojection_error2.mean())

    out = Path(output) / str(label)
    out.mkdir(parents=True, exist_ok=True)
    candidates = decompose_essential(essential)
    candidate_rows = []
    for candidate_index, ((candidate_R, candidate_t), count) in enumerate(
        zip(candidates, front_counts), start=1
    ):
        candidate_rows.append({
            "candidate": candidate_index,
            "rotation": json.dumps(candidate_R.tolist()),
            "translation": json.dumps(candidate_t.tolist()),
            "det_rotation": float(np.linalg.det(candidate_R)),
            "points_in_front_of_both_cameras": count,
            "selected": bool(
                np.allclose(candidate_R, R) and np.allclose(candidate_t, t)
            ),
        })
    with (out / "stage4_pose_candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=candidate_rows[0].keys())
        writer.writeheader()
        writer.writerows(candidate_rows)

    summary = {
        "label": label,
        "selected_method": best["method"],
        "frame1": best["frame1"],
        "frame2": best["frame2"],
        "putative_matches": best["matches"],
        "fundamental_inliers": best["inliers"],
        "fundamental_inlier_ratio": best["inlier_ratio"],
        "mean_symmetric_epipolar_distance_px": best[
            "mean_symmetric_epipolar_distance"
        ],
        "points_in_front_of_both_cameras": int(in_front.sum()),
        "mean_reprojection_error_view1_px": mean_error1,
        "mean_reprojection_error_view2_px": mean_error2,
        "scale_status": "up to unknown scale; unit translation used",
        "scale_reference": (
            own_scale_reference
            if label != "public"
            else "Monocular reconstruction has unknown scale; use ground-truth Sim(3) alignment."
        ),
    }
    with (out / "stage4_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)

    scale_text = (
        "A monocular two-view reconstruction is determined only up to a global "
        "scale: E fixes the direction of translation, not its magnitude. This "
        "run uses a unit-length translation and does not claim metric scale. "
        f"For own footage, {own_scale_reference} "
        "For public data, use a ground-truth similarity (Sim(3)) alignment."
    )
    (out / "stage4_scale_note.txt").write_text(scale_text + "\n")

    figure = plt.figure(figsize=(9, 7))
    axis = figure.add_subplot(111, projection="3d")
    plotted_points = visible_points
    if len(plotted_points) > 5000:
        sample = np.linspace(0, len(plotted_points) - 1, 5000).astype(int)
        plotted_points = plotted_points[sample]
    axis.scatter(
        plotted_points[:, 0], plotted_points[:, 1], plotted_points[:, 2],
        s=4, alpha=0.65, label="Triangulated points",
    )

    camera_centers = (np.zeros(3), -R.T @ t)
    camera_rotations = (np.eye(3), R)
    frustum_depth = max(
        0.1, 0.15 * float(np.median(np.linalg.norm(visible_points, axis=1)))
    )
    image_height, image_width = frames[0].shape[:2]
    image_corners = np.array([
        [0, 0, 1],
        [image_width - 1, 0, 1],
        [image_width - 1, image_height - 1, 1],
        [0, image_height - 1, 1],
    ], dtype=float).T
    rays_camera = np.linalg.inv(K) @ image_corners
    for camera_index, (center, rotation) in enumerate(
        zip(camera_centers, camera_rotations), start=1
    ):
        rays_world = rotation.T @ rays_camera
        rays_world /= np.linalg.norm(rays_world, axis=0, keepdims=True)
        corners_world = center[:, None] + frustum_depth * rays_world
        axis.scatter(*center, marker="^", s=55, label=f"Camera {camera_index}")
        for corner in range(4):
            next_corner = (corner + 1) % 4
            axis.plot(
                [center[0], corners_world[0, corner]],
                [center[1], corners_world[1, corner]],
                [center[2], corners_world[2, corner]],
                color=f"C{camera_index}",
            )
            axis.plot(
                [corners_world[0, corner], corners_world[0, next_corner]],
                [corners_world[1, corner], corners_world[1, next_corner]],
                [corners_world[2, corner], corners_world[2, next_corner]],
                color=f"C{camera_index}",
            )

    axis.set_title(f"Stage 4 sparse reconstruction: {label}")
    axis.set_xlabel("X (arbitrary units)")
    axis.set_ylabel("Y (arbitrary units)")
    axis.set_zlabel("Z (arbitrary units)")
    axis.legend()
    ranges = np.ptp(visible_points, axis=0)
    max_range = max(float(ranges.max()), 1e-6)
    centers = (visible_points.min(axis=0) + visible_points.max(axis=0)) / 2
    axis.set_xlim(centers[0] - max_range / 2, centers[0] + max_range / 2)
    axis.set_ylim(centers[1] - max_range / 2, centers[1] + max_range / 2)
    axis.set_zlim(centers[2] - max_range / 2, centers[2] + max_range / 2)
    figure.tight_layout()
    cloud_path = out / "stage4_sparse_cloud.png"
    figure.savefig(cloud_path, dpi=160)
    plt.close(figure)

    print(
        f"Stage 4 {label}: {best['method']} frames {best['frame1']}-{best['frame2']}, "
        f"{best['inliers']}/{best['matches']} F inliers; cheirality counts "
        f"{front_counts}; reprojection error {mean_error1:.3f}px / "
        f"{mean_error2:.3f}px."
    )
    print(scale_text)
    print("Stage 4 seconds:", perf_counter() - start)
    return {
        "summary": summary,
        "candidate_poses": candidate_rows,
        "seed_indices": (best["index"], best["index"] + 1),
        "inlier_matches": best["inlier_matches"],
        "R": R,
        "t": t,
        "points_3d": points_3d,
        "in_front": in_front,
    }