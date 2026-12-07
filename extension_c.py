import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

# Replace descriptor matching between consecutive keyframes
# with the pyramidal Lucas–Kanade tracker from Lecture 15 / HW4
# that tracks Stage 2 keypoints frame to frame and hands tracks 
# to Stage 5.
#
# Track length, inlier ratio, and ATE when Stage 5 
# is fed by KLT tracks vs. descriptor matches; pyramid depth and 
# window-size sweeps; a failure analysis under fast motion.

def lucas_kanade(I1, I2, win_sigma=3.0, sigma=1.0, eig_min=1.0):
    """Dense LK flow. Returns (u, v, reliable, lam_min); flow is 0 where not reliable."""
    # Borrowed from Maika's HW4

    Ix, Iy, It = derivatives(I1, I2, sigma=sigma)

    # Gaussian-weighted local structure tensor
    Sxx = ndi.gaussian_filter(Ix * Ix, sigma=win_sigma)
    Sxy = ndi.gaussian_filter(Ix * Iy, sigma=win_sigma)
    Syy = ndi.gaussian_filter(Iy * Iy, sigma=win_sigma)

    Sxt = ndi.gaussian_filter(Ix * It, sigma=win_sigma)
    Syt = ndi.gaussian_filter(Iy * It, sigma=win_sigma)

    # Smallest eigenvalue of the 2x2 structure tensor
    trace = Sxx + Syy
    discriminant = np.sqrt(
        np.maximum((Sxx - Syy) ** 2 + 4.0 * Sxy ** 2, 0.0)
    )
    lam_min = 0.5 * (trace - discriminant)

    # Solve [Sxx Sxy; Sxy Syy] [u; v] = -[Sxt; Syt]
    det = Sxx * Syy - Sxy ** 2
    reliable = (lam_min >= eig_min) & (det > 1e-12)

    u = np.zeros_like(Ix)
    v = np.zeros_like(Iy)

    u[reliable] = (
        -Syy[reliable] * Sxt[reliable]
        + Sxy[reliable] * Syt[reliable]
    ) / det[reliable]

    v[reliable] = (
        Sxy[reliable] * Sxt[reliable]
        - Sxx[reliable] * Syt[reliable]
    ) / det[reliable]

    return u, v, reliable, lam_min

def derivatives(I1, I2, sigma=1.0):
    """Returns (Ix, Iy, It): Gaussian derivatives of the frame average and the smoothed temporal difference."""
    # Borrowed from Maika's HW4
    
    I1 = np.asarray(I1, dtype=float)
    I2 = np.asarray(I2, dtype=float)

    if I1.shape != I2.shape or I1.ndim != 2:
        raise ValueError("I1 and I2 must be same-sized grayscale images.")

    avg = 0.5 * (I1 + I2)

    Ix = ndi.gaussian_filter(avg, sigma=sigma, order=(0, 1))
    Iy = ndi.gaussian_filter(avg, sigma=sigma, order=(1, 0))
    It = ndi.gaussian_filter(I2 - I1, sigma=sigma)

    return Ix, Iy, It


def _image_pyramid(image, levels, sigma):
    pyramid = [np.asarray(image, dtype=float)]
    for _ in range(1, levels):
        if min(pyramid[-1].shape) < 16:
            break
        smoothed = ndi.gaussian_filter(pyramid[-1], sigma=sigma)
        pyramid.append(smoothed[::2, ::2])
    return pyramid


def pyramidal_lucas_kanade(
    I1,
    I2,
    win_sigma=3.0,
    sigma=1.0,
    eig_min=1.0,
    levels=3,
    iterations=4,
):
    """Estimate dense forward flow coarse-to-fine using the local LK solver."""
    I1 = np.asarray(I1, dtype=float)
    I2 = np.asarray(I2, dtype=float)
    if I1.ndim != 2 or I1.shape != I2.shape:
        raise ValueError("I1 and I2 must be same-sized grayscale images.")
    if levels < 1 or iterations < 1:
        raise ValueError("levels and iterations must be positive integers.")
    if win_sigma <= 0 or sigma <= 0:
        raise ValueError("win_sigma and sigma must be positive.")

    pyramid1 = _image_pyramid(I1, levels, sigma)
    pyramid2 = _image_pyramid(I2, levels, sigma)
    flow_u = np.zeros_like(pyramid1[-1])
    flow_v = np.zeros_like(pyramid2[-1])

    for first, second in zip(reversed(pyramid1), reversed(pyramid2)):
        height, width = first.shape
        yy, xx = np.mgrid[:height, :width]
        if flow_u.shape != first.shape:
            old_height, old_width = flow_u.shape
            sample_y, sample_x = np.mgrid[:height, :width]
            sample_y = sample_y * old_height / height
            sample_x = sample_x * old_width / width
            flow_u = ndi.map_coordinates(
                flow_u, (sample_y, sample_x), order=1, mode="nearest"
            ) * (width / old_width)
            flow_v = ndi.map_coordinates(
                flow_v, (sample_y, sample_x), order=1, mode="nearest"
            ) * (height / old_height)

        reliable = np.zeros_like(first, dtype=bool)
        for _ in range(iterations):
            warped = ndi.map_coordinates(
                second,
                (yy + flow_v, xx + flow_u),
                order=1,
                mode="constant",
                cval=0.0,
            )
            du, dv, reliable, _ = lucas_kanade(
                first, warped, win_sigma=win_sigma, sigma=sigma, eig_min=eig_min
            )
            inside = (
                (xx + flow_u >= 0)
                & (xx + flow_u <= width - 1)
                & (yy + flow_v >= 0)
                & (yy + flow_v <= height - 1)
            )
            flow_u += np.where(reliable & inside, du, 0.0)
            flow_v += np.where(reliable & inside, dv, 0.0)

        reliable &= (
            (xx + flow_u >= 0)
            & (xx + flow_u <= width - 1)
            & (yy + flow_v >= 0)
            & (yy + flow_v <= height - 1)
        )

    return flow_u, flow_v, reliable


def track_stage2_keypoints(
    frames,
    keypoints,
    win_sigma=3.0,
    sigma=1.0,
    eig_min=1.0,
    levels=3,
    iterations=4,
    max_link_distance=5.0,
    forward_backward_threshold=1.5,
):
    """Track one detector's Stage 2 keypoints through consecutive frames.

    Returns pair dictionaries compatible with Stage 2/Stage 5, plus adjacent
    tracking diagnostics. Every returned match is indexed into the original
    Stage 2 keypoint arrays.
    """
    if len(frames) != len(keypoints) or len(frames) < 2:
        raise ValueError("Provide keypoints for at least two frames.")

    points = [np.asarray(frame_points, dtype=float).reshape(-1, 2)
              for frame_points in keypoints]
    track_observations = []
    active = {}
    next_track_id = 0
    adjacent_matches = []
    diagnostics = []

    for frame_index, (I1, I2) in enumerate(zip(frames, frames[1:])):
        u, v, reliable = pyramidal_lucas_kanade(
            I1, I2, win_sigma, sigma, eig_min, levels, iterations
        )
        reverse_u, reverse_v, reverse_reliable = pyramidal_lucas_kanade(
            I2, I1, win_sigma, sigma, eig_min, levels, iterations
        )
        source = points[frame_index]
        target = points[frame_index + 1]
        if len(target):
            target_tree = cKDTree(target)
        candidates = []
        flow_displacements = []

        for source_index, (x, y) in enumerate(source):
            px, py = int(round(x)), int(round(y))
            if (px < 0 or py < 0 or px >= u.shape[1] or py >= u.shape[0]
                    or not reliable[py, px]):
                continue
            tx, ty = x + u[py, px], y + v[py, px]
            qx, qy = int(round(tx)), int(round(ty))
            if (not np.isfinite((tx, ty)).all()
                    or qx < 0 or qy < 0
                    or qx >= reverse_u.shape[1] or qy >= reverse_u.shape[0]
                    or not reverse_reliable[qy, qx]):
                continue
            fb_error = np.hypot(tx + reverse_u[qy, qx] - x,
                                ty + reverse_v[qy, qx] - y)
            if fb_error > forward_backward_threshold:
                continue
            flow_displacements.append(np.hypot(tx - x, ty - y))
            if not len(target):
                continue
            distance, target_index = target_tree.query((tx, ty))
            if distance <= max_link_distance:
                candidates.append(
                    (float(fb_error + distance), source_index, int(target_index))
                )

        used_source, used_target = set(), set()
        matches = []
        next_active = {}
        for _, source_index, target_index in sorted(candidates):
            if source_index in used_source or target_index in used_target:
                continue
            used_source.add(source_index)
            used_target.add(target_index)
            matches.append((source_index, target_index))

            track_id = active.get(source_index)
            if track_id is None:
                track_id = next_track_id
                next_track_id += 1
                track_observations.append({frame_index: source_index})
            track_observations[track_id][frame_index + 1] = target_index
            next_active[target_index] = track_id

        active = next_active

        matches = np.asarray(matches, dtype=int).reshape(-1, 2)
        adjacent_matches.append(matches)
        displacements = (
            np.linalg.norm(
                points[frame_index + 1][matches[:, 1]]
                - points[frame_index][matches[:, 0]],
                axis=1,
            )
            if len(matches) else np.empty(0)
        )
        diagnostics.append(
            dict(
                frame1=frame_index,
                frame2=frame_index + 1,
                source_keypoints=len(source),
                tracked_keypoints=len(matches),
                retention_ratio=float(len(matches) / len(source)) if len(source) else 0.0,
                median_flow_px=float(np.median(flow_displacements))
                if flow_displacements else None,
                median_displacement_px=float(np.median(displacements)) if len(displacements) else None,
                mean_displacement_px=float(np.mean(displacements)) if len(displacements) else None,
            )
        )

    pair_matches = []
    for first in range(len(frames) - 1):
        for second in range(first + 1, len(frames)):
            matches = []
            for observations in track_observations:
                if first in observations and second in observations:
                    matches.append((observations[first], observations[second]))
            pair_matches.append(
                dict(
                    i=first,
                    j=second,
                    points1=points[first],
                    points2=points[second],
                    matches=np.asarray(matches, dtype=int).reshape(-1, 2),
                    inliers=None,
                )
            )

    lengths = [len(observations) for observations in track_observations
               if len(observations) >= 2]
    summary = dict(
        tracked_tracks=len(lengths),
        mean_track_length=float(np.mean(lengths)) if lengths else 0.0,
        max_track_length=max(lengths) if lengths else 0,
    )
    for item, matches in zip(diagnostics, adjacent_matches):
        item["matches"] = matches
    return pair_matches, diagnostics, summary


def evaluate_tracking(diagnostics, pair_matches, inlier_threshold=3.0):
    """Add fundamental-matrix inlier ratios and fast-motion failure labels."""
    from stage3_estimation import ransac_fundamental

    pair_by_indices = {(pair["i"], pair["j"]): pair for pair in pair_matches}
    for item in diagnostics:
        pair = pair_by_indices[(item["frame1"], item["frame2"])]
        matches = item.pop("matches")
        if len(matches) >= 8:
            first = pair["points1"][matches[:, 0]]
            second = pair["points2"][matches[:, 1]]
            try:
                _, inliers = ransac_fundamental(
                    first, second, thresh=inlier_threshold, seed=item["frame1"]
                )
                item["inlier_ratio"] = float(np.mean(inliers))
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                item["inlier_ratio"] = None
        else:
            item["inlier_ratio"] = None

        displacement = item["median_flow_px"]
        if displacement is not None and displacement >= 20.0:
            item["failure_analysis"] = (
                "high motion with low retention"
                if item["retention_ratio"] < 0.5
                else "high motion; tracking retained"
            )
        elif item["retention_ratio"] < 0.5:
            item["failure_analysis"] = "low retention without high median motion"
        elif displacement is None:
            item["failure_analysis"] = "no reliable flow estimates"
        else:
            item["failure_analysis"] = "no high-motion/low-retention failure"
    return diagnostics


def write_tracking_report(path, rows):
    """Write adjacent-pair tracking metrics as a CSV report."""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _descriptor_inlier_ratios(pair_data, method):
    from stage3_estimation import ransac_fundamental

    ratios = []
    for pair in pair_data.get(method, []):
        matches = np.asarray(pair['matches'], dtype=int).reshape(-1, 2)
        if len(matches) < 8:
            continue
        first = pair['points1'][matches[:, 0]]
        second = pair['points2'][matches[:, 1]]
        try:
            _, inliers = ransac_fundamental(
                first, second, thresh=3.0, seed=pair['i']
            )
            ratios.append(float(np.mean(inliers)))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
    return ratios


def _run_parameter_sweep(frames, keypoints):
    sweep_rows = []
    default_matches = default_diagnostics = default_sweep_row = None
    for levels in (2, 3, 4):
        for win_sigma in (2.0, 3.0, 5.0):
            pairs, diagnostics, summary = track_stage2_keypoints(
                frames,
                keypoints,
                levels=levels,
                win_sigma=win_sigma,
            )
            diagnostics = evaluate_tracking(diagnostics, pairs)
            inlier_ratios = [
                row['inlier_ratio'] for row in diagnostics
                if row['inlier_ratio'] is not None
            ]
            sweep_rows.append(
                dict(
                    pyramid_levels=levels,
                    window_sigma_px=win_sigma,
                    **summary,
                    mean_pair_retention_ratio=float(np.mean(
                        [row['retention_ratio'] for row in diagnostics]
                    )),
                    mean_pair_inlier_ratio=float(np.mean(inlier_ratios))
                    if inlier_ratios else None,
                    high_motion_pairs=sum(
                        row['median_displacement_px'] is not None
                        and row['median_displacement_px'] >= 20.0
                        for row in diagnostics
                    ),
                    high_motion_low_retention_pairs=sum(
                        row['failure_analysis'] == 'high motion with low retention'
                        for row in diagnostics
                    ),
                )
            )
            if levels == 3 and win_sigma == 3.0:
                default_matches, default_diagnostics = pairs, diagnostics
                default_sweep_row = sweep_rows[-1]
    return sweep_rows, default_matches, default_diagnostics, default_sweep_row


def _build_klt_seed_pair_data(stage2_pair_data, method, tracked_pair_data):
    """Keep only adjacent KLT matches for the Stage 4 KLT seed estimate."""
    tracked_adjacent = {
        (pair['i'], pair['j']): pair
        for pair in tracked_pair_data
        if pair['j'] == pair['i'] + 1
    }
    seed_pair_data = {}
    for feature_method, pairs in stage2_pair_data.items():
        seed_pairs = []
        for pair in pairs:
            seed_pair = dict(pair)
            if feature_method == method:
                tracked = tracked_adjacent.get((pair['i'], pair['j']))
                if tracked is None:
                    raise ValueError(
                        f'Missing KLT matches for adjacent pair '
                        f'{pair["i"]}-{pair["j"]}.'
                    )
                seed_pair['matches'] = tracked['matches']
            else:
                seed_pair['matches'] = np.empty((0, 2), dtype=int)
            seed_pairs.append(seed_pair)
        seed_pair_data[feature_method] = seed_pairs
    return seed_pair_data


def run_extension_c(
    frames,
    ids,
    K,
    label,
    stage4_result,
    feature_cache,
    stage2_pair_data,
    baseline_metrics,
    output,
    groundtruth_path=None,
    public_paths=None,
    ratio=0.75,
):
    """Run the KLT parameter sweep and compare KLT-fed Stage 5 to baseline."""
    from stage4_geometry import run_stage4
    from stage5_sfm import run_stage5

    method = stage4_result['summary']['selected_method']
    if baseline_metrics['method'] != method:
        raise RuntimeError(
            f'Descriptor baseline used {baseline_metrics["method"]}, '
            f'but Extension C is tracking {method}. Run Stage 5 with '
            '--extension-c to compare the same feature method.'
        )
    keypoints = [frame_data[0] for frame_data in feature_cache[method]]
    output = Path(output)
    out = output / label
    out.mkdir(parents=True, exist_ok=True)
    sweep_rows = []
    descriptor_inlier_ratios = _descriptor_inlier_ratios(
        stage2_pair_data, method
    )
    (sweep_rows, default_matches, default_diagnostics,
     default_sweep_row) = _run_parameter_sweep(frames, keypoints)

    if default_diagnostics is None:
        raise RuntimeError('Default KLT parameter sweep result was not generated')
    for row in default_diagnostics:
        row['source_frame_id1'] = ids[row['frame1']]
        row['source_frame_id2'] = ids[row['frame2']]
    write_tracking_report(out / 'klt_fast_motion_analysis.csv', default_diagnostics)
    write_tracking_report(out / 'klt_parameter_sweep.csv', sweep_rows)

    klt_seed_pair_data = _build_klt_seed_pair_data(
        stage2_pair_data, method, default_matches
    )
    klt_stage4_result = run_stage4(
        frames,
        ids,
        K,
        label,
        output=out / 'seed_stage4',
        stage2_pair_data=klt_seed_pair_data,
    )
    if klt_stage4_result['summary']['selected_method'] != method:
        raise RuntimeError(
            'KLT seed estimation selected a different feature method; '
            'refusing to report a descriptor-based reconstruction as KLT.'
        )

    klt_pair_data = dict(stage2_pair_data)
    klt_pair_data[method] = default_matches
    _, klt_metrics = run_stage5(
        frames,
        ids,
        K,
        label,
        klt_stage4_result,
        feature_cache,
        klt_pair_data,
        output=output,
        groundtruth_path=groundtruth_path,
        public_paths=public_paths,
        ratio=ratio,
        min_seed_points=8,
        allow_alternative_seeds=False,
    )
    if klt_metrics['method'] != method:
        raise RuntimeError(
            f'KLT Stage 5 used {klt_metrics["method"]}, expected {method}.'
        )
    if default_sweep_row is None:
        raise RuntimeError('Default KLT parameter sweep result was not generated')
    comparison = dict(
        label=label,
        method=method,
        descriptor_mean_track_length=baseline_metrics['mean_track_length'],
        descriptor_mean_pair_inlier_ratio=float(np.mean(descriptor_inlier_ratios))
        if descriptor_inlier_ratios else None,
        klt_mean_track_length=klt_metrics['mean_track_length'],
        klt_tracker_mean_track_length=default_sweep_row['mean_track_length'],
        klt_tracker_mean_inlier_ratio=default_sweep_row['mean_pair_inlier_ratio'],
        klt_tracker_mean_retention_ratio=default_sweep_row['mean_pair_retention_ratio'],
        descriptor_registered_keyframes=baseline_metrics['registered_keyframes'],
        klt_registered_keyframes=klt_metrics['registered_keyframes'],
        descriptor_ate_rmse_m=baseline_metrics.get('ate_rmse_m'),
        klt_ate_rmse_m=klt_metrics.get('ate_rmse_m'),
        descriptor_seed_frame1=baseline_metrics['seed_frame1'],
        descriptor_seed_frame2=baseline_metrics['seed_frame2'],
        klt_seed_frame1=klt_metrics['seed_frame1'],
        klt_seed_frame2=klt_metrics['seed_frame2'],
    )
    write_tracking_report(out / 'descriptor_vs_klt.csv', [comparison])
    return klt_metrics