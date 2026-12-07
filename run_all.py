import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import config as c
from stage1_calibration import run_stage1
from stage2_features import extract_keyframes, load_public_frames, run_stage2
from stage3_estimation import ransac_fundamental, run_stage3
from stage4_geometry import run_stage4
from stage5_sfm import prepare_features, run_stage5
from extension_c import (
    evaluate_tracking,
    track_stage2_keypoints,
    write_tracking_report,
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['1', '2', '3', '4', '5', 'all'], default='all')
    parser.add_argument('--limit', type=int, default=None, help='Limit selected keyframes for a quick Stage 5 test')
    parser.add_argument('--dataset', choices=['translation','public','both'], default='both')
    parser.add_argument('--sweep', action='store_true', help='Run Stage 5 threshold sensitivity experiment')
    parser.add_argument(
        '--extension-c',
        action='store_true',
        help='Compare pyramidal Lucas-Kanade tracks with descriptor matches in Stage 5',
    )
    args = parser.parse_args()
    if args.limit is not None and (args.stage != '5' or args.limit < 10):
        parser.error('--limit requires --stage 5 and at least 10 keyframes')
    if args.extension_c and args.stage not in ('5', 'all'):
        parser.error('--extension-c requires --stage 5 or --stage all')
    stage5_output = c.OUTPUT / ('stage5_test' if args.limit is not None else 'stage5')
    stage4_output = stage5_output / 'seed_stage4' if args.stage == '5' else c.OUTPUT / 'stage4'
    c.OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ('1', 'all'):
        if c.SQUARE_MM is None or c.SQUARE_MM <= 0:
            parser.error('Set SQUARE_MM in config.py to the measured square size.')
        if not c.CALIB_DIR.is_dir():
            parser.error(f'Missing calibration folder: {c.CALIB_DIR}')
        run_stage1(c.CALIB_DIR, c.SQUARE_MM, c.PATTERN, c.OUTPUT / 'stage1')
    if args.stage in ('2', '3', '4', '5', 'all'):
        cal_path = c.OUTPUT / 'stage1' / 'calibration.npz'
        for label, video, estimator in [('translation', c.TRANSLATION_VIDEO, c.F_INLIERS), ('rotation', c.ROTATION_VIDEO, c.H_INLIERS)]:
            if args.stage == '5' and (label == 'rotation' or args.dataset == 'public'):
                continue
            if not video.is_file():
                print('Skipping missing video:', video)
                continue
            if not cal_path.is_file():
                parser.error('Run Stage 1 before processing your videos.')
            with np.load(cal_path) as cal:
                frames, ids, K = extract_keyframes(video, cal['K'], cal['dist'], cal['size'], stride=c.STRIDE, limit=args.limit)
            stage2_pair_data = None
            feature_cache = None
            if args.stage in ('2', 'all'):
                feature_cache, stage2_pair_data = run_stage2(
                    frames, ids, label, c.OUTPUT / 'stage2', estimator, ratio=c.RATIO
                )
            if args.stage in ('3', 'all'):
                run_stage3(
                    frames,
                    ids,
                    label,
                    c.OUTPUT / 'stage3',
                    ratio=c.RATIO,
                    rotation_video_path=c.ROTATION_VIDEO,
                    include_panorama=(label == 'rotation'),
                    stage2_pair_data=stage2_pair_data,
                )
            if args.stage in ('5', 'all') and label == 'translation' and feature_cache is None:
                feature_cache, stage2_pair_data = prepare_features(frames, c.RATIO)
            if args.stage in ('4', '5', 'all') and label == 'translation':
                stage4_result = run_stage4(
                    frames,
                    ids,
                    K,
                    label,
                    stage4_output,
                    stage2_pair_data=stage2_pair_data,
                )
            if args.stage in ('5', 'all') and label == 'translation':
                _, baseline_metrics = run_stage5(
                    frames, ids, K, label, stage4_result, feature_cache,
                    stage2_pair_data, output=stage5_output, ratio=c.RATIO,
                    sweep=args.sweep,
                )
                if args.extension_c:
                    run_extension_c(
                        frames, ids, K, label, stage4_result, feature_cache,
                        stage2_pair_data, baseline_metrics,
                        c.OUTPUT / 'extension_c',
                        ratio=c.RATIO,
                    )
            np.save(c.OUTPUT / f'{label}_K.npy', K)
        if args.stage == '5' and args.dataset == 'translation':
            return
        if c.PUBLIC_RGB.is_dir() and c.PUBLIC_K is not None and c.PUBLIC_DIST is not None:
            paths = sorted(p for p in c.PUBLIC_RGB.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
            frames, ids, K = load_public_frames(paths, np.asarray(c.PUBLIC_K, float), c.PUBLIC_DIST, stride=c.STRIDE, limit=args.limit)
            stage2_pair_data = None
            feature_cache = None
            if args.stage in ('2', 'all'):
                feature_cache, stage2_pair_data = run_stage2(
                    frames, ids, 'public', c.OUTPUT / 'stage2', c.F_INLIERS, ratio=c.RATIO
                )
            if args.stage in ('3', 'all'):
                run_stage3(
                    frames,
                    ids,
                    'public',
                    c.OUTPUT / 'stage3',
                    ratio=c.RATIO,
                    include_panorama=False,
                    stage2_pair_data=stage2_pair_data,
                )
            if args.stage in ('5', 'all') and feature_cache is None:
                feature_cache, stage2_pair_data = prepare_features(frames, c.RATIO)
            if args.stage in ('4', '5', 'all'):
                stage4_result = run_stage4(
                    frames,
                    ids,
                    K,
                    'public',
                    stage4_output,
                    stage2_pair_data=stage2_pair_data,
                )
            if args.stage in ('5', 'all'):
                gt = getattr(c, 'PUBLIC_GROUNDTRUTH', c.DATA / 'public' / 'rgbd_dataset_freiburg1_xyz' / 'groundtruth.txt')
                _, baseline_metrics = run_stage5(
                    frames, ids, K, 'public', stage4_result, feature_cache,
                    stage2_pair_data, output=stage5_output,
                    groundtruth_path=gt, public_paths=paths,
                    ratio=c.RATIO, sweep=args.sweep,
                )
                if args.extension_c:
                    run_extension_c(
                        frames, ids, K, 'public', stage4_result, feature_cache,
                        stage2_pair_data, baseline_metrics,
                        c.OUTPUT / 'extension_c',
                        groundtruth_path=gt,
                        public_paths=paths,
                        ratio=c.RATIO,
                    )
            np.save(c.OUTPUT / 'public_K.npy', K)
        else:
            print('Skipping public dataset: configure PUBLIC_RGB, PUBLIC_K and PUBLIC_DIST.')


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
    method = stage4_result['summary']['selected_method']
    keypoints = [frame_data[0] for frame_data in feature_cache[method]]
    out = output / label
    out.mkdir(parents=True, exist_ok=True)
    sweep_rows = []
    default_matches = default_diagnostics = None
    default_sweep_row = None
    descriptor_inlier_ratios = []
    for pair in stage2_pair_data.get(method, []):
        matches = np.asarray(pair['matches'], dtype=int).reshape(-1, 2)
        if len(matches) < 8:
            continue
        first = pair['points1'][matches[:, 0]]
        second = pair['points2'][matches[:, 1]]
        try:
            _, inliers = ransac_fundamental(
                first, second, thresh=3.0, seed=pair['i']
            )
            descriptor_inlier_ratios.append(float(np.mean(inliers)))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue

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

    if default_diagnostics is None:
        raise RuntimeError('Default KLT parameter sweep result was not generated')
    for row in default_diagnostics:
        row['source_frame_id1'] = ids[row['frame1']]
        row['source_frame_id2'] = ids[row['frame2']]
    write_tracking_report(out / 'klt_fast_motion_analysis.csv', default_diagnostics)
    write_tracking_report(out / 'klt_parameter_sweep.csv', sweep_rows)

    klt_pair_data = dict(stage2_pair_data)
    klt_pair_data[method] = default_matches
    _, klt_metrics = run_stage5(
        frames,
        ids,
        K,
        label,
        stage4_result,
        feature_cache,
        klt_pair_data,
        output=output,
        groundtruth_path=groundtruth_path,
        public_paths=public_paths,
        ratio=ratio,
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
    )
    write_tracking_report(out / 'descriptor_vs_klt.csv', [comparison])
    return klt_metrics


if __name__ == '__main__':
    main()