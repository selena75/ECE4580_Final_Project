import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import config as c
from stage1_calibration import run_stage1
from stage2_features import extract_keyframes, load_public_frames, run_stage2
from stage3_estimation import run_stage3
from stage4_geometry import run_stage4
from stage5_sfm import prepare_features, run_stage5
from extension_c import run_extension_c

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
                    min_seed_points=8 if args.extension_c else 25,
                    allow_alternative_seeds=not args.extension_c,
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
                    min_seed_points=8 if args.extension_c else 25,
                    allow_alternative_seeds=not args.extension_c,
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

if __name__ == '__main__':
    main()