import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import config as c
from stage1_calibration import run_stage1
from stage2_features import extract_keyframes, load_public_frames, run_stage2
from stage3_estimation import run_stage3
from stage4_geometry import run_stage4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['1', '2', '3', '4', 'all'], default='all')
    args = parser.parse_args()
    c.OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ('1', 'all'):
        if c.SQUARE_MM is None or c.SQUARE_MM <= 0:
            parser.error('Set SQUARE_MM in config.py to the measured square size.')
        if not c.CALIB_DIR.is_dir():
            parser.error(f'Missing calibration folder: {c.CALIB_DIR}')
        run_stage1(c.CALIB_DIR, c.SQUARE_MM, c.PATTERN, c.OUTPUT / 'stage1')
    if args.stage in ('2', '3', '4', 'all'):
        cal_path = c.OUTPUT / 'calibration.npz'
        for label, video, estimator in [('translation', c.TRANSLATION_VIDEO, c.F_INLIERS), ('rotation', c.ROTATION_VIDEO, c.H_INLIERS)]:
            if not video.is_file():
                print('Skipping missing video:', video)
                continue
            if not cal_path.is_file():
                parser.error('Run Stage 1 before processing your videos.')
            with np.load(cal_path) as cal:
                frames, ids, K = extract_keyframes(video, cal['K'], cal['dist'], cal['size'], stride=c.STRIDE)
            stage2_pair_data = None
            if args.stage in ('2', 'all'):
                _, stage2_pair_data = run_stage2(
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
            if args.stage in ('4', 'all') and label == 'translation':
                run_stage4(
                    frames,
                    ids,
                    K,
                    label,
                    c.OUTPUT / 'stage4',
                    stage2_pair_data=stage2_pair_data,
                )
            np.save(c.OUTPUT / f'{label}_K.npy', K)
        if c.PUBLIC_RGB.is_dir() and c.PUBLIC_K is not None and c.PUBLIC_DIST is not None:
            paths = sorted(p for p in c.PUBLIC_RGB.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
            frames, ids, K = load_public_frames(paths, np.asarray(c.PUBLIC_K, float), c.PUBLIC_DIST, stride=c.STRIDE)
            stage2_pair_data = None
            if args.stage in ('2', 'all'):
                _, stage2_pair_data = run_stage2(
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
            if args.stage in ('4', 'all'):
                run_stage4(
                    frames,
                    ids,
                    K,
                    'public',
                    c.OUTPUT / 'stage4',
                    stage2_pair_data=stage2_pair_data,
                )
            np.save(c.OUTPUT / 'public_K.npy', K)
        else:
            print('Skipping public dataset: configure PUBLIC_RGB, PUBLIC_K and PUBLIC_DIST.')


if __name__ == '__main__':
    main()
