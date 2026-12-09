# ECE 4580 Default Final Project
#### Maika Hirata, Qingyan (Selena) Lin, Soyoung (Luna) Moon

Georgia Tech | ECE 4580 Computer Vision Section A | Fall 2026

Note: This repo is public because the Georgia Tech GitHub Enterprise was not letting us log in. This repo can be made private once the semester is over and the final project is graded to prevent reproduction of course content, though.

## Project Overview

This project reconstructs camera motion and a sparse 3D point cloud from monocular images and videos. The pipeline is evaluated using our own captured videos and the TUM RGB-D `freiburg1_xyz` public dataset with ground-truth camera poses.

## Project Stages

### Stage 1 — Camera Calibration

- Detect checkerboard corners from calibration images.
- Estimate camera intrinsic and extrinsic parameters using Zhang's calibration method.
- Estimate radial distortion coefficients.
- Refine camera parameters through nonlinear optimization.
- Compare calibration results with OpenCV.
- Evaluate reprojection errors before and after refinement.

### Stage 2 — Feature Detection and Matching

- Extract keyframes from videos and the public dataset.
- Resize and undistort images using the corresponding camera parameters.
- Detect and describe features using:
  - Custom Harris corner detector with normalized patch descriptors
  - SIFT
  - ORB
- Perform nearest-neighbor matching, Lowe's ratio test, and mutual cross-checking.
- Compare keypoint counts, matching counts, and geometric inlier ratios.
- Generate feature matching visualizations.

### Stage 3 — Robust Two-View Estimation

- Estimate homography and fundamental matrices using RANSAC and a RANSAC variant.
- Reject incorrect feature matches.
- Evaluate RANSAC threshold sensitivity.
- Generate geometric inlier masks.
- Construct a panorama using the rotation video.

### Stage 4 — Two-View Geometry and Triangulation

- Compute the essential matrix.
- Recover relative camera rotation and translation.
- Select the correct camera pose using the cheirality test.
- Reconstruct 3D points through triangulation.
- Refine reconstructed 3D points and evaluate reprojection errors.

### Stage 5 — Multi-View Reconstruction

- Perform incremental Structure from Motion (SfM).
- Estimate camera poses using Perspective-n-Point (PnP).
- Merge feature tracks across multiple keyframes.
- Reconstruct a sparse 3D point cloud.
- Evaluate camera trajectory accuracy using Absolute Trajectory Error (ATE) and Relative Pose Error (RPE) on the public dataset.

### Extension A — Bundle Adjustment

- Jointly refine Stage 5 camera poses and 3D landmarks with sparse nonlinear least squares and a robust loss.
- Compare reprojection error and, on the public sequence, ATE before and after refinement.
- Optionally run camera-count runtime sweeps and compare robust-loss behavior with injected outliers.

### Extension C — Optical-Flow Tracking

- Track Stage 2 keypoints between consecutive keyframes with the pyramidal Lucas–Kanade tracker.
- Feed the tracked correspondences into Stage 5 and compare its results with the descriptor-matching baseline.
- Sweep pyramid depth and LK window size, and record track length, inlier ratio, ATE, and high-motion tracking diagnostics.

### Extension E — Plane Segmentation

- Cluster reconstructed 3D points by position and normal, then fit planar regions with RANSAC.
- Evaluate explained-point fraction and plane count across distance thresholds.
- Project the fitted planes into selected frames and optionally refine their image regions with graph cuts.

## Repository Structure

```text
ECE4580_Final_Project/
├── README.md
├── requirements.txt
├── config.py
├── run_all.py
├── stage1_calibration.py
├── stage2_features.py
├── stage3_estimation.py
├── stage4_geometry.py
├── extension_a_.py
├── extension_c.py
├── extension_e.py
├── test_env.py
├── data/
│   ├── calibration/
│   ├── clips_processed/
│       ├── translation.mp4
│       ├── rotation.mp4
│   ├── clips_raw/
│       ├── translation.MOV
│       ├── rotation.MOV
│   └── public/
│       ├── rgb/
│       ├── rgb.txt
│       └── groundtruth.txt
└── results/
│   ├── stage1/
│   ├── stage2/
│   ├── stage3/
│   ├── stage4/
│   ├── stage5/
```

### Python Files

| File | Description |
| --- | --- |
| `run_all.py` | Main script for running the pipeline |
| `config.py` | Dataset paths and processing parameters |
| `stage1_calibration.py` | Camera calibration functions |
| `stage2_features.py` | Feature detection, description, and matching functions |
| `stage3_estimation.py` | Robust two-view estimation, panorama stitching, and Stage 3 reports |
| `stage4_geometry.py` | Essential-matrix pose recovery, cheirality selection, triangulation, and Stage 4 reports |
| `extension_a.py` | Standalone sparse bundle adjustment of saved Stage 5 reconstructions |
| `extension_c.py` | Pyramidal Lucas–Kanade tracking used by the `--extension-c` Stage 5 option |
| `extension_e.py` | Standalone plane segmentation of saved Stage 5 reconstructions |
| `test_env.py` | Synthetic tests for testing if the environment is ready to run stages |
| `requirements.txt` | Required Python packages |

### Required libraries:

- NumPy
- SciPy
- OpenCV
- Matplotlib

## Datasets

### Self-Captured Dataset

The self-captured dataset, stored in the `data` folder, consists of:

- 21 checkerboard calibration images (`data/calibration`).

    <details>
    <summary>Click here for calibration images (downscaled)</summary>
    <br>
      
    *Note: Click on each image or the file name to see the full-sized version (will open in the same browser tab unless clicking with ctrl+click, which is recommended)*
  
    <ul>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4188.jpg?raw=true">
          IMG_4188.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4188.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4189.jpg?raw=true">
          IMG_4189.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4189.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4190.jpg?raw=true">
          IMG_4190.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4190.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4191.jpg?raw=true">
          IMG_4191.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4191.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4192.jpg?raw=true">
          IMG_4192.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4192.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4193.jpg?raw=true">
          IMG_4193.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4193.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4194.jpg?raw=true">
          IMG_4194.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4194.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4195.jpg?raw=true">
          IMG_4195.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4195.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4196.jpg?raw=true">
          IMG_4196.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4196.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4197.jpg?raw=true">
          IMG_4197.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4197.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4198.jpg?raw=true">
          IMG_4198.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4198.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4199.jpg?raw=true">
          IMG_4199.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4199.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4200.jpg?raw=true">
          IMG_4200.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4200.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4201.jpg?raw=true">
          IMG_4201.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4201.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4202.jpg?raw=true">
          IMG_4202.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4202.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4203.jpg?raw=true">
          IMG_4203.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4203.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4204.jpg?raw=true">
          IMG_4204.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4204.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4205.jpg?raw=true">
          IMG_4205.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4205.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4206.jpg?raw=true">
          IMG_4206.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4206.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4207.jpg?raw=true">
          IMG_4207.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4207.jpg" height="150">
        </a>
      </li>
      <li>
        <a href="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4208.jpg?raw=true">
          IMG_4208.jpg <br>
          <img src="https://github.com/selena75/ECE4580_Final_Project/blob/main/data/calibration/IMG_4208.jpg" height="150">
        </a>
      </li>
    </ul>
    </details>
  
  - Checkerboard square size = 25mm x 25mm
- One translation video (`data/clips_processed`).
- One rotation video (`data/clips_processed`).

Calibration images and videos were captured using the the iPhone 16 Pro Fusion Camera set at 24 mm.

### Public Dataset

The public dataset is TUM RGB-D Freiburg 1 XYZ (`freiburg1_xyz`), stored in `data/public` specifically.

*The exact timestamps of the public sequence used are listed in `rgb.txt`.*

The following files are used:

- `rgb/`: RGB images.
- `rgb.txt`: Image timestamps.
- `groundtruth.txt`: Ground-truth camera positions and orientations.

Depth images are not required for the current monocular reconstruction pipeline.

## Configuration

All processing parameters and dataset paths are defined in `config.py`.

<details>
<summary> Camera Calibration Parameters </summary>

```python
PATTERN = (9, 6)
SQUARE_MM = 25.0
```

</details>

<details>
<summary> Video Paths </summary>

```python
TRANSLATION_VIDEO = DATA / 'translation.mp4'
ROTATION_VIDEO = DATA / 'rotation.mp4'
```

</details>

<details>
<summary> Feature Detection Parameters </summary>

- `STRIDE`: Select one keyframe every ten frames.
- `MAX_POINTS`: Target maximum number of feature points per image.
- `RATIO`: Lowe's ratio test threshold.

```python
STRIDE = 10
MAX_POINTS = 1500
RATIO = 0.75
```

</details>

<details>
<summary> Public Dataset Parameters </summary>

The public dataset uses the provided Freiburg 1 RGB camera calibration parameters instead of the parameters calculated in Stage 1.

```python
PUBLIC_RGB = DATA / 'public' / 'rgb'

PUBLIC_K = [
    [517.3, 0.0, 318.6],
    [0.0, 516.5, 255.3],
    [0.0, 0.0, 1.0]
]

PUBLIC_DIST = [
    0.2624,
    -0.9531,
    -0.0054,
    0.0026,
    1.1633
]
```

</details>

## How to Run

Run all commands from the directory containing `run_all.py`.

### Run All Implemented Stages

```bash
python run_all.py
```

This command runs Stages 1–5 in order. Stage 1 needs usable calibration images and a configured checkerboard square size; later stages skip datasets that are not configured or available.

Use `--stage` with an integer from 1 to 5 to run a single stage. Stages that need earlier results recompute their inputs during that run rather than loading intermediate stage outputs. Use `--stage all` to explicitly run the full pipeline; it is also the default when no stage is specified.

### Run Stage 1

```bash
python run_all.py --stage 1
```

Stage 1 calculates the camera intrinsic matrix, radial distortion coefficients, and reprojection errors.

The calibration results are automatically saved to:

```text
results/calibration.npz
results/stage1_residuals.png
```

#### Run Synthetic Tests

```bash
python test_env.py
```

The test for stage 1. This verifies the camera calibration and feature matching implementations using synthetic data.

### Run Stage 2

```bash
python run_all.py --stage 2
```

Stage 2 automatically loads the calibration parameters generated by Stage 1 and processes the:

1. Translation video.
2. Rotation video.
3. Public dataset.

There is no need to manually transfer calibration parameters between stages.

Always rerun Stage 1 if the calibration images or camera settings change.

### Run Stage 3

```bash
python run_all.py --stage 3
```

Stage 3 requires the calibration file created by Stage 1. It processes the configured translation and rotation videos and, when configured, the public sequence. It detects and matches Harris, SIFT, and ORB features, estimates homographies and fundamental matrices, and runs a six-value RANSAC threshold sweep.

Reports are saved in `results/stage3/`:

- `<label>_stage3_pairs.csv`: per-pair homography and fundamental-matrix inlier counts and ratios, errors, and iteration estimates.
- `<label>_stage3_threshold_sweep.csv` and `<label>_stage3_threshold_sweep.png`: threshold-sensitivity results and plot.
- `<label>_stage3_summary.csv`: best fundamental-matrix fit and its symmetric epipolar distance.
- For the rotation clip only: panorama, OpenCV Stitcher comparison, and side-by-side comparison images.

Here, `<label>` is `translation`, `rotation`, or `public`. Stage 3 can run without a separate Stage 2 run; it performs its own feature detection and matching.

### Run Stage 4

```bash
python run_all.py --stage 4
```

Stage 4 uses the translation clip and public sequence, reusing Stage 2 feature matches similarly to Stage 3. Reports are saved under `results/stage4/translation/` (uses the translation clip from `data/clips_processed`) and `results/stage4/public/` (uses the public TUM RGB sequence). These include the four pose candidates and cheirality counts, reprojection errors, a sparse-cloud plot, and a scale note for each.

### Run Stage 5

```bash
python run_all.py --stage 5
```

Stage 5 runs the descriptor-matching baseline on the translation video and, when configured, the public sequence. It requires the Stage 1 calibration and at least ten selected keyframes. It initializes from the Stage 4 result, registers additional views, and writes the reconstruction and metrics to `results/stage5/<dataset>/`. Use `--dataset translation` or `--dataset public` to select a dataset; by default it processes both when configured. Add `--sweep` to run the Stage 5 reprojection-threshold sensitivity experiment.

### Run Extension A

Extension A is a standalone script, not a `run_all.py` option. First generate Stage 5 reconstructions, then run bundle adjustment:

```bash
python run_all.py --stage 5
python extension_a.py --dataset both --experiments --max-nfev 500
```

By default, the script reads `results/stage5/<dataset>/stage5_reconstruction.npz` and writes results to `results/extension_a/<dataset>/`. `--experiments` adds camera-count runtime sweeps and an injected-outlier comparison of linear and Huber losses. Use `--dataset translation` or `--dataset public` to run a single dataset; `--max-nfev` sets the optimizer's function-evaluation limit. The `--test` option reads models from `results/stage5_test/` and writes to `results/extension_a_test/`.

### Run Extension C

Unlike other extensions that can run standalone, extension C relies on stage 5, as it is available as an opt-in part of Stage 5. It runs the descriptor-matching baseline, then tracks the selected Stage 2 keypoints with pyramidal Lucas–Kanade and passes those correspondences to Stage 5: 

```bash
python run_all.py --stage 5 --extension-c
```

By default, it processes the translation video and the public sequence if configured. Add `--dataset translation` or `--dataset public` to select one dataset. The full pipeline can run the extension with `python run_all.py --stage all --extension-c`. Reports are written to `results/extension_c/<dataset>/`: `descriptor_vs_klt.csv` compares baseline and KLT metrics, `klt_parameter_sweep.csv` records the pyramid-depth and window-size sweep, and `klt_fast_motion_analysis.csv` contains per-pair tracking and failure diagnostics.

**However**, for much faster runtime and quicker test, use the following command instead:

```bash
python run_all.py --stage 5 --dataset translation --limit 10 --extension_c
```

This runs extension C but on only one of the datasets and using only ten keyframes (instead of all selected keyframes, which is the default).

### Run Extension E

Extension E is also standalone and requires saved Stage 5 reconstructions:

```bash
python extension_e.py --dataset both
```

It reads from `results/stage5/<dataset>/` and writes plane labels, fitted planes, threshold-sweep metrics, and visualizations to `results/extension_e/<dataset>/`. By default, it sweeps five plane-distance thresholds and creates image overlays for up to four views, including graph-cut refinement. Use `--no-graph-cut` to omit that refinement, or `--dataset translation` / `--dataset public` to select one dataset.

## Output Files

Stage outputs are grouped in `results/stage1/` through `results/stage5/`, with extensions also producing their own outputs under `results`. The public-sequence outputs are created only when its data and calibration are configured. Expand a section to see its output files.

<details>
<summary>Stage 1 outputs</summary>

| Path | Description |
| --- | --- |
| `results/stage1/calibration.npz` | Estimated intrinsics, distortion, calibration size, and per-view errors |
| `results/stage1/stage1_residuals.png` | Calibration reprojection-error comparison |

</details>

<details>
<summary>Stage 2 outputs</summary>

| Path | Description |
| --- | --- |
| `results/<dataset>_K.npy` | Intrinsics scaled to the processing resolution |
| `results/stage2/<dataset>_keypoints.csv` | Keypoint counts by detector and frame |
| `results/stage2/<dataset>_matches.csv` | Putative match counts and inlier ratios, if an inlier estimator is configured |
| `results/stage2/<dataset>_<method>_putative.png` | Putative-match visualization for Harris, SIFT, or ORB |
| `results/stage2/<dataset>_<method>_inliers.png` | Inlier-match visualization; written only when an inlier estimator is configured |

</details>

<details>
<summary>Stage 3 outputs</summary>

| Path | Description |
| --- | --- |
| `results/stage3/<dataset>_stage3_pairs.csv` | Per-pair homography and fundamental-matrix fit results |
| `results/stage3/<dataset>_stage3_threshold_sweep.csv` and `.png` | Threshold sweep data and plot |
| `results/stage3/<dataset>_stage3_summary.csv` | Best fundamental-matrix fit and symmetric epipolar distance |
| `results/stage3/rotation_stage3_panorama.png` | Project panorama built from the rotation clip |
| `results/stage3/rotation_stage3_opencv_stitcher.png` and `_panorama_comparison.png` | OpenCV baseline and side-by-side qualitative comparison |

</details>

<details>
<summary>Stage 4 outputs</summary>

| Path | Description |
| --- | --- |
| `results/stage4/<dataset>/stage4_pose_candidates.csv` | Four relative-pose candidates and cheirality counts |
| `results/stage4/<dataset>/stage4_summary.csv` | Selected pair, inliers, and per-view mean reprojection errors |
| `results/stage4/<dataset>/stage4_sparse_cloud.png` | Triangulated points and both camera frusta |
| `results/stage4/<dataset>/stage4_scale_note.txt` | Scale ambiguity and suggested scale reference |

</details>

<details>
<summary>Stage 5 outputs</summary>

| Path | Description |
| --- | --- |
| `results/stage5/<dataset>/stage5_summary.csv` | Reconstruction metrics, including camera/landmark counts, track length, reprojection error, and public-sequence trajectory metrics when available |
| `results/stage5/<dataset>/stage5_per_keyframe.csv` | Registered-camera and track metrics for each keyframe |
| `results/stage5/<dataset>/stage5_reconstruction.npz` | Poses, sparse 3D points, and 2D observations; input to Extensions A and E |
| `results/stage5/<dataset>/stage5_cloud.ply` and `stage5_cloud.png` | Sparse point cloud and estimated camera trajectory |
| `results/stage5/<dataset>/stage5_growth.csv` and `stage5_growth.png` | Landmark growth as cameras are registered |
| `results/stage5/<dataset>/growth_frames/` | Saved 3D map snapshots for the reconstruction demo |
| `results/stage5/public/stage5_trajectory.png` and `stage5_drift.png` | Aligned trajectory and public-sequence error/track plots, when enough ground-truth poses are available |
| `results/stage5/<dataset>/stage5_drift_indicators.png` | Reprojection-error and track-count indicators for the translation sequence |
| `results/stage5/<dataset>/stage5_threshold_sweep.csv` and `.png` | Optional threshold sweep outputs, produced with `--sweep` |

When `--limit` is used with Stage 5, its outputs are written under `results/stage5_test/` instead.

</details>

<details>
<summary>Extension A outputs</summary>

| Path | Description |
| --- | --- |
| `results/extension_a/<dataset>/ba_summary.csv` and `ba_reconstruction.npz` | Bundle-adjustment metrics and optimized reconstruction |
| `results/extension_a/<dataset>/ba_reprojection.png` and `ba_trajectory.png` | Before/after reprojection plot and, for the public sequence, aligned trajectory plot |
| `results/extension_a/<dataset>/ba_runtime_sweep.csv` and `.png` | Optional camera-count runtime results, produced with `--experiments` |
| `results/extension_a/<dataset>/ba_outlier_ablation.csv` and `.png` | Optional linear-versus-Huber outlier experiment, produced with `--experiments` |

</details>

<details>
<summary>Extension C outputs</summary>

| Path | Description |
| --- | --- |
| `results/extension_c/<dataset>/descriptor_vs_klt.csv` | Descriptor-baseline versus KLT tracking and Stage 5 comparison |
| `results/extension_c/<dataset>/klt_parameter_sweep.csv` | Track statistics over pyramid-depth and window-sigma combinations |
| `results/extension_c/<dataset>/klt_fast_motion_analysis.csv` | Per-pair KLT retention, motion, inlier, and failure diagnostics |
| `results/extension_c/<dataset>/stage5_summary.csv` and `stage5_reconstruction.npz` | Stage 5 metrics and reconstruction using KLT correspondences |
| `results/extension_c/<dataset>/stage5_per_keyframe.csv` | Per-keyframe KLT-fed registration and track metrics |
| `results/extension_c/<dataset>/stage5_cloud.ply`, `stage5_cloud.png`, `stage5_growth.csv`, and `stage5_growth.png` | KLT-fed sparse cloud, camera trajectory, and landmark-growth plot/data |
| `results/extension_c/<dataset>/growth_frames/` | KLT-fed map-growth snapshots |
| `results/extension_c/public/stage5_trajectory.png` and `stage5_drift.png` | KLT-fed aligned public trajectory and tracking/error plots, when ground-truth evaluation succeeds |
| `results/extension_c/translation/stage5_drift_indicators.png` | KLT-fed reprojection-error and track-count indicators |

</details>

<details>
<summary>Extension E outputs</summary>

| Path | Description |
| --- | --- |
| `results/extension_e/<dataset>/summary.csv` and `planes.csv` | Plane-segmentation summary and fitted plane parameters/support |
| `results/extension_e/<dataset>/plane_segmentation.npz` | Point labels, fitted planes, normals, and clustering data |
| `results/extension_e/<dataset>/threshold_sweep.csv` and `.png` | Explained-point fraction and plane-count results across distance thresholds |
| `results/extension_e/<dataset>/segmented_cloud.ply` and `plane_cloud.png` | Color-labeled point cloud and baseline-versus-segmented visualization |
| `results/extension_e/<dataset>/frame_<id>_planes.png` and `frame_<id>_comparison.png` | Projected plane overlays on selected source frames |
| `results/extension_e/<dataset>/frame_<id>_graphcut.png` | Graph-cut-refined overlays, produced by default when views are rendered |

</details>

Quick explanation of file name terms used in the tables above:
* `<dataset>` is `translation`, `rotation`, or `public`
* `<method>` is `Harris`, `SIFT`, or `ORB`

## Stage Integration

Stage 1 provides the camera intrinsic matrix and distortion coefficients used to prepare the video frames. 

Stage 2 detects features and matches adjacent frames. When running the full pipeline, its keypoints and matches are passed in memory to Stages 3 and 4, avoiding duplicate feature extraction.

Stage 3 uses those matches to estimate homographies and fundamental matrices, evaluate threshold sensitivity, and build the rotation-clip panorama. Stage 4 uses the Stage 2 correspondences and calibrated intrinsics to estimate its own fundamental matrix, recover the relative pose, and triangulate points. It does not load Stage 3's saved summary as input.

When running a stage on its own, it recomputes the feature and geometry intermediates it needs rather than loading saved outputs from those stages; stages that need calibration still read the Stage 1 calibration file. For Stage 5, `run_all.py` prepares Stage 2 features and pair matches, then runs Stage 4 to select the seed pair before incremental reconstruction. Stage 5 runs on the translation video and, when configured, the public sequence; it skips the rotation clip because pure rotation does not provide a reliable translation for reconstruction. The saved Stage 5 NPZ reconstruction is consumed by the standalone Extension A and E scripts. Extension C is different: its `--extension-c` option supplies KLT correspondences to Stage 5 during the same run and writes a descriptor-versus-KLT comparison.

## Dataset Reference

TUM RGB-D Benchmark:

https://vision.in.tum.de/data/datasets/rgbd-dataset

Sequence: `freiburg1_xyz`

J. Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems," IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2012.

The public dataset should be used in accordance with its original redistribution and attribution terms.
