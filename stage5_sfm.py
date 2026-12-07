"""Stage 5: incremental monocular SfM. Poses are world-to-camera (R,t)."""
import csv
from pathlib import Path
from time import perf_counter
from collections import Counter
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
import config as c
from stage2_features import features, match_descriptors
from stage3_estimation import ransac_fundamental
from stage4_geometry import (essential_from_fundamental, project_essential,
                             select_pose, triangulate_linear, refine_points)


def prepare_features(frames, ratio=0.75):
    """Same data format as Stage 2, without writing Stage 2 reports."""
    cache, pairs = {}, {}
    for method in ('Harris', 'SIFT', 'ORB'):
        cache[method] = [features(im, method) for im in frames]
        pairs[method] = []
        for i, ((p, a), (q, b)) in enumerate(zip(cache[method], cache[method][1:])):
            pairs[method].append(dict(i=i, j=i+1, points1=p, points2=q,
                                      matches=match_descriptors(a, b, method, ratio)))
    return cache, pairs


def center(pose):
    R, t = pose
    return -R.T @ t


def projection(K, pose):
    R, t = pose
    return K @ np.column_stack((R, t))


def project(K, pose, X):
    X = np.asarray(X, float).reshape(-1, 3)
    R, t = pose
    q = X @ R.T + t
    h = q @ K.T
    uv = np.full((len(X), 2), np.nan)
    ok = (q[:, 2] > 1e-8) & np.isfinite(h).all(axis=1)
    uv[ok] = h[ok, :2] / h[ok, 2, None]
    return uv


def errors(K, pose, X, uv):
    e = np.linalg.norm(project(K, pose, X) - uv, axis=1)
    return np.where(np.isfinite(e), e, np.inf)


def valid_points(K, a, b, X, u, v, threshold=3., min_angle=1.):
    X = np.asarray(X).reshape(-1, 3)
    ra, rb = X-center(a), X-center(b)
    denom = np.linalg.norm(ra, axis=1)*np.linalg.norm(rb, axis=1)
    cosine = np.sum(ra*rb, axis=1)/np.maximum(denom, 1e-15)
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return (np.isfinite(X).all(axis=1) & (angles >= min_angle) &
            (errors(K, a, X, u) <= threshold) & (errors(K, b, X, v) <= threshold))


def initialize(
    K,
    cache,
    pair_data,
    result,
    threshold,
    min_seed_points=25,
    allow_alternative_seeds=True,
):
    """Prefer the actual Stage 4 pair; reject an unusable low-parallax seed."""
    a = (np.eye(3), np.zeros(3))
    method = result['summary']['selected_method']
    i, j = result['seed_indices']
    m = np.asarray(result['inlier_matches'], int)
    b = (result['R'], result['t'].reshape(3))
    X = np.asarray(result['points_3d'])
    seed_pair = next(
        (pair for pair in pair_data.get(method, [])
         if pair['i'] == i and pair['j'] == j),
        None,
    )
    if seed_pair is not None:
        tracked = set(map(tuple, np.asarray(seed_pair['matches'], int)))
        keep = np.asarray([tuple(match) in tracked for match in m], dtype=bool)
        m, X = m[keep], X[keep]
    u, v = cache[method][i][0][m[:,0]], cache[method][j][0][m[:,1]]
    ok = valid_points(K, a, b, X, u, v, threshold)
    if ok.sum() >= min_seed_points:
        return method, i, j, b, X[ok], m[ok], 'Stage 4 selected pair'
    if not allow_alternative_seeds:
        raise RuntimeError(
            f'Selected Stage 4 seed has only {ok.sum()} valid tracked points; '
            f'at least {min_seed_points} are required for this reconstruction.'
        )
    # Stage 4 ranks by F inliers; that alone can favor weak-baseline pairs.
    # Try strong alternative Stage 4-style pairs (including nonadjacent views).
    print('Stage 4 seed has too few valid parallax points; trying alternative pairs.')
    candidates = []
    for method in ('SIFT', 'Harris', 'ORB'):
        for pair in pair_data[method]:
            i, j, m = pair['i'], pair['j'], pair['matches']
            if len(m) >= 25:
                candidates.append((len(m), method, i, j, m))
        # Wider baseline if adjacent frames are almost identical.
        for i in range(0, len(cache[method])-2, 3):
            j = min(i+3, len(cache[method])-1)
            m = match_descriptors(cache[method][i][1], cache[method][j][1], method, c.RATIO)
            if len(m) >= 25:
                candidates.append((len(m), method, i, j, m))
    best = None
    for _, method, i, j, m in sorted(candidates, key=lambda z:z[0], reverse=True)[:24]:
        u, v = cache[method][i][0][m[:,0]], cache[method][j][0][m[:,1]]
        try:
            F, mask = ransac_fundamental(u, v, thresh=threshold, seed=i)
            m, u, v = m[mask], u[mask], v[mask]
            R, t, X, _ = select_pose(project_essential(essential_from_fundamental(F,K)), K,u,v)
            b = (R, t.reshape(3))
            ok = valid_points(K,a,b,X,u,v,threshold)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
        if ok.sum() >= 25 and (best is None or ok.sum() > len(best[4])):
            best = (method,i,j,b,X[ok],m[ok],'Alternative Stage 4 geometry pair')
    if best is None:
        raise RuntimeError('No seed with >=25 valid points. Check translation, matching, and calibration.')
    return best


def register_camera(K, X, uv, threshold=3.):
    """Register a frame using permitted PnP RANSAC and 2D/3D correspondences."""
    if len(X) < 8:
        return None, np.empty(0, int)
    # OpenCV's pinhole PnP ignores skew. Remove skew from pixel coordinates
    # and use a zero-skew intrinsic matrix, preserving the original geometry.
    K0 = K.copy()
    uv0 = np.asarray(uv, float).copy()
    uv0[:,0] -= K[0,1]*(uv0[:,1]-K[1,2])/K[1,1]
    K0[0,1] = 0.
    try:
        success, rv, tv, inds = cv2.solvePnPRansac(
            np.ascontiguousarray(X, dtype=np.float64),
            np.ascontiguousarray(uv0, dtype=np.float64), K0, None,
            iterationsCount=1000, reprojectionError=float(threshold),
            confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return None, np.empty(0,int)
    if not success or inds is None or len(inds) < 8:
        return None, np.empty(0,int)
    pose = (Rotation.from_rotvec(rv.ravel()).as_matrix(), tv.ravel())
    # Check positive depth and reprojection in the actual intrinsic model.
    inds = inds.ravel()
    inds = inds[errors(K,pose,X[inds],uv[inds]) <= threshold]
    if len(inds) < 8:
        return None, np.empty(0,int)
    return pose, inds


def reconstruct(
    K,
    cache,
    pair_data,
    stage4_result,
    ratio=.75,
    threshold=3.,
    progress=True,
    min_seed_points=25,
    allow_alternative_seeds=True,
):
    method, i, j, b, X0, m, seed_reason = initialize(
        K,
        cache,
        pair_data,
        stage4_result,
        threshold,
        min_seed_points=min_seed_points,
        allow_alternative_seeds=allow_alternative_seeds,
    )
    data = cache[method]
    n = len(data)
    poses = {i:(np.eye(3),np.zeros(3)), j:b}
    points, tracks = {}, {}
    obs_to_point = {}  # (frame index, keypoint index) -> landmark ID
    next_id = 0
    growth = []
    snapshots = []
    order = [i,j]
    match_cache = {}
    provided_matches = {}
    for pair in pair_data.get(method, []):
        first, second = sorted((pair['i'], pair['j']))
        matches = np.asarray(pair['matches'], dtype=int).reshape(-1, 2)
        provided_matches[first, second] = (
            matches if pair['i'] == first else matches[:, ::-1]
        )

    def add_point(X, observations):
        nonlocal next_id
        pid = next_id; next_id += 1
        points[pid] = np.asarray(X,float)
        tracks[pid] = dict(observations)
        for f,k in observations:
            obs_to_point[(f,k)] = pid
        return pid

    def attach(pid,f,k):
        if f in tracks[pid] or (f,k) in obs_to_point:
            return False
        tracks[pid][f] = k; obs_to_point[(f,k)] = pid
        return True

    def merge(p,q):
        # Merge duplicate landmarks only if observations do not conflict and
        # one existing 3D estimate explains the combined track.
        if p == q or p not in points or q not in points:
            return
        a,b = tracks[p],tracks[q]
        if any(f in a and a[f] != k for f,k in b.items()):
            return
        combined = {**a, **b}
        options = []
        for candidate in (points[p],points[q]):
            e = [errors(K,poses[f],candidate[None],data[f][0][k:k+1])[0]
                 for f,k in combined.items()]
            if max(e) <= threshold:
                options.append((np.mean(e),candidate))
        if not options:
            return
        points[p] = min(options,key=lambda z:z[0])[1].copy()
        tracks[p] = combined
        for f,k in combined.items(): obs_to_point[(f,k)] = p
        del points[q]; del tracks[q]

    def get_matches(f,g):
        a,b = sorted((f,g))
        if (a,b) not in match_cache:
            if (a,b) in provided_matches:
                match_cache[a,b] = provided_matches[a,b]
            else:
                match_cache[a,b] = match_descriptors(
                    data[a][1],data[b][1],method,ratio
                )
        m = match_cache[a,b]
        return m if f==a else m[:,::-1]

    def log(f, count):
        growth.append(dict(step=len(poses), frame_index=f, points=len(points),
                           mean_track_length=float(np.mean([len(t) for t in tracks.values()])),
                           pnp_inliers=count))
        if progress:
            snapshots.append((len(poses), np.array(list(points.values())), np.array([center(poses[g]) for g in order])))
            print(f'  registered keyframe {f}: {len(poses)}/{n} cameras, {len(points)} points, {count} PnP inliers', flush=True)

    for X,(k,l) in zip(X0,m): add_point(X,[(i,int(k)),(j,int(l))])
    log(j,0)
    remaining = set(range(n))-set(poses)
    # Work in both directions from the initialization pair. Retry failed
    # frames once new nearby cameras have been registered.
    while remaining:
        changed = False
        for f in sorted(remaining, key=lambda f:(min(abs(f-g) for g in poses),f)):
            neighbors = sorted(poses,key=lambda g:abs(f-g))[:4]
            match_sets = {g:get_matches(g,f) for g in neighbors}
            votes = Counter()
            for g,mm in match_sets.items():
                for k,l in mm:
                    pid = obs_to_point.get((g,int(k)))
                    if pid is not None: votes[(pid,int(l))] += 1
            # One-to-one map between 3D landmarks and new 2D keypoints.
            used_p,used_k,correspondences = set(),set(),[]
            for (pid,k),v in votes.most_common():
                if pid not in used_p and k not in used_k:
                    correspondences.append((pid,k)); used_p.add(pid); used_k.add(k)
            if len(correspondences)<8: continue
            pids,ks = map(np.asarray,zip(*correspondences))
            X = np.array([points[p] for p in pids]); uv = data[f][0][ks]
            pose,inliers = register_camera(K,X,uv,threshold)
            if pose is None: continue
            poses[f] = pose; order.append(f); remaining.remove(f); changed=True
            for idx in inliers: attach(int(pids[idx]),f,int(ks[idx]))
            # Extend tracks first, merge consistent duplicates, then triangulate.
            for g,mm in match_sets.items():
                for k,l in mm:
                    k,l = int(k),int(l)
                    p,q = obs_to_point.get((g,k)),obs_to_point.get((f,l))
                    if p is not None and q is not None:
                        merge(p,q)
                    elif p is not None:
                        if errors(K,pose,points[p][None],data[f][0][l:l+1])[0]<=threshold:
                            attach(p,f,l)
                    elif q is not None:
                        if errors(K,poses[g],points[q][None],data[g][0][k:k+1])[0]<=threshold:
                            attach(q,g,k)
                new = [(int(k),int(l)) for k,l in mm
                       if (g,int(k)) not in obs_to_point and (f,int(l)) not in obs_to_point]
                if not new: continue
                new = np.asarray(new,int)
                u,v = data[g][0][new[:,0]],data[f][0][new[:,1]]
                P,Q = projection(K,poses[g]),projection(K,pose)
                with np.errstate(divide='ignore',invalid='ignore'):
                    X = triangulate_linear(P,Q,u,v)
                ok = valid_points(K,poses[g],pose,X,u,v,threshold)
                if not ok.any(): continue
                X,u,v,new = X[ok],u[ok],v[ok],new[ok]
                with np.errstate(divide='ignore',invalid='ignore'):
                    X = refine_points(P,Q,u,v,X)
                ok = valid_points(K,poses[g],pose,X,u,v,threshold)
                for x,(k,l) in zip(X[ok],new[ok]):
                    if (g,int(k)) not in obs_to_point and (f,int(l)) not in obs_to_point:
                        add_point(x,[(g,int(k)),(f,int(l))])
            log(f,len(inliers))
        if not changed: break
    return dict(K=K,poses=poses,points=points,tracks=tracks,keypoints=[x[0] for x in data],
                growth=growth,snapshots=snapshots,order=order,seed=(i,j),seed_reason=seed_reason,method=method,
                skipped=sorted(remaining),threshold=threshold)


# Evaluation conventions follow Section 8 of the ECE 4580 Default Final Project.
def umeyama(src,dst):
    src,dst=np.asarray(src,float),np.asarray(dst,float)
    S,D=src-src.mean(0),dst-dst.mean(0)
    variance=np.mean(np.sum(S*S,axis=1))
    if variance<1e-15: raise ValueError('Estimated trajectory has no measurable translation.')
    U,s,Vt=np.linalg.svd(D.T@S/len(src)); J=np.eye(3)
    J[-1,-1]=np.sign(np.linalg.det(U@Vt))
    R=U@J@Vt; scale=np.sum(s*np.diag(J))/variance
    return scale,R,dst.mean(0)-scale*R@src.mean(0)


def camera_to_world(pose):
    R,t=pose; T=np.eye(4); T[:3,:3]=R.T; T[:3,3]=-R.T@t
    return T


def load_groundtruth(path, timestamps, max_dt=.025):
    """TUM timestamp tx ty tz qx qy qz qw; nearest time within 25 ms."""
    raw=np.loadtxt(path,comments='#',ndmin=2)
    raw=raw[np.argsort(raw[:,0])]; times=raw[:,0]
    result={}
    for f,ts in timestamps.items():
        j=np.searchsorted(times,ts)
        candidates=[k for k in (j-1,j) if 0<=k<len(times)]
        if not candidates: continue
        j=min(candidates,key=lambda k:abs(times[k]-ts))
        if abs(times[j]-ts)>max_dt: continue
        T=np.eye(4); T[:3,3]=raw[j,1:4]
        T[:3,:3]=Rotation.from_quat(raw[j,4:8]).as_matrix(); result[f]=T
    return result


def trajectory_metrics(poses,gt):
    common=sorted(set(poses)&set(gt))
    if len(common)<3: raise ValueError('Need at least three timestamp-matched camera poses.')
    est=np.array([center(poses[f]) for f in common]); truth=np.array([gt[f][:3,3] for f in common])
    s,R,t=umeyama(est,truth)
    aligned={}
    for f in common:
        T=camera_to_world(poses[f]); T[:3,:3]=R@T[:3,:3]; T[:3,3]=s*R@T[:3,3]+t; aligned[f]=T
    positions=np.array([aligned[f][:3,3] for f in common]); err=np.linalg.norm(positions-truth,axis=1)
    out={'ate_rmse_m':float(np.sqrt(np.mean(err**2))), 'sim3_scale':float(s), 'matched_gt_poses':len(common)}
    # Gaps are in the selected keyframe index, not the compressed registered list.
    for gap in (1,10):
        values=[]
        for f in common:
            if f+gap not in aligned: continue
            A=np.linalg.inv(aligned[f])@aligned[f+gap]
            B=np.linalg.inv(gt[f])@gt[f+gap]
            values.append(np.linalg.norm((np.linalg.inv(B)@A)[:3,3]))
        out[f'rpe_{gap}_rmse_m']=float(np.sqrt(np.mean(np.square(values)))) if values else None
        out[f'rpe_{gap}_pairs']=len(values)
    return out,common,positions,truth,err


def write_csv(path, rows):
    if not rows: return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def summarize(model):
    K,poses,points,tracks,kp=(model[k] for k in ('K','poses','points','tracks','keypoints'))
    per_frame={f:[] for f in poses}; all_errors=[]; lengths=[]
    for pid,track in tracks.items():
        for f,k in track.items():
            e=errors(K,poses[f],points[pid][None],kp[f][k:k+1])[0]
            per_frame[f].append(e); all_errors.append(e); lengths.append(len(track))
    e=np.asarray(all_errors)
    metrics=dict(registered_keyframes=len(poses),total_keyframes=len(kp),num_3d_points=len(points),
                 mean_track_length=float(np.mean([len(t) for t in tracks.values()])),
                 mean_reprojection_error_px=float(e.mean()),reprojection_rmse_px=float(np.sqrt(np.mean(e**2))),
                 observations=len(e))
    rows=[]
    for f in sorted(poses):
        ls=[len(t) for t in tracks.values() if f in t]
        rows.append(dict(keyframe_index=f,track_count=len(ls),mean_track_length=float(np.mean(ls)) if ls else 0.,
                         mean_reprojection_error_px=float(np.mean(per_frame[f])) if ls else None))
    return metrics,rows


def save_model(model,out,ids):
    poses,points,tracks,kp=(model[k] for k in ('poses','points','tracks','keypoints'))
    frames=sorted(poses); pids=sorted(points); ci={f:i for i,f in enumerate(frames)}; pi={p:i for i,p in enumerate(pids)}
    obs=[(ci[f],pi[p],*kp[f][k]) for p in pids for f,k in tracks[p].items()]
    obs=np.asarray(obs,float).reshape(-1,4)
    X=np.array([points[p] for p in pids]); C=np.array([center(poses[f]) for f in frames])
    np.savez(out/'stage5_reconstruction.npz',K=model['K'],frame_indices=frames,frame_ids=[ids[f] for f in frames],
             rotations=np.array([poses[f][0] for f in frames]),translations=np.array([poses[f][1] for f in frames]),
             points_3d=X,camera_indices=obs[:,0].astype(int),point_indices=obs[:,1].astype(int),points_2d=obs[:,2:])
    with (out/'stage5_cloud.ply').open('w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n'); np.savetxt(f,X,fmt='%.8g')
    fig=plt.figure(figsize=(9,7)); ax=fig.add_subplot(111,projection='3d')
    ax.scatter(*X.T,s=2,alpha=.45,label='Landmarks'); ax.plot(*C.T,'o-',ms=3,label='Camera centers')
    ax.set(xlabel='X (arbitrary units)',ylabel='Y (arbitrary units)',zlabel='Z (arbitrary units)',title='Stage 5 sparse reconstruction'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'stage5_cloud.png',dpi=150); plt.close(fig)
    # Growth plots and camera count make failed registration visible.
    growth=model['growth']; fig,ax=plt.subplots(figsize=(7,4)); ax.plot([r['step'] for r in growth],[r['points'] for r in growth],'o-'); ax.set(xlabel='Registered cameras',ylabel='3-D landmarks',title='Incremental map growth'); fig.tight_layout(); fig.savefig(out/'stage5_growth.png',dpi=150); plt.close(fig)
    write_csv(out/'stage5_growth.csv',growth)
    # Save a compact sequence of reconstructed map snapshots for the demo.
    snapshots=model['snapshots']; snap=out/'growth_frames'; snap.mkdir(exist_ok=True)
    for old in snap.glob('*.png'): old.unlink()
    for index in sorted(set(np.linspace(0,len(snapshots)-1,min(12,len(snapshots)),dtype=int))):
        k,shown,cc=snapshots[index]
        fig=plt.figure(figsize=(7,5)); ax=fig.add_subplot(111,projection='3d')
        if len(shown): ax.scatter(*shown.T,s=2,alpha=.5)
        ax.scatter(*cc.T,marker='^',s=15)
        ax.set(title=f'{k} registered cameras',xlabel='X',ylabel='Y',zlabel='Z'); fig.tight_layout(); fig.savefig(snap/f'{k:04d}.png',dpi=100); plt.close(fig)


def run_stage5(frames,ids,K,label,stage4_result,feature_cache,pair_data,output=c.OUTPUT/'stage5',
               groundtruth_path=None,public_paths=None,threshold=3.,ratio=.75,sweep=False,
               min_seed_points=25,allow_alternative_seeds=True):
    start=perf_counter(); out=Path(output)/label; out.mkdir(parents=True,exist_ok=True)
    if len(frames)<10: raise ValueError('Stage 5 requires at least ten keyframes.')
    K=np.asarray(K,float)
    print(f'\nStage 5 {label}: {len(frames)} selected keyframes')
    model=reconstruct(
        K,feature_cache,pair_data,stage4_result,ratio,threshold,
        min_seed_points=min_seed_points,
        allow_alternative_seeds=allow_alternative_seeds,
    )
    metrics,rows=summarize(model)
    metrics.update(label=label,method=model['method'],seed_frame1=ids[model['seed'][0]],seed_frame2=ids[model['seed'][1]],
                   seed_reason=model['seed_reason'],threshold_px=threshold,skipped_keyframes=len(model['skipped']),
                   status='ok' if len(model['poses'])>=10 else 'fewer than 10 registered keyframes')
    gt=None
    if label=='public':
        if groundtruth_path is None or public_paths is None: raise ValueError('Public ground truth and image paths required.')
        # The original file name is a TUM RGB timestamp; ids refer to the sorted paths.
        timestamps={f:float(Path(public_paths[ids[f]]).stem) for f in range(len(ids))}
        gt=load_groundtruth(groundtruth_path,timestamps)
        try:
            scores,common,est,truth,err=trajectory_metrics(model['poses'],gt); metrics.update(scores)
            by_frame=dict(zip(common,err))
            for row in rows: row['translation_error_m']=by_frame.get(row['keyframe_index'])
            fig,axes=plt.subplots(1,2,figsize=(11,5))
            for ax,a,b in zip(axes,(0,0),(1,2)):
                ax.plot(truth[:,a],truth[:,b],label='Ground truth'); ax.plot(est[:,a],est[:,b],'--',label='Aligned estimate'); ax.set_aspect('equal',adjustable='datalim'); ax.set(xlabel='XYZ'[a]+' (m)',ylabel='XYZ'[b]+' (m)'); ax.legend()
            fig.tight_layout(); fig.savefig(out/'stage5_trajectory.png',dpi=150); plt.close(fig)
            fig,axes=plt.subplots(3,1,figsize=(8,8),sharex=True); axes[0].plot(common,err,'o-'); axes[0].set_ylabel('Position error (m)')
            axes[1].plot([r['keyframe_index'] for r in rows],[r['track_count'] for r in rows]); axes[1].set_ylabel('Track count')
            axes[2].plot([r['keyframe_index'] for r in rows],[r['mean_track_length'] for r in rows]); axes[2].set(ylabel='Mean track length',xlabel='Selected keyframe index'); fig.tight_layout(); fig.savefig(out/'stage5_drift.png',dpi=150); plt.close(fig)
        except ValueError as e:
            metrics['evaluation_error']=str(e); print('WARNING:',e)
    else:
        # Without GT, track count and per-view reprojection error are drift indicators, not metric drift.
        fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True); x=[r['keyframe_index'] for r in rows]
        axes[0].plot(x,[r['mean_reprojection_error_px'] for r in rows]); axes[0].set_ylabel('Mean reprojection (px)')
        axes[1].plot(x,[r['track_count'] for r in rows]); axes[1].set(xlabel='Selected keyframe index',ylabel='Track count'); fig.tight_layout(); fig.savefig(out/'stage5_drift_indicators.png',dpi=150); plt.close(fig)
    save_model(model,out,ids)
    for row in rows: row['source_frame_id']=ids[row['keyframe_index']]
    write_csv(out/'stage5_per_keyframe.csv',rows)
    metrics['runtime_s']=perf_counter()-start
    write_csv(out/'stage5_summary.csv',[metrics]); print('Stage 5 summary:',metrics,flush=True)
    if sweep:
        sweep_rows=[]
        for th in (1.5,3.,5.):
            try:
                mm=model if th==threshold else reconstruct(K,feature_cache,pair_data,stage4_result,ratio,th,False)
                stats,_=summarize(mm); row={'threshold_px':th,**stats,'ate_rmse_m':None}
                if gt is not None:
                    try: row['ate_rmse_m']=trajectory_metrics(mm['poses'],gt)[0]['ate_rmse_m']
                    except ValueError: pass
                sweep_rows.append(row)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
                print(f'Sweep {th}px failed: {e}')
        write_csv(out/'stage5_threshold_sweep.csv',sweep_rows)
        if sweep_rows:
            fig,axes=plt.subplots(2,1,figsize=(7,6),sharex=True); x=[r['threshold_px'] for r in sweep_rows]
            axes[0].plot(x,[r['registered_keyframes'] for r in sweep_rows],'o-'); axes[0].set_ylabel('Registered cameras')
            axes[1].plot(x,[r['mean_reprojection_error_px'] for r in sweep_rows],'o-'); axes[1].set(xlabel='Threshold (px)',ylabel='Mean reprojection (px)'); fig.tight_layout(); fig.savefig(out/'stage5_threshold_sweep.png',dpi=150); plt.close(fig)
    if len(model['poses'])<10: print('WARNING: Stage 5 minimum not met; improve initialization/overlap.')
    return model,metrics

