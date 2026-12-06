"""Extension A reference implementation: sparse bundle adjustment of Stage 5 maps.
Review and adapt under the course AI policy. Uses the Stage 5 pose convention.
Run this file from the repository root; it does not overwrite Stage 5 outputs.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation
import config as c
from stage5_sfm import load_groundtruth, trajectory_metrics


def read_model(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def subset(model, count):
    """Keep chronological cameras and landmarks observed by >=2 kept cameras."""
    n = min(int(count), len(model['rotations']))
    m = model['camera_indices'] < n
    p = model['point_indices']
    support = np.bincount(p[m], minlength=len(model['points_3d']))
    keep = np.flatnonzero(support >= 2)
    m &= support[p] >= 2
    remap = np.full(len(support), -1, dtype=int)
    remap[keep] = np.arange(len(keep))
    out = dict(model)
    for k in ('rotations','translations','frame_indices','frame_ids'):
        out[k] = model[k][:n].copy()
    out['points_3d'] = model['points_3d'][keep].copy()
    out['camera_indices'] = model['camera_indices'][m].copy()
    out['point_indices'] = remap[p[m]]
    out['points_2d'] = model['points_2d'][m].copy()
    if len(keep) == 0 or len(np.unique(out['camera_indices'])) != n:
        raise ValueError('Subset has cameras without shared landmarks.')
    return out


def project(model):
    ci, pi = model['camera_indices'], model['point_indices']
    q = np.einsum('nij,nj->ni', model['rotations'][ci], model['points_3d'][pi]) + model['translations'][ci]
    h = q @ model['K'].T
    z = h[:, 2]
    safe_z = np.where(np.abs(z) > 1e-9, z, np.where(z < 0, -1e-9, 1e-9))
    return h[:, :2] / safe_z[:, None], q[:, 2]


def rmse(model, observed=None):
    uv, depth = project(model)
    target = model['points_2d'] if observed is None else observed
    return float(np.sqrt(np.mean(np.sum((uv - target)**2, axis=1))))


def bundle_adjust(model, loss='huber', f_scale=1.5, max_nfev=30, observed=None):
    """Jointly refine cameras and landmarks with a 7-DOF similarity gauge fixed.
    Anchor the first camera pose and one nonzero translation coordinate of a
    second camera in the first-camera coordinate system. Intrinsics stay fixed.
    """
    tic = perf_counter()
    R, t, X = (np.asarray(model[k], float) for k in ('rotations','translations','points_3d'))
    n, p = len(R), len(X)
    ci = np.asarray(model['camera_indices'], int)
    pi = np.asarray(model['point_indices'], int)
    uv = np.asarray(model['points_2d'] if observed is None else observed, float)
    K = np.asarray(model['K'], float)
    if n < 2 or not p or not len(uv): raise ValueError('BA needs at least two cameras and observations.')
    if len(np.unique(ci)) != n: raise ValueError('A camera has no observations.')
    # X_local = R0 X_world + t0; first camera becomes [I|0].
    R0, t0 = R[0].copy(), t[0].copy()
    R_local = R @ R0.T
    t_local = t - np.einsum('nij,j->ni', R_local, t0)
    X_local = X @ R0.T + t0
    R_local[0] = np.eye(3); t_local[0] = 0.
    cams = np.column_stack((Rotation.from_matrix(R_local).as_rotvec(), t_local))
    # Fix only one translation component, not the entire second camera.
    anchor = int(np.argmax(np.linalg.norm(t_local, axis=1)))
    axis = int(np.argmax(np.abs(t_local[anchor])))
    if abs(t_local[anchor,axis]) < 1e-9: raise ValueError('Degenerate scale gauge.')
    fixed = np.zeros(6*n + 3*p, bool)
    fixed[:6] = True
    fixed[6*anchor + 3 + axis] = True
    base = np.r_[cams.ravel(), X_local.ravel()]
    free = np.flatnonzero(~fixed)
    index = np.full(len(base), -1, int); index[free] = np.arange(len(free))
    # Each 2D observation depends on 6 camera and 3 landmark coordinates only.
    deps = np.column_stack((6*ci[:,None]+np.arange(6), 6*n+3*pi[:,None]+np.arange(3)))
    cols = index[deps]
    rows = np.broadcast_to(np.arange(2*len(uv)).reshape(-1,2,1), (len(uv),2,9))
    cols = np.broadcast_to(cols[:,None,:], rows.shape)
    valid = cols >= 0
    sparsity = coo_matrix((np.ones(valid.sum(),dtype=np.int8), (rows[valid],cols[valid])), shape=(2*len(uv),len(free))).tocsr()

    def unpack(v):
        a = base.copy(); a[free] = v
        poses = a[:6*n].reshape(n,6)
        return Rotation.from_rotvec(poses[:,:3]).as_matrix(), poses[:,3:], a[6*n:].reshape(p,3)

    def residual(v):
        rr, tt, xx = unpack(v)
        q = np.einsum('nij,nj->ni',rr[ci],xx[pi]) + tt[ci]
        h = q @ K.T; z = h[:,2]
        z = np.where(np.abs(z)>1e-9,z,np.where(z<0,-1e-9,1e-9))
        return (h[:,:2]/z[:,None]-uv).ravel()

    fit = least_squares(
    residual,
    base[free],
    jac_sparsity=sparsity,
    method='trf',
    tr_solver='lsmr',
    tr_options={'maxiter': 300},
    x_scale=1.0,
    loss=loss,
    f_scale=f_scale,
    max_nfev=max_nfev,
    ftol=1e-8,
    xtol=1e-10,
    gtol=1e-8,
    verbose=2
)
    rr, tt, xx = unpack(fit.x)
    out = dict(model)
    out['rotations'] = rr @ R0
    out['translations'] = tt + np.einsum('nij,j->ni',rr,t0)
    out['points_3d'] = (xx-t0) @ R0
    # Record optimizer termination and any cheirality problems rather than
    # concealing them. A lower reprojection error does not guarantee lower ATE.
    depth = project(out)[1]
    info = dict(runtime_s=perf_counter()-tic, nfev=fit.nfev, converged=bool(fit.success),
                optimizer_status=int(fit.status), message=str(fit.message),
                negative_depth_observations=int(np.count_nonzero(depth<=0)),
                optimality=float(fit.optimality))
    return out, info


def groundtruth(model):
    paths = sorted(p for p in c.PUBLIC_RGB.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg'))
    times = {int(f):float(paths[int(i)].stem) for f,i in zip(model['frame_indices'],model['frame_ids'])}
    gt_path = getattr(c,'PUBLIC_GROUNDTRUTH', c.DATA/'public'/'rgbd_dataset_freiburg1_xyz'/'groundtruth.txt')
    return load_groundtruth(gt_path,times)


def scores(model, gt=None):
    out = {'reprojection_rmse_px':rmse(model)}
    if gt is not None:
        poses = {int(f):(R,t) for f,R,t in zip(model['frame_indices'],model['rotations'],model['translations'])}
        out.update(trajectory_metrics(poses,gt)[0])
    return out


def comparison(before,after,info,label,gt=None):
    a,b = scores(before,gt),scores(after,gt)
    return {'dataset':label,'cameras':len(before['rotations']), 'points':len(before['points_3d']),
            'observations':len(before['points_2d']), **{'before_'+k:v for k,v in a.items()},
            **{'after_'+k:v for k,v in b.items()},**info}


def write_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def plot_comparison(out, row, before, after, gt):
    fig,ax=plt.subplots(figsize=(5,4))
    ax.bar(['Before BA','After BA'],[row['before_reprojection_rmse_px'],row['after_reprojection_rmse_px']]); ax.set_ylabel('Reprojection RMSE (px)'); fig.tight_layout(); fig.savefig(out/'ba_reprojection.png',dpi=150); plt.close(fig)
    if gt is not None:
        def traj(m):
            poses={int(f):(R,t) for f,R,t in zip(m['frame_indices'],m['rotations'],m['translations'])}
            return trajectory_metrics(poses,gt)
        _,_,a,g,_=traj(before); _,_,b,_,_=traj(after)
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,j in zip(axes,(1,2)):
            ax.plot(g[:,0],g[:,j],label='Ground truth'); ax.plot(a[:,0],a[:,j],'--',label='Before BA'); ax.plot(b[:,0],b[:,j],':',label='After BA'); ax.set(xlabel='X (m)',ylabel='XYZ'[j]+' (m)'); ax.set_aspect('equal',adjustable='datalim'); ax.legend()
        fig.tight_layout(); fig.savefig(out/'ba_trajectory.png',dpi=150); plt.close(fig)


def run_dataset(label, input_root, output_root, max_nfev, experiments):
    path=input_root/label/'stage5_reconstruction.npz'; model=read_model(path)
    out=output_root/label; out.mkdir(parents=True,exist_ok=True)
    gt=groundtruth(model) if label=='public' else None
    print(f'BA {label}: {len(model["rotations"])} cameras, {len(model["points_3d"])} points',flush=True)
    optimized,info=bundle_adjust(model,max_nfev=max_nfev)
    row=comparison(model,optimized,info,label,gt)
    row['loss']='huber'; row['f_scale_px']=1.5
    write_rows(out/'ba_summary.csv',[row]); np.savez_compressed(out/'ba_reconstruction.npz',**optimized)
    plot_comparison(out,row,model,optimized,gt)
    print('BA summary:',row,flush=True)
    if not experiments: return
    # Runtime experiment: same initial map, chronological subsets, same solver budget.
    rows=[]
    for n in sorted(set(min(len(model['rotations']),k) for k in (10,20,40,len(model['rotations'])))):
        if n==len(model['rotations']): r=dict(row)
        else:
            small=subset(model,n); fit,diag=bundle_adjust(small,max_nfev=max_nfev)
            r=comparison(small,fit,diag,label,gt)
        rows.append(r); print(f'Runtime sweep {label}: {n} cameras, {r["runtime_s"]:.3f}s',flush=True)
    write_rows(out/'ba_runtime_sweep.csv',rows)
    fig,ax=plt.subplots(); ax.plot([r['cameras'] for r in rows],[r['runtime_s'] for r in rows],'o-'); ax.set(xlabel='Cameras',ylabel='BA runtime (s)'); fig.tight_layout(); fig.savefig(out/'ba_runtime_sweep.png',dpi=150); plt.close(fig)
    # Identical corruption for linear/Huber, same clean evaluation observations.
    small=subset(model,min(20,len(model['rotations'])))
    clean=small['points_2d']; noisy=clean.copy(); rng=np.random.default_rng(4580)
    chosen=rng.choice(len(clean),max(1,round(.05*len(clean))),replace=False); noisy[chosen]+=rng.normal(0,20,(len(chosen),2))
    mask=np.ones(len(clean),bool); mask[chosen]=False
    outliers=[]
    for loss in ('linear','huber'):
        fit,diag=bundle_adjust(small,loss=loss,max_nfev=max_nfev,observed=noisy)
        r=comparison(small,fit,diag,label,gt)
        pred,_=project(fit)
        r.update(loss=loss, outlier_fraction=len(chosen)/len(clean), noise_sigma_px=20.,
                 noisy_rmse_px=rmse(fit,noisy), uncorrupted_observation_rmse_px=float(np.sqrt(np.mean(np.sum((pred[mask]-clean[mask])**2,axis=1)))))
        outliers.append(r); print('Outlier experiment:',r,flush=True)
    write_rows(out/'ba_outlier_ablation.csv',outliers)
    fig,ax=plt.subplots(); ax.bar([r['loss'] for r in outliers],[r['uncorrupted_observation_rmse_px'] for r in outliers]); ax.set_ylabel('RMSE on uncorrupted observations (px)'); fig.tight_layout(); fig.savefig(out/'ba_outlier_ablation.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=('translation','public','both'),default='both'); p.add_argument('--test',action='store_true',help='Use saved 20-keyframe Stage 5 models'); p.add_argument('--experiments',action='store_true'); p.add_argument('--max-nfev',type=int,default=30); a=p.parse_args()
    if a.max_nfev<1: p.error('--max-nfev must be positive')
    source=c.OUTPUT/('stage5_test' if a.test else 'stage5'); dest=c.OUTPUT/('extension_a_test' if a.test else 'extension_a')
    for label in ('translation','public') if a.dataset=='both' else (a.dataset,): run_dataset(label,source,dest,a.max_nfev,a.experiments)

if __name__=='__main__': main()

