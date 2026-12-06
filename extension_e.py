"""Extension E: plane segmentation of saved Stage 5 reconstructions."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order


def cloud_scale(X):
    # Monocular SfM has arbitrary scale; use a robust cloud diameter.
    s = np.linalg.norm(np.percentile(X, 95, axis=0) - np.percentile(X, 5, axis=0))
    if not np.isfinite(s) or s <= 1e-12:
        raise ValueError('Degenerate point cloud.')
    return s


def estimate_normals(X, neighbors=20):
    k = min(neighbors, len(X))
    _, ids = cKDTree(X).query(X, k=k)
    local = X[ids]
    local -= local.mean(axis=1, keepdims=True)
    _, vec = np.linalg.eigh(np.einsum('nki,nkj->nij', local, local))
    return vec[:, :, 0]


def cluster_points(X, normals, scale, clusters=8, seed=42):
    # n*n^T makes the normal feature invariant to normal sign.
    N = np.einsum('ni,nj->nij', normals, normals)
    A = np.column_stack(((X - np.median(X, axis=0)) / scale,
                         N.reshape(-1, 9)))
    k = min(clusters, len(np.unique(A, axis=0)))
    _, labels = kmeans2(A, k, iter=40, minit='++', seed=seed)
    return labels


def fit_plane(X):
    center = X.mean(axis=0)
    _, s, vt = np.linalg.svd(X - center, full_matrices=False)
    if len(s) < 2 or s[1] <= max(s[0], 1e-12) * 1e-8:
        return None
    n = vt[-1]
    return np.r_[n, -n @ center]


def segment_planes(X, threshold, clusters=None, iterations=600, min_support=20,
                   max_planes=15, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.full(len(X), -1, dtype=int)
    planes = []
    remaining = np.arange(len(X))
    while len(remaining) >= min_support and len(planes) < max_planes:
        Q = X[remaining]
        groups = [np.arange(len(Q))] if clusters is None else [
            np.flatnonzero(clusters[remaining] == k) for k in np.unique(clusters[remaining])]
        groups = [g for g in groups if len(g) >= 3]
        if not groups:
            break
        best, best_count, best_error = None, 0, np.inf
        # Sample within position/normal clusters, score on all remaining points.
        for i in range(iterations):
            g = groups[i % len(groups)]
            a, b, c = Q[rng.choice(g, 3, replace=False)]
            n = np.cross(b-a, c-a)
            norm = np.linalg.norm(n)
            if norm <= 1e-10 * max(np.linalg.norm(b-a)*np.linalg.norm(c-a), 1e-20):
                continue
            n /= norm
            p = np.r_[n, -n @ a]
            d = np.abs(np.einsum('ij,j->i', Q, n) + p[3])
            mask = d <= threshold
            count = int(mask.sum())
            error = float(d[mask].mean()) if count else np.inf
            if count > best_count or (count == best_count and error < best_error):
                best, best_count, best_error = mask, count, error
        if best is None or best_count < min_support:
            break
        # Refit the consensus set with total least squares.
        p = fit_plane(Q[best])
        if p is None:
            break
        for _ in range(3):
            mask = np.abs(Q @ p[:3] + p[3]) <= threshold
            if mask.sum() < min_support:
                break
            refined = fit_plane(Q[mask])
            if refined is None:
                break
            p = refined
        mask = np.abs(Q @ p[:3] + p[3]) <= threshold
        if mask.sum() < min_support:
            break
        labels[remaining[mask]] = len(planes)
        planes.append(p)
        remaining = remaining[~mask]
    return labels, np.asarray(planes).reshape(-1, 4)


def write_csv(path, rows):
    fields = list(rows[0]) if rows else ['plane','a','b','c','d','points']
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def colors(n):
    return (plt.get_cmap('tab20')(np.arange(n) % 20)[:, :3] * 255).astype(np.uint8)


def save_cloud(X, labels, planes, out):
    rgb = np.full((len(X), 3), 145, np.uint8)
    assigned = labels >= 0
    rgb[assigned] = colors(len(planes))[labels[assigned]]
    with open(out / 'segmented_cloud.ply', 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        np.savetxt(f, np.column_stack((X, rgb)), fmt=['%.8g']*3+['%d']*3)
    fig = plt.figure(figsize=(11, 5))
    for i, (title, col) in enumerate([('Stage 5 baseline', 'gray'), ('Extension E: planar regions', rgb/255)], 1):
        ax = fig.add_subplot(1, 2, i, projection='3d')
        ax.scatter(*X.T, c=col, s=3, alpha=.8)
        ax.set(title=title, xlabel='X', ylabel='Y', zlabel='Z')
        ax.set_box_aspect(np.maximum(np.ptp(X, axis=0), 1e-9))
    fig.tight_layout(); fig.savefig(out / 'plane_cloud.png', dpi=160); plt.close(fig)


def project_region(X, plane, R, t, K, shape):
    # Orthogonally project observed landmarks onto the fitted world-space plane.
    Y = X - (X @ plane[:3] + plane[3])[:, None] * plane[:3]
    cam = Y @ R.T + t.reshape(1, 3)
    cam = cam[cam[:, 2] > 1e-8]
    mask = np.zeros(shape, np.uint8)
    if len(cam) < 3:
        return mask
    uv = cam @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    uv = uv[np.isfinite(uv).all(axis=1)]
    if len(uv) < 3:
        return mask
    hull = cv2.convexHull(np.clip(uv, -1e6, 1e6).astype(np.float32))
    if cv2.contourArea(hull) < 12:
        return mask
    cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 1)
    return mask


def graph_cut_region(image, prior):
    # Binary s-t graph cut per plane. Unary: signed distance to projected hull.
    # Pairwise: contrast-sensitive Potts cost on a 4-connected pixel grid.
    ys, xs = np.where(prior)
    if not len(xs):
        return prior
    h, w = prior.shape
    pad = 24
    x0, x1 = max(0, xs.min()-pad), min(w, xs.max()+pad+1)
    y0, y1 = max(0, ys.min()-pad), min(h, ys.max()+pad+1)
    crop = image[y0:y1, x0:x1]
    p = prior[y0:y1, x0:x1]
    ch, cw = p.shape
    s = min(1., 280 / max(ch, cw))
    size = (max(2, round(cw*s)), max(2, round(ch*s)))
    p = cv2.resize(p, size, interpolation=cv2.INTER_NEAREST)
    if not p.any() or p.all():
        return prior.copy()
    I = cv2.resize(crop, size, interpolation=cv2.INTER_AREA).astype(float)/255
    hh, ww = p.shape
    signed = cv2.distanceTransform(p, cv2.DIST_L2, 5) - cv2.distanceTransform(1-p, cv2.DIST_L2, 5)
    signed = np.clip(signed / max(3., 10*s), -3, 3)
    # Source side is foreground. Source->pixel is background cost.
    Dbg = np.maximum(signed, 0) + .03
    Dfg = np.maximum(-signed, 0) + .03
    n = p.size; source, sink = n, n+1
    idx = np.arange(n).reshape(p.shape)
    a = np.r_[idx[:, :-1].ravel(), idx[:-1, :].ravel()]
    b = np.r_[idx[:, 1:].ravel(), idx[1:, :].ravel()]
    diff = np.sum((I.reshape(-1, 3)[a] - I.reshape(-1, 3)[b])**2, axis=1)
    beta = 1 / max(2*diff.mean(), 1e-6)
    pair = .9*np.exp(-beta*diff) + .025
    rows = np.r_[np.full(n, source), idx.ravel(), a, b]
    cols = np.r_[idx.ravel(), np.full(n, sink), b, a]
    vals = np.maximum(1, np.rint(1000*np.r_[Dbg.ravel(), Dfg.ravel(), pair, pair])).astype(np.int64)
    graph = coo_matrix((vals, (rows, cols)), shape=(n+2, n+2)).tocsr()
    flow = maximum_flow(graph, source, sink).flow
    residual = graph - flow
    residual.data[residual.data <= 0] = 0
    residual.eliminate_zeros()
    reach = breadth_first_order(residual, source, directed=True, return_predecessors=False)
    seg = np.zeros(n+2, np.uint8); seg[reach] = 1
    result = np.zeros_like(prior)
    result[y0:y1, x0:x1] = cv2.resize(seg[:n].reshape(p.shape), (cw,ch), interpolation=cv2.INTER_NEAREST)
    return result


def render_overlay(image, masks, planes, R, t, K):
    # Resolve overlapping regions by positive ray/plane intersection depth.
    h,w = image.shape[:2]
    depth = np.full((h,w), np.inf)
    label = np.full((h,w), -1, int)
    invK = np.linalg.inv(K)
    for j, mask in enumerate(masks):
        y,x = np.where(mask)
        if not len(x):
            continue
        n = R @ planes[j,:3]
        d = planes[j,3] - n @ t.reshape(3)
        rays = np.column_stack((x,y,np.ones(len(x)))) @ invK.T
        denom = rays @ n
        with np.errstate(divide='ignore', invalid='ignore'):
            z = -d / denom
        good = np.isfinite(z) & (z > 0) & (z < depth[y,x])
        depth[y[good],x[good]] = z[good]; label[y[good],x[good]] = j
    overlay = image.copy()
    palette = colors(len(planes))[:, ::-1]  # RGB to BGR
    for j in range(len(planes)):
        m = label == j
        overlay[m] = (.48*image[m] + .52*palette[j]).astype(np.uint8)
    return overlay


def read_frames(dataset, wanted, K, c):
    # Use original frame IDs saved by Stage 5, not a new keyframe selection.
    wanted = set(map(int, wanted))
    if dataset == 'public':
        paths = sorted(p for p in c.PUBLIC_RGB.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg'))
        dist = np.asarray(c.PUBLIC_DIST, float)
        source = ((i, cv2.imread(str(paths[i]))) for i in sorted(wanted))
        cap = None
    else:
        with np.load(c.OUTPUT / 'stage1' / 'calibration.npz') as cal:
            dist = np.r_[cal['dist'][:2], 0., 0., 0.]
        cap = cv2.VideoCapture(str(c.TRANSLATION_VIDEO))
        if not cap.isOpened():
            raise ValueError('Cannot open translation video.')
        def video_frames():
            for i in range(max(wanted)+1):
                ok, im = cap.read()
                if not ok:
                    break
                if i in wanted:
                    yield i, im
        source = video_frames()
    seen = set()
    try:
        for i, im in source:
            if im is None:
                raise ValueError(f'Cannot read source frame {i}.')
            h,w = im.shape[:2]
            s = min(1.,1280/w,720/h)
            im = cv2.resize(im,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA)
            seen.add(i)
            yield i, cv2.undistort(im,K,dist)
    finally:
        if cap is not None:
            cap.release()
    if seen != wanted:
        raise ValueError(f'Missing source frame IDs: {sorted(wanted-seen)}')


def save_overlays(model, X, labels, planes, dataset, out, c, nviews, refine):
    ids = model['frame_ids']; K = model['K']
    ci = model['camera_indices']; pi = model['point_indices']
    # Spread selected views over the registered trajectory.
    chosen = np.unique(np.linspace(0,len(ids)-1,min(nviews,len(ids)),dtype=int))
    by_id = {int(ids[j]):j for j in chosen}
    for fid, im in read_frames(dataset, by_id, K, c):
        j = by_id[fid]; R = model['rotations'][j]; t = model['translations'][j]
        observed = np.unique(pi[ci == j])
        masks = [project_region(X[observed[labels[observed] == k]], p, R,t,K,im.shape[:2])
                 for k,p in enumerate(planes)]
        before = render_overlay(im,masks,planes,R,t,K)
        cv2.imwrite(str(out/f'frame_{fid:06d}_planes.png'),before)
        panels = [('Original',im), ('Projected planes',before)]
        if refine:
            after = render_overlay(im,[graph_cut_region(im,m) for m in masks],planes,R,t,K)
            cv2.imwrite(str(out/f'frame_{fid:06d}_graphcut.png'),after)
            panels.append(('Graph-cut refinement',after))
        fig,axes = plt.subplots(1,len(panels),figsize=(4*len(panels),5))
        for ax,(title,img) in zip(axes,panels):
            ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); ax.set_title(title); ax.axis('off')
        fig.tight_layout(); fig.savefig(out/f'frame_{fid:06d}_comparison.png',dpi=140); plt.close(fig)


def run_extension(dataset, model_path, out, c, args):
    start = perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    with np.load(model_path) as data:
        model = {k:data[k] for k in data.files}
    X = np.asarray(model['points_3d'],float)
    if len(X) < 3 or not np.isfinite(X).all():
        raise ValueError('Stage 5 must contain at least 3 finite 3D points.')
    scale = cloud_scale(X)
    support = max(3,args.min_support,int(np.ceil(.01*len(X))))
    normals = estimate_normals(X,args.neighbors)
    clusters = cluster_points(X,normals,scale,args.clusters)
    rows=[]; chosen=None
    for f in sorted(set(args.sweep + [args.threshold])):
        threshold=f*scale
        for name,group in [('global_ransac',None),('cluster_ransac',clusters)]:
            labels,planes=segment_planes(X,threshold,group,args.iterations,support,args.max_planes)
            covered=labels>=0
            rows.append(dict(method=name,relative_threshold=f,distance_threshold=threshold,
                             planes=len(planes),total_points=len(X),explained_points=int(covered.sum()),
                             explained_fraction=float(covered.mean()),min_support=support))
            if name=='cluster_ransac' and f==args.threshold:
                chosen=(labels,planes)
    labels,planes=chosen
    write_csv(out/'threshold_sweep.csv',rows)
    # Stage 5 has no plane assignments; zero explained points under this definition.
    summary=[dict(method='stage5_unsegmented',relative_threshold=args.threshold,distance_threshold=args.threshold*scale,
                  planes=0,total_points=len(X),explained_points=0,explained_fraction=0.,min_support=support)]
    summary += [r for r in rows if r['relative_threshold']==args.threshold]
    write_csv(out/'summary.csv',summary)
    np.savez(out/'plane_segmentation.npz',points_3d=X,labels=labels,planes=planes,cluster_labels=clusters,
             normals=normals,threshold=args.threshold*scale,cloud_scale=scale)
    write_csv(out/'planes.csv',[dict(plane=i,a=p[0],b=p[1],c=p[2],d=p[3],points=int((labels==i).sum())) for i,p in enumerate(planes)])
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name in ('global_ransac','cluster_ransac'):
        rr=[r for r in rows if r['method']==name]; x=[r['relative_threshold']*100 for r in rr]
        axes[0].plot(x,[r['explained_fraction']*100 for r in rr],'o-',label=name)
        axes[1].plot(x,[r['planes'] for r in rr],'o-',label=name)
    for ax,y in zip(axes,['Explained points (%)','Number of planes']):
        ax.set(xlabel='Distance threshold (% of cloud scale)',ylabel=y); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/'threshold_sweep.png',dpi=160); plt.close(fig)
    save_cloud(X,labels,planes,out)
    print(f'{dataset}: {len(X)} points, {len(planes)} planes, {(labels>=0).mean():.1%} explained; threshold={args.threshold*scale:.5g} (SfM units)',flush=True)
    if args.views:
        save_overlays(model,X,labels,planes,dataset,out,c,args.views,not args.no_graph_cut)
    print(f'Extension E {dataset}: {perf_counter()-start:.2f} s; {out}',flush=True)


def main():
    import config as c
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['translation','public','both'],default='both')
    parser.add_argument('--stage5-dir',type=Path,default=c.OUTPUT/'stage5')
    parser.add_argument('--output',type=Path,default=c.OUTPUT/'extension_e')
    parser.add_argument('--threshold',type=float,default=.01)
    parser.add_argument('--sweep',type=float,nargs='+',default=[.0025,.005,.01,.02,.04])
    parser.add_argument('--clusters',type=int,default=8)
    parser.add_argument('--neighbors',type=int,default=20)
    parser.add_argument('--iterations',type=int,default=600)
    parser.add_argument('--min-support',type=int,default=20)
    parser.add_argument('--max-planes',type=int,default=15)
    parser.add_argument('--views',type=int,default=4)
    parser.add_argument('--no-graph-cut',action='store_true')
    args=parser.parse_args()
    if min([args.threshold]+args.sweep)<=0 or min(args.clusters,args.iterations,args.max_planes)<1 or args.neighbors<3 or args.min_support<3 or args.views<0:
        parser.error('Invalid threshold, clustering, RANSAC or view parameters.')
    datasets=['translation','public'] if args.dataset=='both' else [args.dataset]
    for dataset in datasets:
        model=args.stage5_dir/dataset/'stage5_reconstruction.npz'
        if not model.is_file():
            parser.error(f'Missing {model}; run Stage 5 for {dataset} first.')
        run_extension(dataset,model,args.output/dataset,c,args)


if __name__=='__main__':
    main()
