# Stage 1: Camera calibration
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix
from time import perf_counter
import config as c

# Stage 1
def normalize_points(p):
    p = np.asarray(p, float)
    center = p.mean(axis=0)
    scale = np.sqrt(2) / np.mean(np.linalg.norm(p-center, axis=1))
    T = np.array([[scale,0,-scale*center[0]],[0,scale,-scale*center[1]],[0,0,1]])
    return (p-center)*scale, T

def homography_dlt(src, dst):
    a, T = normalize_points(src); b, U = normalize_points(dst)
    A = []
    for (x,y),(u,v) in zip(a,b):
        A.extend([[-x,-y,-1,0,0,0,u*x,u*y,u], [0,0,0,-x,-y,-1,v*x,v*y,v]])
    _,_,V = np.linalg.svd(A, full_matrices=len(A)<9)
    H = np.linalg.solve(U, V[-1].reshape(3,3) @ T)
    return H / np.linalg.norm(H)

def zhang_intrinsics(Hs):
    def v(H,i,j):
        a,b=H[:,i],H[:,j]
        return np.array([a[0]*b[0],a[0]*b[1]+a[1]*b[0],a[1]*b[1],a[2]*b[0]+a[0]*b[2],a[2]*b[1]+a[1]*b[2],a[2]*b[2]])
    
    V=np.array([r for H in Hs for r in (v(H,0,1),v(H,0,0)-v(H,1,1))])
    _,_,vt=np.linalg.svd(V)
    b=vt[-1]; B=np.array([[b[0],b[1],b[3]],[b[1],b[2],b[4]],[b[3],b[4],b[5]]])
    if B[0,0]<0: B=-B
    try: K=np.linalg.inv(np.linalg.cholesky(B).T)
    except np.linalg.LinAlgError as e: raise ValueError('Invalid Zhang solution: use more diverse tilted checkerboard views.') from e
    return K/K[2,2]


def pose_from_homography(K,H):
    h=np.linalg.solve(K,H); s=2/(np.linalg.norm(h[:,0])+np.linalg.norm(h[:,1]))
    if h[2,2]<0: s=-s
    r1,r2,t=(s*h).T
    U,_,V=np.linalg.svd(np.column_stack((r1,r2,np.cross(r1,r2))))
    R=U@np.diag([1,1,np.linalg.det(U@V)])@V
    return R,t


def project(K,d,R,t,X):
    q=X@R.T+t; xy=q[:,:2]/q[:,2,None]; r2=np.sum(xy**2,axis=1)
    xy*= (1+d[0]*r2+d[1]*r2**2)[:,None]
    return xy@K[:2,:2].T+K[:2,2]


def collect_corners(folder, pattern, square_mm):
    X=np.zeros((pattern[0]*pattern[1],3)); X[:,:2]=np.mgrid[0:pattern[0],0:pattern[1]].T.reshape(-1,2)*square_mm
    observations=[]; names=[]; size=None
    for p in sorted(Path(folder).iterdir()):
        img=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        if size is None: size=img.shape[::-1]
        if img.shape[::-1]!=size: raise ValueError('Calibration images must have identical dimensions.')
        ok,c=cv2.findChessboardCorners(img,pattern)
        if ok:
            c=cv2.cornerSubPix(img,c,(11,11),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,30,0.001))
            observations.append(c.reshape(-1,2).astype(float)); names.append(p.name)
        else: print('Checkerboard not found:',p.name)
    if len(observations)<3: raise ValueError('Need at least three valid, differently tilted views; 15–25 recommended.')
    return X,observations,size,names


def calibrate_zhang(X,obs,zero_skew=False):
    Hs=[homography_dlt(X[:,:2],u) for u in obs]; K0=zhang_intrinsics(Hs)
    if zero_skew: K0[0,1]=0
    poses=[pose_from_homography(K0,H) for H in Hs]
    
    def pack(K,d,poses):
        intr=[np.log(K[0,0]),np.log(K[1,1]),K[0,2],K[1,2]]
        if not zero_skew: intr.append(K[0,1])
        return np.r_[intr,d,np.concatenate([np.r_[Rotation.from_matrix(R).as_rotvec(),t] for R,t in poses])]
    m=6 if zero_skew else 7
    
    def unpack(p):
        fx,fy=np.exp(p[:2]); cx,cy=p[2:4]; skew=0 if zero_skew else p[4]
        K=np.array([[fx,skew,cx],[0,fy,cy],[0,0,1.]])
        return K,p[m-2:m],[(Rotation.from_rotvec(v[:3]).as_matrix(),v[3:]) for v in p[m:].reshape(-1,6)]
    
    def residual(p):
        K,d,ps=unpack(p)
        return np.concatenate([(project(K,d,R,t,X)-u).ravel() for (R,t),u in zip(ps,obs)])
    
    p0=pack(K0,[0,0],poses); J=lil_matrix((sum(2*len(u) for u in obs),len(p0)),dtype=int)
    start=0
    
    for i,u in enumerate(obs):
        end=start+2*len(u); J[start:end,:m]=1; J[start:end,m+6*i:m+6*i+6]=1; start=end
    
    fit=least_squares(residual,p0,jac_sparsity=J.tocsr(),x_scale='jac',max_nfev=1000,ftol=1e-9,xtol=1e-9)
    def errors(p): return np.array([np.sqrt(np.mean(np.sum((project(*[unpack(p)[0],unpack(p)[1]],R,t,X)-u)**2,axis=1))) for (R,t),u in zip(unpack(p)[2],obs)])
    K,d,ps=unpack(fit.x)
    return dict(K=K,dist=d,poses=ps,K_initial=K0,before=errors(p0),after=errors(fit.x),converged=fit.success,message=fit.message)


def run_stage1(
    folder, 
    square_mm, 
    pattern=(9,6), 
    output=c.OUTPUT / 'stage1'
):
    start=perf_counter(); out=Path(output); out.mkdir(parents=True,exist_ok=True)
    X,obs,size,names=collect_corners(folder,pattern,square_mm)
    result=calibrate_zhang(X,obs,zero_skew=False)
    flags=cv2.CALIB_ZERO_TANGENT_DIST|cv2.CALIB_FIX_K3
    rms,Kcv,dcv,rv,tv=cv2.calibrateCamera([X.astype(np.float32) for _ in obs],[u.astype(np.float32).reshape(-1,1,2) for u in obs],size,None,None,flags=flags)
    
    print('Valid views:',len(obs),'Image size:',size,'Square (mm):',square_mm)
    print('Initial K (px):\n',result['K_initial'],'\nRefined K (px):\n',result['K'],'\nOpenCV K (px):\n',Kcv)
    print('k1, k2 (dimensionless):',result['dist'],'OpenCV:',dcv.ravel()[:2])
    print('RMS before / after / OpenCV (px):',np.sqrt(np.mean(result['before']**2)),np.sqrt(np.mean(result['after']**2)),rms)
    print('Relative focal difference (%):',100*(np.diag(result['K'])[:2]/np.diag(Kcv)[:2]-1))
    print('Optimization:',result['converged'],result['message'])
    
    if not result['converged']: print('WARNING: refinement did not converge; inspect before using.')
    cv_errors=[np.sqrt(np.mean(np.sum((project(Kcv,dcv.ravel()[:2],Rotation.from_rotvec(r.ravel()).as_matrix(),t.ravel(),X)-u)**2,axis=1))) for r,t,u in zip(rv,tv,obs)]
    fig,ax=plt.subplots(figsize=(10,4)); ax.plot(result['before'],'o-',label='Zhang initial'); ax.plot(result['after'],'o-',label='Refined'); ax.plot(cv_errors,'o-',label='OpenCV'); ax.set(xlabel='Calibration view',ylabel='RMS reprojection error (px)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'stage1_residuals.png',dpi=160); plt.close(fig)
    np.savez(out/'calibration.npz',K=result['K'],dist=result['dist'],size=size,K_cv=Kcv,dist_cv=dcv,per_view_before=result['before'],per_view_after=result['after'],names=names,square_mm=square_mm)
    print('Stage 1 seconds:',perf_counter()-start)
    return result

