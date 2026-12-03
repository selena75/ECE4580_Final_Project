# Stage 2: Feature detection and matching
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter, maximum_filter, sobel
from time import perf_counter
import config as c

# Stage 2
def harris_patch(gray, max_points=1500, radius=8):
    im=gray.astype(float)/255; ix=sobel(im,axis=1)/8; iy=sobel(im,axis=0)/8
    a=gaussian_filter(ix*ix,1.5); b=gaussian_filter(ix*iy,1.5); c=gaussian_filter(iy*iy,1.5)
    response=a*c-b*b-0.04*(a+c)**2
    mask=(response==maximum_filter(response,size=7)) & (response>max(0,0.005*response.max()))
    mask[:radius]=False; mask[-radius:]=False; mask[:,:radius]=False; mask[:,-radius:]=False
    y,x=np.where(mask); order=np.argsort(response[y,x])[::-1][:max_points]; y,x=y[order],x[order]
    pts=[]; desc=[]
    for u,v in zip(x,y):
        patch=im[v-radius:v+radius+1,u-radius:u+radius+1].ravel(); patch=patch-patch.mean(); norm=np.linalg.norm(patch)
        if norm>1e-8: pts.append((u,v)); desc.append(patch/norm)
    return np.asarray(pts,float).reshape(-1,2),np.asarray(desc,np.float32).reshape(-1,(2*radius+1)**2)


def features(gray,method,max_points=1500):
    if method=='Harris': return harris_patch(gray,max_points)
    detector=cv2.SIFT_create(nfeatures=max_points) if method=='SIFT' else cv2.ORB_create(nfeatures=max_points)
    kp,d=detector.detectAndCompute(gray,None)
    if d is None: d=np.empty((0,128 if method=='SIFT' else 32),np.float32 if method=='SIFT' else np.uint8)
    return np.array([k.pt for k in kp],float).reshape(-1,2),d


def match_descriptors(a,b,method,ratio=0.75):
    if len(a)<2 or len(b)<2: return np.empty((0,2),int)
    if method=='ORB': D=cdist(np.unpackbits(a,axis=1),np.unpackbits(b,axis=1),'hamming')*a.shape[1]*8
    else: D=cdist(a,b,'euclidean')
    order=np.argsort(D,axis=1)[:,:2]; i=np.arange(len(a)); j=order[:,0]
    ok=(D[i,j]<ratio*D[i,order[:,1]]) & (np.argmin(D,axis=0)[j]==i)
    return np.column_stack((i[ok],j[ok]))


def extract_keyframes(video,K,dist,calibration_size,stride=10,max_width=1280,limit=None):
    cap=cv2.VideoCapture(str(video)); frames=[]; ids=[]; newK=None; i=0
    if not cap.isOpened(): raise ValueError('Cannot open '+str(video))
    try:
        while True:
            ok,img=cap.read()
            if not ok: break
            if i%stride==0:
                h,w=img.shape[:2]; scale=min(1,max_width/w,720/h); size=(round(w*scale),round(h*scale)); cw,ch=calibration_size
                if abs(w/h-cw/ch)>0.01: raise ValueError('Calibration and video aspect ratios differ; calibrate at matching capture settings.')
                newK=np.diag([size[0]/cw,size[1]/ch,1.])@K
                img=cv2.resize(img,size,interpolation=cv2.INTER_AREA); img=cv2.undistort(img,newK,np.r_[dist[:2],0.,0.,0.]); frames.append(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)); ids.append(i)
                if limit is not None and len(frames)>=limit: break
            i+=1
    finally: cap.release()
    if len(frames)<2: raise ValueError('Need at least two keyframes.')
    return frames,ids,newK


def load_public_frames(paths,K,dist,stride=10,max_width=1280,limit=None):
    frames=[]; ids=[]; newK=None
    for i,p in enumerate(paths):
        if i%stride: continue
        im=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
        if im is None: raise ValueError('Cannot read '+str(p))
        h,w=im.shape; s=min(1,max_width/w,720/h); size=(round(w*s),round(h*s)); newK=np.diag([size[0]/w,size[1]/h,1.])@K
        im=cv2.resize(im,size,interpolation=cv2.INTER_AREA); frames.append(cv2.undistort(im,newK,np.asarray(dist,float))); ids.append(i)
        if limit is not None and len(frames)>=limit: break
    if len(frames)<2: raise ValueError('Need at least two public keyframes.')
    return frames,ids,newK


def plot_matches(im1,im2,p1,p2,matches,mask=None,title='Putative matches',path=None):
    if mask is not None: matches=matches[np.asarray(mask,bool)]
    h=max(im1.shape[0],im2.shape[0]); w=im1.shape[1]; canvas=np.zeros((h,w+im2.shape[1]),np.uint8); canvas[:im1.shape[0],:w]=im1; canvas[:im2.shape[0],w:]=im2
    fig,ax=plt.subplots(figsize=(12,5)); ax.imshow(canvas,cmap='gray'); ax.set_title(f'{title} ({len(matches)} matches)'); ax.axis('off')
    for i,j in matches[np.linspace(0,len(matches)-1,min(100,len(matches)),dtype=int)] if len(matches) else []:
        x,y=p1[i]; u,v=p2[j]; ax.plot([x,u+w],[y,v],linewidth=.6,alpha=.65)
    fig.tight_layout();
    if path: fig.savefig(path,dpi=160)
    plt.close(fig)


def run_stage2(
    frames,
    ids,
    label,
    output=c.OUTPUT / 'stage2',
    inlier_estimator=None,
    ratio=0.75
):
    import csv
    start=perf_counter(); out=Path(output); out.mkdir(parents=True,exist_ok=True); cache={}; rows=[]; frame_rows=[]; pair_data={}
    for method in ('Harris','SIFT','ORB'):
        cache[method]=[features(im,method) for im in frames]
        for idx,(p,d) in zip(ids,cache[method]): frame_rows.append([method,idx,len(p)])
        pairs=[]
        for i in range(len(frames)-1):
            p1,d1=cache[method][i]; p2,d2=cache[method][i+1]; m=match_descriptors(d1,d2,method,ratio)
            mask=None
            if inlier_estimator is not None and len(m)>=8:
                mask=np.asarray(inlier_estimator(p1[m[:,0]],p2[m[:,1]]),bool)
                if mask.shape!=(len(m),): raise ValueError('Stage 3 estimator must return one Boolean per match.')
            rows.append([method,ids[i],ids[i+1],len(p1),len(p2),len(m),float(mask.mean()) if mask is not None else ''])
            pairs.append(dict(i=i,j=i+1,points1=p1,points2=p2,matches=m,inliers=mask))
        pair_data[method]=pairs
        # Same first pair for visual comparison across all methods.
        example=pairs[0]; i=0; j=1
        plot_matches(frames[i],frames[j],example['points1'],example['points2'],example['matches'],title=method+' putative',path=out/f'{label}_{method}_putative.png')
        if example['inliers'] is not None: plot_matches(frames[i],frames[j],example['points1'],example['points2'],example['matches'],example['inliers'],method+' inliers',out/f'{label}_{method}_inliers.png')
    
    for suffix,header,data in [('keypoints',['method','frame','keypoints'],frame_rows),('matches',['method','frame1','frame2','keypoints1','keypoints2','putative_matches','inlier_ratio'],rows)]:
        with open(out/f'{label}_{suffix}.csv','w',newline='') as f: writer=csv.writer(f); writer.writerow(header); writer.writerows(data)
    
    for method in cache:
        r=[x for x in rows if x[0]==method]; print(method,'mean keypoints:',np.mean([len(p) for p,d in cache[method]]),'mean matches:',np.mean([x[5] for x in r]))
    
    print('Stage 2 seconds:',perf_counter()-start)
    if inlier_estimator is None: print('Inlier ratios and figures pending Stage 3 estimator.')
    return cache,pair_data
