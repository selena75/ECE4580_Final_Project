from stage1_calibration import project, calibrate_zhang
from stage2_features import features, match_descriptors
from scipy.spatial.transform import Rotation
import numpy as np

# Synthetic sanity checks (not experimental results)
rng = np.random.default_rng(4)
X_test = np.zeros((54,3))
X_test[:,:2] = np.mgrid[:9,:6].T.reshape(-1,2)*25
K_test = np.array([[800.,0,320],[0,810,240],[0,0,1.]])
obs_test = [project(K_test,[0,0],Rotation.from_rotvec(rng.uniform(-.4,.4,3)).as_matrix(),np.r_[rng.uniform(-90,0,2),rng.uniform(500,800)],X_test) for _ in range(12)]
check = calibrate_zhang(X_test,obs_test)
assert np.allclose(check['K'],K_test,atol=1e-4)
print('Calibration test passed; max view RMSE:',check['after'].max())
im_test = rng.integers(0,256,(240,320),dtype=np.uint8)
for method in ('Harris','SIFT','ORB'):
    pts,desc = features(im_test,method)
    m = match_descriptors(desc,desc,method)
    assert len(m)>0 and np.all(m[:,0]==m[:,1])
    print(method, len(pts),len(m),'self matches')
