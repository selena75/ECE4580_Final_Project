import numpy as np
from scipy import ndimage as ndi

# Replace descriptor matching between consecutive keyframes 
# with the pyramidal Lucas–Kanade tracker frrom Lecture 15 / HW4
# that tracks Stage 2 keypoints frame to frame and hands tracks 
# to Stage 5.
#
# Track length, inlier ratio, and ATE when Stage 5 
# is fed by KLT tracks vs. descriptor matches; pyramid depth and 
# window-size sweeps; a failure analysis under fast motion.

def lucas_kanade(I1, I2, win_sigma=3.0, sigma=1.0, eig_min=1.0):
    """Dense LK flow. Returns (u, v, reliable, lam_min); flow is 0 where not reliable."""
    # Borrowed from Maika's HW4

    Ix, Iy, It = derivatives(I1, I2, sigma=sigma)

    # Gaussian-weighted local structure tensor
    Sxx = ndi.gaussian_filter(Ix * Ix, sigma=win_sigma)
    Sxy = ndi.gaussian_filter(Ix * Iy, sigma=win_sigma)
    Syy = ndi.gaussian_filter(Iy * Iy, sigma=win_sigma)

    Sxt = ndi.gaussian_filter(Ix * It, sigma=win_sigma)
    Syt = ndi.gaussian_filter(Iy * It, sigma=win_sigma)

    # Smallest eigenvalue of the 2x2 structure tensor
    trace = Sxx + Syy
    discriminant = np.sqrt(
        np.maximum((Sxx - Syy) ** 2 + 4.0 * Sxy ** 2, 0.0)
    )
    lam_min = 0.5 * (trace - discriminant)

    # Solve [Sxx Sxy; Sxy Syy] [u; v] = -[Sxt; Syt]
    det = Sxx * Syy - Sxy ** 2
    reliable = (lam_min >= eig_min) & (det > 1e-12)

    u = np.zeros_like(Ix)
    v = np.zeros_like(Iy)

    u[reliable] = (
        -Syy[reliable] * Sxt[reliable]
        + Sxy[reliable] * Syt[reliable]
    ) / det[reliable]

    v[reliable] = (
        Sxy[reliable] * Sxt[reliable]
        - Sxx[reliable] * Syt[reliable]
    ) / det[reliable]

    return u, v, reliable, lam_min

def derivatives(I1, I2, sigma=1.0):
    """Returns (Ix, Iy, It): Gaussian derivatives of the frame average and the smoothed temporal difference."""
    # Borrowed from Maika's HW4
    
    I1 = np.asarray(I1, dtype=float)
    I2 = np.asarray(I2, dtype=float)

    if I1.shape != I2.shape or I1.ndim != 2:
        raise ValueError("I1 and I2 must be same-sized grayscale images.")

    avg = 0.5 * (I1 + I2)

    Ix = ndi.gaussian_filter(avg, sigma=sigma, order=(0, 1))
    Iy = ndi.gaussian_filter(avg, sigma=sigma, order=(1, 0))
    It = ndi.gaussian_filter(I2 - I1, sigma=sigma)

    return Ix, Iy, It