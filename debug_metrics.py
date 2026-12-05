import numpy as np
from scripts.metrics import umeyama_alignment

pred = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
scale = 2.5
translation = np.array([10.0, -5.0, 2.0], dtype=np.float64)
gt = scale * (pred @ rot.T) + translation
s, R, t = umeyama_alignment(pred, gt, with_scale=True)
print('s=', s)
print('R=', R)
print('t=', t)
print('aligned=', scale * (pred @ rot.T) + translation)
