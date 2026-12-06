"""
Plant shape prediction (3D U-Net) and its use inside the RL environment.

The U-Net (trained by tools/shape_train.py on data from tools/shape_data.py) looks at what the camera has
seen around one plant (1 cm cells: share seen as plant / seen free / unknown) and predicts which cells
contain plant. ShapePredictor turns that into a world-sized map of "unknown, but predicted plant" voxels,
which the environment adds to the agent's observation as 5 extra channels (config: env.shape_model).

Plant positions are assumed known (on the FarmBot the plants are where they were planted).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .world import UNKNOWN, FREE

CROP = (80, 80, 104)          # voxels (5 mm) around a plant: 40 x 40 x 52 cm
POOL = 2                      # -> 1 cm cells


def block(cin, cout):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU(inplace=True))


class UNet3D(nn.Module):
    """Small 3D U-Net: full res (12 ch) -> 1/2 (24) -> 1/4 (48) -> back up with skip connections."""
    def __init__(self, c=12):
        super().__init__()
        self.e1 = block(3, c)
        self.e2 = nn.Sequential(block(c, 2 * c), block(2 * c, 2 * c))
        self.e3 = nn.Sequential(block(2 * c, 4 * c), block(4 * c, 4 * c))
        self.u2 = nn.ConvTranspose3d(4 * c, 2 * c, 2, stride=2)
        self.d2 = block(4 * c, 2 * c)
        self.u1 = nn.ConvTranspose3d(2 * c, c, 2, stride=2)
        self.d1 = block(2 * c, 8)
        self.out = nn.Conv3d(8, 1, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(F.max_pool3d(a, 2))
        z = self.e3(F.max_pool3d(b, 2))
        b = self.d2(torch.cat([self.u2(z), b], 1))
        a = self.d1(torch.cat([self.u1(b), a], 1))
        return self.out(a)[:, 0]


def to_input(x):
    """uint8 counts (N, 2, X, Y, Z) -> float (N, 3, X, Y, Z): plant, free, unknown fractions."""
    x = torch.as_tensor(x).float() / 8.0
    return torch.cat([x, 1.0 - x.sum(1, keepdim=True)], 1)


def crop_window(box, shape):
    """World slices of the fixed crop around a plant box, and the matching slices inside the crop."""
    lo, hi = box
    c = (np.asarray(lo[:2]) + np.asarray(hi[:2])) // 2
    start = np.array([c[0] - CROP[0] // 2, c[1] - CROP[1] // 2, 0])
    s = np.maximum(start, 0)
    e = np.minimum(start + np.array(CROP), shape)
    world_sl = tuple(slice(a, b) for a, b in zip(s, e))
    crop_sl = tuple(slice(a - st, b - st) for a, b, st in zip(s, e, start))
    return world_sl, crop_sl


def crop_plant(arr, box, fill):
    out = np.full(CROP, fill, arr.dtype)
    wsl, csl = crop_window(box, arr.shape)
    out[csl] = arr[wsl]
    return out


def pool(mask):
    X, Y, Z = (n // POOL for n in CROP)
    return mask.reshape(X, POOL, Y, POOL, Z, POOL).sum((1, 3, 5)).astype(np.uint8)


def crop_input(known, box):
    k = crop_plant(known, box, UNKNOWN)
    return np.stack([pool(k >= 2), pool(k == FREE)])


class ShapePredictor:
    def __init__(self, path, threshold):
        self.net = UNet3D()
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        self.net.eval()
        self.threshold = threshold

    @torch.no_grad()
    def predict_map(self, known, boxes):
        """bool array like `known`: voxels that are still UNKNOWN and predicted to be plant."""
        x = np.stack([crop_input(known, b) for b in boxes])
        prob = torch.sigmoid(self.net(to_input(x))).numpy()                    # (P, 40, 40, 52)
        pred = np.zeros(known.shape, bool)
        for p, b in zip(prob, boxes):
            full = np.repeat(np.repeat(np.repeat(p > self.threshold, POOL, 0), POOL, 1), POOL, 2)
            wsl, csl = crop_window(b, known.shape)
            pred[wsl] |= full[csl]
        return pred & (known == UNKNOWN)
