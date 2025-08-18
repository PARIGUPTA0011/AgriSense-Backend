# app/pipeline/eo_vlm.py
import numpy as np
from sklearn.decomposition import PCA
from scipy import ndimage as ndi

from .embed import get_encoder
from .gis import read_raster
from ..config import RAST


class TinyImageEncoder:
    """
    PCA-based image encoder with size-agnostic input:
    - Resizes any (H, W) grayscale image to target_shape
    - Projects to `out_dim` principal components
    - Returns a unit-length vector
    """
    def __init__(self, out_dim: int = 128, target_shape: tuple[int, int] = (64, 64)):
        self.out_dim = int(out_dim)
        self.target_shape = target_shape
        self.pca: PCA | None = None

    def _resize(self, img: np.ndarray) -> np.ndarray:
        th, tw = self.target_shape
        h, w = img.shape
        zoom = (th / max(1, h), tw / max(1, w))
        return ndi.zoom(img.astype("float32"), zoom, order=1)

    def fit(self, images: list[np.ndarray]) -> None:
        ims = [self._resize(im) for im in images]
        X = np.vstack([im.reshape(1, -1) for im in ims]).astype("float32")
        X -= X.mean(0, keepdims=True)
        n_samples, n_features = X.shape
        k = int(min(self.out_dim, max(1, n_samples - 1), n_features))
        if k < 2:  # keep at least 2 comps to avoid degenerate space
            k = 2
        self.pca = PCA(n_components=k, svd_solver="randomized", random_state=0).fit(X)

    def encode(self, img: np.ndarray) -> np.ndarray:
        assert self.pca is not None, "TinyImageEncoder: call fit(images) first."
        im = self._resize(img)
        x = im.reshape(1, -1).astype("float32")
        if hasattr(self.pca, "mean_"):
            x = x - self.pca.mean_[None, :]
        z = self.pca.transform(x)[0]
        z = z / (np.linalg.norm(z) + 1e-9)
        return z


class EO_CLIP:
    """
    EO-image to text-label scorer.
    - Computes image embedding with TinyImageEncoder.
    - Computes text embeddings with the shared sentence encoder.
    - If dims differ, applies a fixed random projection to map image -> text dim.
    """
    def __init__(self, img_enc: TinyImageEncoder, text_encoder, seed: int = 0):
        self.img_enc = img_enc
        self.txt_enc = text_encoder
        self.seed = seed
        self._proj: np.ndarray | None = None
        self._proj_shape: tuple[int, int] | None = None

    def _ensure_dim(self, ei: np.ndarray, d_text: int) -> np.ndarray:
        # ei: (k,), need (d_text,)
        if ei.shape[0] == d_text:
            return ei
        if (self._proj is None) or (self._proj_shape != (ei.shape[0], d_text)):
            rng = np.random.default_rng(self.seed)
            self._proj = rng.normal(0, 0.05, size=(ei.shape[0], d_text)).astype("float32")
            self._proj_shape = (ei.shape[0], d_text)
        ej = ei @ self._proj  # -> (d_text,)
        ej = ej / (np.linalg.norm(ej) + 1e-9)
        return ej

    def score(self, img: np.ndarray, labels: list[str]) -> dict[str, float]:
        # image embedding
        ei = self.img_enc.encode(img)            # (k,)
        # text embeddings
        et = self.txt_enc.encode(labels)         # (L, d_text)
        d_text = et.shape[1]
        # align dims if necessary
        ei = self._ensure_dim(ei, d_text)        # (d_text,)
        # cosine similarities per label
        sims = (et @ ei) / (np.linalg.norm(et, axis=1) + 1e-9)
        return {lbl: float(s) for lbl, s in zip(labels, sims)}


# ---- Singleton-style VLM builder/getter -------------------------------------

_VLM: EO_CLIP | None = None

def build_vlm(n_samples: int = 256, out_dim: int = 128) -> EO_CLIP:
    """
    Build (or rebuild) the EO_CLIP head.
    - Keeps image out_dim small (128) for speed.
    - Uses projection inside EO_CLIP to adapt to any text embedding dim (e.g., 384).
    """
    global _VLM
    txt_enc = get_encoder()
    img_encoder = TinyImageEncoder(out_dim=out_dim, target_shape=(64, 64))

    # sample crops from eo.tif to fit PCA
    eo_ds, eo_full = read_raster(RAST / "eo.tif")
    Hf, Wf = eo_full.shape
    rng = np.random.default_rng(0)
    samples: list[np.ndarray] = []
    for _ in range(n_samples):
        win_h = min(Hf, max(32, int(rng.uniform(32, min(256, Hf)))))
        win_w = min(Wf, max(32, int(rng.uniform(32, min(256, Wf)))))
        y = int(rng.integers(0, max(1, Hf - win_h)))
        x = int(rng.integers(0, max(1, Wf - win_w)))
        crop = eo_full[y:y + win_h, x:x + win_w]
        samples.append(crop)

    img_encoder.fit(samples)
    _VLM = EO_CLIP(img_enc=img_encoder, text_encoder=txt_enc, seed=0)
    return _VLM

def get_vlm() -> EO_CLIP:
    if _VLM is None:
        return build_vlm()
    return _VLM

def eo_labels_for(img: np.ndarray) -> dict[str, float]:
    labels = [
        "dense vegetation", "sparse vegetation", "bare soil", "built-up",
        "water presence", "cropland likely", "forest cover likely"
    ]
    return get_vlm().score(img, labels)
