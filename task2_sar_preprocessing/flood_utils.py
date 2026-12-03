"""Shared helpers for the Task-II flood-mapping notebooks (Jajpur, Odisha)."""
import os
import warnings
import zipfile

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from scipy import ndimage
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
# Root folder that holds the data. Set the FLOOD_PROJECT_DIR environment variable or edit this line.
PROJECT_DIR = os.environ.get("FLOOD_PROJECT_DIR",
                             os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data")))
STATE_DIR = os.path.join(PROJECT_DIR, "Team_06", "2026_Flood_Project", "Odisha")
CODE_DIR = os.path.dirname(os.path.abspath(__file__))    # this folder; the SNAP graphs live in graphs/
BOUNDARY_ZIP = os.path.join(PROJECT_DIR, "boundary", "JAJPUR.zip")
DIST_DIR = os.path.join(STATE_DIR, "Processed data", "Jajpur")
MASK_DIR = os.path.join(DIST_DIR, "Mask")
TASK_IMG_DIR = os.path.join(DIST_DIR, "Task images")
PRODUCTS_DIR = os.path.join(DIST_DIR, "Products")      # collocated dB, change magnitude, K-Means maps
FIG_DIR = os.path.join(STATE_DIR, "Report", "figures")
WORK_DIR = os.path.join(PROJECT_DIR, "task2_work")       # extracted SAFE, aux data, intermediate products
AUX_DIR = os.path.join(WORK_DIR, "aux")                  # precise orbits, Copernicus DEM tiles, geoid
SNAP_DIR = os.path.join(WORK_DIR, "snap")                # intermediate SNAP (BEAM-DIMAP) products
GRAPH_DIR = os.path.join(CODE_DIR, "graphs")
GPT = os.environ.get("SNAP_GPT", r"C:\Program Files\esa-snap\bin\gpt.exe")   # ESA SNAP gpt executable
PIXEL_AREA_KM2 = 10 * 10 / 1e6                           # 10 m terrain-corrected grid

for _d in (MASK_DIR, TASK_IMG_DIR, PRODUCTS_DIR, FIG_DIR, WORK_DIR, SNAP_DIR):
    os.makedirs(_d, exist_ok=True)


# ----------------------------------------------------------------------------
# ESA SNAP Graph Processing Tool
# ----------------------------------------------------------------------------
def run_gpt(graph, output, **params):
    """Run a SNAP GPT graph from Code/graphs; skip if the output already exists."""
    import subprocess
    import time
    if os.path.exists(output):
        print(f"[skip] {os.path.basename(output)} already exists")
        return output
    cmd = [GPT, os.path.join(GRAPH_DIR, graph), "-q", "16", "-c", "8G", f"-Poutput={output}"]
    cmd += [f"-P{k}={v}" for k, v in params.items()]
    print(f"[gpt] {graph} -> {os.path.basename(output)}")
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:])
        print(res.stderr[-3000:])
        raise RuntimeError(f"gpt failed on {graph}")
    print(f"      finished in {time.time() - t0:.0f} s")
    return output


def band_path(dim_path, band):
    """Path of a band's ENVI image inside a BEAM-DIMAP product."""
    return os.path.join(dim_path[:-4] + ".data", band + ".img")


def list_bands(dim_path):
    data_dir = dim_path[:-4] + ".data"
    return sorted(f[:-4] for f in os.listdir(data_dir) if f.endswith(".img"))


def read_band(dim_path, band, max_dim=None, window=None):
    """Read one band of a DIMAP product (optionally block-averaged to about max_dim pixels)."""
    from rasterio.enums import Resampling
    with rasterio.open(band_path(dim_path, band)) as src:
        if window is not None:
            return src.read(1, window=window).astype("float32")
        if max_dim:
            s = min(max_dim / src.width, max_dim / src.height, 1.0)
            shape = (max(1, int(src.height * s)), max(1, int(src.width * s)))
            return src.read(1, out_shape=shape, resampling=Resampling.average).astype("float32")
        return src.read(1).astype("float32")


# ----------------------------------------------------------------------------
# Raster helpers
# ----------------------------------------------------------------------------
def to_db(x):
    """Linear backscatter -> dB; non-positive values become NaN."""
    x = np.asarray(x, dtype="float32")
    out = np.full(x.shape, np.nan, dtype="float32")
    pos = x > 0
    out[pos] = 10.0 * np.log10(x[pos])
    return out


def write_tif(path, arrays, profile, dtype="float32", nodata=None, descriptions=None):
    """Write one or more 2-D arrays as a compressed, tiled GeoTIFF."""
    if isinstance(arrays, np.ndarray) and arrays.ndim == 2:
        arrays = [arrays]
    prof = profile.copy()
    prof.update(driver="GTiff", count=len(arrays), dtype=dtype, compress="deflate",
                tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER", nodata=nodata)
    with rasterio.open(path, "w", **prof) as dst:
        for i, a in enumerate(arrays, start=1):
            dst.write(a.astype(dtype), i)
            if descriptions:
                dst.set_band_description(i, descriptions[i - 1])
    print(f"[saved] {path}")
    return path


def cached_tif(path, compute, profile_fn=None):
    """Return the array stored at path, or compute it, save it and return it."""
    if os.path.exists(path):
        with rasterio.open(path) as src:
            return src.read(1)
    arr = compute()
    prof = profile_fn() if profile_fn else {"height": arr.shape[0], "width": arr.shape[1]}
    write_tif(path, arr, prof)
    return arr


def read_tif(path, band=1):
    with rasterio.open(path) as src:
        return src.read(band), src.profile


def save_mask(path, mask, profile):
    """Binary flood mask as GeoTIFF: 255 = flooded (white), 0 = other (black)."""
    return write_tif(path, (mask > 0).astype("uint8") * 255, profile, dtype="uint8")


def load_mask(path):
    m, prof = read_tif(path)
    return m > 0, prof


def district_polygon(dst_crs):
    """Jajpur boundary polygon re-projected to dst_crs (shapely geometry)."""
    import pyproj
    import shapefile
    from shapely.geometry import shape
    from shapely.ops import transform

    with zipfile.ZipFile(BOUNDARY_ZIP) as zf:
        prj = zf.read(next(n for n in zf.namelist() if n.lower().endswith(".prj"))).decode()
    reader = shapefile.Reader(BOUNDARY_ZIP)
    geom = shape(reader.shapes()[0].__geo_interface__)
    tf = pyproj.Transformer.from_crs(pyproj.CRS.from_wkt(prj), pyproj.CRS.from_user_input(dst_crs),
                                     always_xy=True).transform
    return transform(tf, geom)


def district_mask(profile):
    from rasterio.features import rasterize
    poly = district_polygon(profile["crs"])
    return rasterize([(poly, 1)], out_shape=(profile["height"], profile["width"]),
                     transform=profile["transform"], fill=0, dtype="uint8").astype(bool)


# ----------------------------------------------------------------------------
# Change detection / clustering / morphology
# ----------------------------------------------------------------------------
def kmeans_change(change, valid, n_clusters=3, sample_size=500_000, seed=42):
    """K-Means (k=3) on change magnitude.

    Returns (labels, centers): labels is uint8 with 0 = no data and 1..k ranked from
    lowest to highest change, so label k is the candidate flood cluster.
    K-Means is fit on a random sample of valid pixels; because the feature is 1-D,
    assigning every pixel to its nearest centre equals thresholding at the midpoints
    between sorted centres.
    """
    vals = change[valid]
    rng = np.random.default_rng(seed)
    sample = rng.choice(vals, size=min(sample_size, vals.size), replace=False)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(sample.reshape(-1, 1))
    centers = np.sort(km.cluster_centers_.ravel())
    cuts = (centers[:-1] + centers[1:]) / 2
    labels = np.zeros(change.shape, dtype="uint8")
    labels[valid] = np.digitize(vals, cuts).astype("uint8") + 1
    return labels, centers


def remove_small_objects(mask, min_size, connectivity=2):
    lab, n = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, connectivity))
    if n == 0:
        return mask.copy()
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[lab]


def refine_mask(mask, valid=None, min_size=100, open_size=3, close_size=3):
    """Morphological clean-up of a binary flood mask.

    1. opening (3x3)  -> removes isolated speckle pixels and thin spurs
    2. remove connected blobs smaller than min_size pixels (100 px = 1 ha at 10 m)
    3. closing (3x3)  -> reconnects flood patches split by noise
    4. fill holes smaller than min_size pixels inside flood regions
    """
    m = ndimage.binary_opening(mask, structure=np.ones((open_size, open_size), bool))
    m = remove_small_objects(m, min_size)
    m = ndimage.binary_closing(m, structure=np.ones((close_size, close_size), bool))
    m = ~remove_small_objects(~m, min_size, connectivity=1)
    if valid is not None:
        m &= valid
    return m


def area_km2(mask):
    return float(np.count_nonzero(mask)) * PIXEL_AREA_KM2


def max_pool(a, k):
    """Downsample a mask for display without losing small flooded patches."""
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:h, :w].reshape(h // k, k, w // k, k).max(axis=(1, 3))


def mean_pool(a, k):
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return np.nanmean(a[:h, :w].reshape(h // k, k, w // k, k), axis=(1, 3))
