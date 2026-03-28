import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
from load_data_TARDIS import ImportDataFromAmira
from poles import poles
from scipy.interpolate import splprep, splev
from sklearn.decomposition import PCA

# select dataset
root = tk.Tk()
root.withdraw()
am_path = filedialog.askopenfilename(
    title="Select your Amira Spatial Graph (.am)",
    filetypes=[("Amira files", "*.am")]
)
if not am_path:
    exit()

# load data
data = ImportDataFromAmira(src_am=am_path)
points = data.get_segmented_points()
labels = data.get_labels()

# change fiber here
fiber_name = "Pole2_44"
if fiber_name not in labels:
    raise ValueError(f"Fiber '{fiber_name}' not found. Available fibers: {list(labels.keys())[:10]}")

segment_ids = labels[fiber_name]
print(f"K-fiber {fiber_name} with {len(segment_ids)} KMTs")

# Spindle poles from extra .py file
spindle_pole = np.array(poles["pole1"]).flatten()

# collect and orient KMTs by distance to pole
kmt_coords = []
for seg_id in segment_ids:
    idx = np.where(points[:,0] == seg_id)[0]
    if len(idx) < 2:
        continue
    xyz = points[idx,1:4].astype(float)
    dists = np.linalg.norm(xyz - spindle_pole, axis=1)
    sorted_indices = np.argsort(-dists)  # plus end first
    xyz_sorted = xyz[sorted_indices]
    kmt_coords.append(xyz_sorted)

if len(kmt_coords) == 0:
    raise ValueError("No valid KMTs found")

# === Approach 1: Arc-length resampling + mean/median ===
num_points = 50

def arc_length_resample(xyz, n_pts):
    """Resample a polyline at uniform arc-length intervals."""
    diffs = np.diff(xyz, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_len = np.concatenate([[0], np.cumsum(seg_lens)])
    total_len = cum_len[-1]
    if total_len == 0:
        return None
    cum_len_norm = cum_len / total_len
    fractions = np.linspace(0, 1, n_pts)
    resampled = np.column_stack([
        np.interp(fractions, cum_len_norm, xyz[:, c]) for c in range(3)
    ])
    return resampled

resampled_kmts = []
for kmt in kmt_coords:
    if kmt.shape[0] < 2:
        continue
    rs = arc_length_resample(kmt, num_points)
    if rs is not None:
        resampled_kmts.append(rs)

resampled_kmts = np.array(resampled_kmts)  # (n_kmts, num_points, 3)

central_mean = np.mean(resampled_kmts, axis=0)
central_median = np.median(resampled_kmts, axis=0)

def fit_spline(coords, s=0):
    tck, u = splprep([coords[:, 0], coords[:, 1], coords[:, 2]], s=s, k=3)
    u_fine = np.linspace(0, 1, len(coords) * 5)
    return np.column_stack(splev(u_fine, tck))

central_mean_smooth = fit_spline(central_mean)
central_median_smooth = fit_spline(central_median)

# === Approach 2: Spline fit to pooled point cloud ===
# Pool all KMT points into a single point cloud
all_points = np.vstack(kmt_coords)  # (N, 3)

# Parameterize along the principal axis (PCA)
pca = PCA(n_components=1)
t = pca.fit_transform(all_points).flatten()

# Sort by principal component
order = np.argsort(t)
all_points_sorted = all_points[order]
t_sorted = t[order]

# Fit smoothing spline to the point cloud
# s controls smoothing — larger s = smoother
tck, u = splprep(
    [all_points_sorted[:, 0], all_points_sorted[:, 1], all_points_sorted[:, 2]],
    u=t_sorted, s=len(all_points_sorted) * 10, k=3
)
u_fine = np.linspace(t_sorted[0], t_sorted[-1], 1000)
central_spline = np.column_stack(splev(u_fine, tck))

# compute fiber lengths
def compute_length(coords):
    diffs = np.diff(coords, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    return np.sum(dists) / 10000  

length_mean = compute_length(central_mean_smooth)
length_median = compute_length(central_median_smooth)
length_spline = compute_length(central_spline)

print(f"Length of mean fiber (green): {length_mean:.2f} µm")
print(f"Length of median fiber (yellow): {length_median:.2f} µm")
print(f"Length of spline fit (red): {length_spline:.2f} µm")

# plot
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')

# KMTs blue
for kmt in kmt_coords:
    ax.plot(kmt[:,0], kmt[:,1], kmt[:,2], color='blue', alpha=0.5)

# Approach 1: mean (green) and median (yellow)
ax.plot(central_mean_smooth[:,0], central_mean_smooth[:,1], central_mean_smooth[:,2],
        color='green', linewidth=3, label=f'Mean fiber ({length_mean:.2f} µm)')
ax.plot(central_median_smooth[:,0], central_median_smooth[:,1], central_median_smooth[:,2],
        color='yellow', linewidth=3, label=f'Median fiber ({length_median:.2f} µm)')

# Approach 2: point cloud spline (red)
ax.plot(central_spline[:,0], central_spline[:,1], central_spline[:,2],
        color='red', linewidth=3, label=f'Spline fit ({length_spline:.2f} µm)')

ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
ax.set_title(f"K-fiber {fiber_name} — comparison of approaches")
ax.legend()
plt.show()