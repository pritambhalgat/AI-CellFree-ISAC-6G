import numpy as np

def generate_topology(num_aps, num_users, area_side_m=200.0, seed=42):
    rng = np.random.default_rng(seed)
    n = int(np.ceil(np.sqrt(num_aps)))
    axis = np.linspace(0.15 * area_side_m, 0.85 * area_side_m, n)
    aps = np.array([(x, y) for x in axis for y in axis], dtype=float)[:num_aps]
    users = rng.uniform(0.05 * area_side_m, 0.95 * area_side_m, (num_users, 2))
    return aps, users

def distance_matrix(aps, users, min_distance_m=10.0):
    d = np.linalg.norm(aps[:, None, :] - users[None, :, :], axis=2)
    return np.maximum(d, min_distance_m)
