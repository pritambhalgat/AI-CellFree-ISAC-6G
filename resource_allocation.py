import numpy as np

def equal_power_allocation(num_users, total_power_w):
    if num_users < 1 or total_power_w <= 0:
        raise ValueError("num_users and total_power_w must be positive")
    return np.full(num_users, total_power_w / num_users)

def project_simplex(v, total_power):
    """Euclidean projection onto {x >= 0, sum(x)=total_power}."""
    v = np.asarray(v, dtype=float)
    if total_power <= 0:
        raise ValueError("total_power must be positive")
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - total_power
    rho_candidates = np.where(u - cssv/(np.arange(1, len(u)+1)) > 0)[0]
    if len(rho_candidates) == 0:
        return np.full_like(v, total_power/len(v))
    rho = rho_candidates[-1]
    theta = cssv[rho] / (rho+1)
    return np.maximum(v-theta, 0.0)

def projected_gradient_allocation(gain, total_power_w, noise_power_w,
                                  iterations=300, step_size=0.05):
    """Maximise sum log2(1 + gain_k*p_k/noise) by projected gradient.

    This is a simple concave single-user surrogate baseline, not the full
    multi-user interference-coupled joint allocation problem.
    """
    gain = np.maximum(np.asarray(gain, dtype=float), 0.0)
    p = np.full_like(gain, total_power_w/len(gain))
    for _ in range(iterations):
        grad = gain / (np.log(2.0)*(noise_power_w + gain*p) + 1e-30)
        p = project_simplex(p + step_size*grad, total_power_w)
    return p
