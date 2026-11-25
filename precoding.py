import numpy as np

def make_precoder(hhat, method="mrt", regularization=1e-2):
    method = method.lower()
    if method == "mrt":
        w = hhat.copy()
    elif method == "zf":
        w = hhat @ np.linalg.pinv(hhat.conj().T @ hhat)
    elif method in ("rzf", "mmse"):
        gram = hhat.conj().T @ hhat
        alpha = regularization * np.trace(gram).real / max(gram.shape[0], 1)
        w = hhat @ np.linalg.pinv(gram + alpha*np.eye(gram.shape[0]))
    else:
        raise ValueError("method must be mrt, zf or rzf")
    return w / np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-15)
