import numpy as np
from numba import njit

@njit
def nnls(A, b, epsilon=1e-3) -> np.ndarray[float]:
    m, n = A.shape
    if b.size != m:
        print("Size mismatch", b.size, n, m)
        raise ValueError("Dimensions mismatch")
    
    P = np.zeros(n, dtype=np.float64)
    R = np.ones(n, dtype=np.float64)
    x = np.zeros(n, dtype=np.float64)
    w = A.T @ (b - A @ x)
    
    while not np.all(R == -1) and np.max(w) > epsilon:
        j = np.argmax(w)
        R[j] = -1
        P[j] = 1
        
        A_p = A[:, P == 1]
        if A_p.shape[0] == 0:
            break
        A_p_T = A_p.T
        
        try:
            s_p = np.linalg.inv(A_p_T @ A_p) @ A_p_T @ b
        except:
            print("Counld not calculate inverse")
            break
            
        s = np.zeros(n, dtype=np.float64)
        p_indices = np.where(P == 1)[0]

        for idx_i, j_idx in enumerate(p_indices):
            s[j_idx] = s_p[idx_i]

        while np.min(s_p) <= 0.0:
            alpha = 1.0
            for k in range(n):
                if P[k] == 1 and s[k] <= 0:
                    a_k = x[k] / (x[k] - s[k])
                    if a_k < alpha:
                        alpha = a_k
            x += alpha * (s - x)
            for j in range(n):
                if P[j] == 1 and x[j] <= 0:
                    R[j] = 1
                    P[j] = 0
            
            p_indices = np.where(P == 1)[0]
            if len(p_indices) == 0:
                print("Finished the loop")
                break
            A_p = A[:, P == 1]
            A_p_T = A_p.T
            try:
                s_p = np.linalg.inv(A_p_T @ A_p) @ A_p_T @ b
            except:
                print("Counld not calculate inverse")
                break

            s = np.zeros(n, dtype=np.float64)
            for idx_i, j_idx in enumerate(p_indices):
                s[j_idx] = s_p[idx_i]
                
        x = s
        w = A.T @ (b - A @ x)
    return x
