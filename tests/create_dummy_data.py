import h5py
import numpy as np
import os

def create_dummy_data(path="dummy.h5"):
    N = 4
    T = 2
    X, Y, Z = 32, 32, 32
    C = 5 # rho, u, v, w, p
    
    print(f"Creating dummy data at {path} with shape [N={N}, T={T}, X={X}, Y={Y}, Z={Z}, C={C}]")
    
    with h5py.File(path, 'w') as f:
        # Create 'tensor' dataset
        data = np.random.randn(N, T, X, Y, Z, C).astype(np.float32)
        f.create_dataset('tensor', data=data)
        
    print("Done.")

if __name__ == "__main__":
    create_dummy_data()
