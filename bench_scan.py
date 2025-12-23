
import torch
import time
import torch.nn.functional as F
try:
    from pscan_triton_fixed import pscan_triton_fixed
except ImportError as e:
    print(f"Skipping Triton: {e}")
    pscan_triton_fixed = None

def pscan(A, X):
    # A: (B, L, D, N)
    # X: (B, L, D, N)
    B, L, D, N = A.shape
    a = A
    x = X
    k = 1
    while k < L:
        a_prev = a[:, :-k]
        x_prev = x[:, :-k]
        a_curr = a[:, k:]
        x_curr = x[:, k:]
        a_next = a_curr * a_prev
        x_next = a_curr * x_prev + x_curr
        a = torch.cat([a[:, :k], a_next], dim=1)
        x = torch.cat([x[:, :k], x_next], dim=1)
        k *= 2
    return x

def sequential_scan_core(delta_A, delta_B_u):
    # Just the loop part for fair comparison
    batch, L, d_inner, d_state = delta_A.shape
    x = torch.zeros((batch, d_inner, d_state), device=delta_A.device)
    xs = []
    for i in range(L):
        x = delta_A[:, i] * x + delta_B_u[:, i]
        xs.append(x)
    return torch.stack(xs, dim=1)

def benchmark():
    B, L, D, N = 4, 1024, 768, 16 # Increased L to 1024 to test scaling
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Benchmarking on {device} with B={B}, L={L}, D={D}, N={N}")
    
    # Inputs for core scan
    delta_A = torch.randn(B, L, D, N, device=device).sigmoid()
    delta_B_u = torch.randn(B, L, D, N, device=device)
    
    # Warmup Python
    for _ in range(2):
        _ = pscan(delta_A, delta_B_u)
        
    start = time.time()
    for _ in range(10):
        _ = pscan(delta_A, delta_B_u)
    torch.cuda.synchronize()
    print(f"Parallel Scan (Python): {(time.time() - start)*1000/10:.2f} ms")
    
    # Compiled Sequential
    compiled_seq = torch.compile(sequential_scan_core)
    # Warmup compile
    try:
        _ = compiled_seq(delta_A, delta_B_u)
    except Exception as e:
        print(f"Compilation failed: {e}")
        return

    start = time.time()
    for _ in range(10):
        _ = compiled_seq(delta_A, delta_B_u)
    torch.cuda.synchronize()
    print(f"Sequential Scan (Compiled): {(time.time() - start)*1000/10:.2f} ms")
    
    # Triton Fixed
    if pscan_triton_fixed:
        # Warmup
        try:
           _ = pscan_triton_fixed(delta_A, delta_B_u)
        except Exception as e:
           print(f"Triton failed: {e}")
           return
        
        start = time.time()
        for _ in range(10):
            _ = pscan_triton_fixed(delta_A, delta_B_u)
        torch.cuda.synchronize()
        print(f"Parallel Scan (Triton Fixed): {(time.time() - start)*1000/10:.2f} ms")

if __name__ == "__main__":
    benchmark()
