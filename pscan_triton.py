
import torch
import triton
import triton.language as tl

# User tip: For associatve_scan((a, x)), the combine_fn receives flattened arguments:
# (a_acc, x_acc, a_curr, x_curr) -> (a_new, x_new)
# Wait, standard signature is `op(a, b)`.
# If `a` is tuple (a1, x1) and `b` is tuple (a2, x2).
# If Triton flattens, it passes a1, x1, a2, x2.

@triton.jit
def combine_fn(a1, x1, a2, x2):
    # a1, x1 = Left (Accumulated from previous)
    # a2, x2 = Right (Current)
    
    # Logic:
    # h_new = a_curr * h_prev + x_curr
    #       = a2 * x1 + x2 (if x is h) -> Wait.
    # Standard parallel scan operator for linear recurrence:
    # (a2, x2) o (a1, x1) = (a2*a1, a2*x1 + x2)
    # where (a1, x1) is left, (a2, x2) is right.
    
    # Returns flattened tuple
    return a2 * a1, a2 * x1 + x2

@triton.jit
def ssm_scan_kernel(A_ptr, X_ptr, Y_ptr, K: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, K)
    
    a_ptr = A_ptr + pid * K + offs
    x_ptr = X_ptr + pid * K + offs
    y_ptr = Y_ptr + pid * K + offs
    
    # Load
    a = tl.load(a_ptr)
    x = tl.load(x_ptr)
    
    # Cast to ensure identical type (usually fp32) if needed
    a = a.to(tl.float32)
    x = x.to(tl.float32)
    
    # Scan
    # Axis 0 because 1D tensors
    h1, h2 = tl.associative_scan((a, x), 0, combine_fn)
    
    # Store output (h2 is the state/output x)
    tl.store(y_ptr, h2)

def pscan_triton(A, X):
    B, L, D, N = A.shape
    M = B * D * N
    
    # Ensure inputs are contiguous
    A_in = A.permute(0, 2, 3, 1).contiguous().view(M, L)
    X_in = X.permute(0, 2, 3, 1).contiguous().view(M, L)
    Y_out = torch.empty_like(X_in)
    
    block_size = triton.next_power_of_2(L)
    # Code assumes block_size == L for single block scan
    
    grid = (M,)
    
    ssm_scan_kernel[grid](
        A_in, X_in, Y_out,
        K=block_size
    )
    
    return Y_out.view(B, D, N, L).permute(0, 3, 1, 2)
