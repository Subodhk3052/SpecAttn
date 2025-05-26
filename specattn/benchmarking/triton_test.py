import torch
import triton
import triton.language as tl

# Triton kernel: loads 8 elements from input (size 5), using mask, writes to output (size 8)
@triton.jit
def load_with_mask_kernel(input_ptr, output_ptr, other_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < 5  # Only first 5 are valid
    values = tl.load(input_ptr + offs, mask=mask)
    tl.store(output_ptr + offs, values)

@triton.jit
def compute_heavy_kernel(X_ptr, Y_ptr, N: tl.constexpr):
    pid = tl.program_id(0)
    acc = 0.0
    for i in range(1000000000):  # Large number of iterations
        acc += tl.load(X_ptr + pid) * 1.000001
    tl.store(Y_ptr + pid, acc)

def main():
    BLOCK_SIZE = 2**16
    # Input array of size 5
    x = torch.arange(1, 6, dtype=torch.float32, device='cuda')
    # Output array of size 8
    y = torch.zeros(BLOCK_SIZE, dtype=torch.float32, device='cuda')
    # Launch kernel (1 block)
    compute_heavy_kernel[(1,)](x, y, None)
    print(y)
    # Print output
    print('Output:', y.cpu().numpy())

    N = 1024 * 1024
    X = torch.randn(N, device='cuda', dtype=torch.float32)
    Y = torch.empty(N, device='cuda', dtype=torch.float32)

    compute_heavy_kernel[(N,)](X, Y, N)

if __name__ == "__main__":
    main()
