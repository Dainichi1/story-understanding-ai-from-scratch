import torch


def test_gpu():
    print("=" * 50)
    print("STORY UNDERSTANDING AI - GPU TEST")
    print("=" * 50)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.device("cuda:0")

    # Create two matrices in CPU memory
    matrix_a = torch.tensor(
        [[1, 2], [3, 4]],
        dtype=torch.float32
    )

    matrix_b = torch.tensor(
        [[5, 6], [7, 8]],
        dtype=torch.float32
    )

    print("\nMatrix A:")
    print(matrix_a)

    print("\nMatrix B:")
    print(matrix_b)

    print(f"\nOriginal device: {matrix_a.device}")

    # Perform matrix multiplication on the CPU
    result_cpu = torch.matmul(matrix_a, matrix_b)

    # Transfer matrices from CPU to GPU
    matrix_a_gpu = matrix_a.to(device)
    matrix_b_gpu = matrix_b.to(device)

    print(f"\nGPU device: {matrix_a_gpu.device}")

    # Perform matrix multiplication on the GPU
    result_gpu = torch.matmul(
        matrix_a_gpu,
        matrix_b_gpu
    )

    print("\nCPU result:")
    print(result_cpu)

    print("\nGPU result:")
    print(result_gpu)

    # Compare CPU and GPU results
    results_match = torch.allclose(
        result_cpu,
        result_gpu.cpu()
    )

    print(f"\nResults match: {results_match}")

    assert results_match, "CPU and GPU results do not match"

    print("\nGPU test completed successfully")
    print("=" * 50)


if __name__ == "__main__":
    test_gpu()