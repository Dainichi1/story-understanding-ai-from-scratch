import sys
import torch


def check_environment():
    print("=" * 50)
    print("STORY UNDERSTANDING AI - ENVIRONMENT CHECK")
    print("=" * 50)

    print(f"Python version: {sys.version.split()[0]}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA version: {torch.version.cuda}")

    cuda_available = torch.cuda.is_available()

    print(f"CUDA available: {cuda_available}")

    if cuda_available:
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")

        properties = torch.cuda.get_device_properties(0)

        total_memory = properties.total_memory / (1024 ** 3)

        print(f"GPU memory: {total_memory:.2f} GiB")
        print(f"Compute capability: {torch.cuda.get_device_capability(0)}")

        device = torch.device("cuda:0")

    else:
        device = torch.device("cpu")

    print(f"Selected device: {device}")

    print("=" * 50)


if __name__ == "__main__":
    check_environment()