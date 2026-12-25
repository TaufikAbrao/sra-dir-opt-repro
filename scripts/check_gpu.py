from __future__ import annotations

import torch


def main() -> None:
    available = torch.cuda.is_available()
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"GPU ready: {available}")
    print(f"GPU: {torch.cuda.get_device_name(0) if available else 'NOT FOUND'}")

    if not available:
        raise SystemExit("CUDA is not available. Stop before running simulations.")
    if not str(torch.version.cuda).startswith("12.8"):
        raise SystemExit("This project expects the PyTorch CUDA 12.8 build.")


if __name__ == "__main__":
    main()
