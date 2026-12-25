from __future__ import annotations

import torch


def main() -> None:
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"CPU threads: {torch.get_num_threads()}")

    if torch.version.cuda is not None:
        raise SystemExit("This is not the CPU-only PyTorch build.")
    print("CPU environment ready: True")


if __name__ == "__main__":
    main()
