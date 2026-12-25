import pytest
import torch

from sra_optimization.models import DirectionEncoder
from sra_optimization.physics import directivity


@pytest.mark.smoke_cuda
def test_cuda_forward_backward_and_parity():
    if not torch.cuda.is_available():
        pytest.skip(f"CUDA unavailable: torch={torch.__version__}, torch.version.cuda={torch.version.cuda!r}")
    cpu = torch.tensor([[[0., 0., 0.], [0.5, 0., 0.], [1., 0., 0.]]], dtype=torch.float64, requires_grad=True)
    dirs = torch.tensor([[[0., 0., 1.], [1., 0., 0.]]], dtype=torch.float64)
    expected = directivity(cpu, dirs, chunk_size=2)
    gpu = cpu.detach().cuda().requires_grad_(); got = directivity(gpu, dirs.cuda(), chunk_size=2)
    got.sum().backward()
    torch.testing.assert_close(got.cpu(), expected, atol=1e-10, rtol=1e-10)
    assert torch.isfinite(gpu.grad).all()


@pytest.mark.smoke_cuda
def test_cuda_encoder_initialization_uses_cuda_generator():
    if not torch.cuda.is_available():
        pytest.skip(f"CUDA unavailable: torch={torch.__version__}, torch.version.cuda={torch.version.cuda!r}")
    lower = torch.full((5,), -1.0, device="cuda", dtype=torch.float64)
    upper = torch.full((5,), 1.0, device="cuda", dtype=torch.float64)
    generator = torch.Generator(device="cuda").manual_seed(17)
    encoder = DirectionEncoder(5, 8, 2, lower, upper, generator=generator).to(device="cuda", dtype=torch.float64)
    direction = torch.tensor([[0.0, 0.0, 1.0]], device="cuda", dtype=torch.float64)
    output = encoder(direction)
    assert output.device.type == "cuda"
    assert output.dtype == torch.float64
    assert torch.isfinite(output).all()
