import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import pytest
import torch
from model import (NewTypePhysicalAI, Ensemble, count_parameters,
                   resolve_device, ensure_fp32)


def test_forward_shape_fp32():
    m = ensure_fp32(NewTypePhysicalAI())
    x = torch.randn(3, 16, 4)
    y = m(x)
    assert y.shape == (3, 4)
    assert y.dtype == torch.float32
    assert all(p.dtype == torch.float32 for p in m.parameters())


def test_ensemble_and_params():
    ens = Ensemble([NewTypePhysicalAI(), NewTypePhysicalAI()])
    assert ens(torch.randn(2, 16, 4)).shape == (2, 4)
    assert count_parameters(NewTypePhysicalAI()) > 0


def test_resolve_device():
    assert resolve_device('cpu').type == 'cpu'
    assert resolve_device('auto').type in ('cpu', 'cuda')
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_device('cuda')


def test_cpu_gpu_consistency():
    if not torch.cuda.is_available():
        pytest.skip('no CUDA GPU')
    torch.manual_seed(0)
    m = ensure_fp32(NewTypePhysicalAI())
    x = torch.randn(4, 16, 4)
    with torch.no_grad():
        cpu = m(x)
        gpu = m.to('cuda:0')(x.to('cuda:0')).cpu()
    assert torch.allclose(cpu, gpu, rtol=1e-4, atol=1e-5)
