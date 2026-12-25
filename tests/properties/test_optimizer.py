import pytest
import torch

from sra_optimization.optim import SPSAState, initialize_state, run_spsa, spsa_transition


pytestmark = [pytest.mark.unit, pytest.mark.replay]


def objective(p): return -(p - 0.3).square().sum(dim=-1)
def repair(p): return p.clamp(-1, 1)


def test_exact_counts_monotonicity_and_continuation():
    p = torch.tensor([[0.8, -0.5]], dtype=torch.float64)
    perturb = torch.tensor([[1., -1.], [-1., 1.], [1., 1.], [-1., -1.]], dtype=torch.float64)
    initial = initialize_state(p, objective, repair)
    whole, trace = run_spsa(initial, objective, repair, perturb, steps=4, eta0=0.1, c0=0.02, beta=0.6)
    first, _ = run_spsa(initial, objective, repair, perturb, steps=2, eta0=0.1, c0=0.02, beta=0.6)
    continued, _ = run_spsa(first, objective, repair, perturb, steps=2, eta0=0.1, c0=0.02, beta=0.6)
    torch.testing.assert_close(whole.params, continued.params)
    torch.testing.assert_close(whole.momentum, continued.momentum)
    assert whole.iteration == continued.iteration == 4
    assert whole.perturbation_position == 4
    assert whole.evaluation_count.item() == 13
    values = torch.stack([initial.incumbent] + [s.incumbent for s in trace])
    assert (values[1:] >= values[:-1]).all()


def test_arbitrary_nonzero_momentum_classical_du_equivalence():
    state = SPSAState(torch.tensor([[0.2, -0.1]], dtype=torch.float64), objective(torch.tensor([[0.2, -0.1]], dtype=torch.float64)), 7, torch.tensor([[0.4, -0.7]], dtype=torch.float64), torch.tensor([22]), 7, torch.tensor([True]))
    delta = torch.tensor([[1., -1.]], dtype=torch.float64)
    kwargs = dict(eta=torch.tensor(0.07), c=torch.tensor(0.03), beta=torch.tensor(0.37), preconditioner=torch.tensor([0.8, 1.2]))
    classical = spsa_transition(state, objective, repair, delta, **kwargs)
    unfolded_operator = spsa_transition(state, objective, repair, delta, **kwargs)
    for name in ("params", "incumbent", "momentum", "evaluation_count", "accepted"):
        torch.testing.assert_close(getattr(classical, name), getattr(unfolded_operator, name))

