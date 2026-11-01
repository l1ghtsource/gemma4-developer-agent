import math

import pytest

from gemma4_agent.training.rl_objective import RLObjective, finite_optimizer_step, policy_loss


def test_actual_behavior_probs_change_gradient_even_at_old_policy():
    torch = pytest.importorskip("torch")
    current = torch.tensor([-2.0, -2.0], requires_grad=True)
    old = current.detach().clone()
    behavior = torch.tensor([-2.0, -2.0 - math.log(2)])
    loss, metrics = policy_loss(current, old, behavior, 1, 2, RLObjective(normalization_tokens=10))
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([-0.05, -0.1]))
    assert metrics["ratio_mean"] == 1
    assert metrics["importance_mean"] == 1.5


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_clip_and_loss_equal_declared_scalar_formula(sign):
    torch = pytest.importorskip("torch")
    old = torch.tensor([-3.0, -3.0, -3.0])
    ratio = torch.tensor([0.5, 1.0, 1.5])
    current = (old + ratio.log()).requires_grad_()
    loss, _ = policy_loss(current, old, old, sign, 4, RLObjective(normalization_tokens=10))
    expected = -sum(min(float(x) * sign, min(1.28, max(0.8, float(x))) * sign) for x in ratio) / 40
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert current.grad[0 if sign < 0 else 2].item() == 0


def test_splitting_turns_does_not_change_episode_objective():
    torch = pytest.importorskip("torch")
    x = torch.tensor([-1.0, -2.0, -3.0], requires_grad=True)
    objective = RLObjective(normalization_tokens=20)
    complete, _ = policy_loss(x, x.detach(), x.detach(), 0.5, 4, objective)
    parts = [policy_loss(z, z.detach(), z.detach(), 0.5, 4, objective)[0] for z in (x[:1], x[1:])]
    torch.testing.assert_close(complete, sum(parts))


def test_nonfinite_gradient_cannot_step_optimizer():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters())
    original = model.weight.detach().clone()
    model.weight.grad = torch.full_like(model.weight, float("nan"))
    with pytest.raises(FloatingPointError):
        finite_optimizer_step(model, optimizer)
    torch.testing.assert_close(model.weight, original)
    assert not optimizer.state


def test_exact_sample_scoring_matches_dense_temperature_scaled_distribution():
    torch = pytest.importorskip("torch")
    from gemma4_agent.training.model import sampled_logprobs

    torch.manual_seed(9)
    hidden = torch.randn(1, 6, 4, requires_grad=True)
    weight = torch.randn(13, 4)
    labels = torch.tensor([[-100, -100, -100, 5, 11, 2]])
    result = sampled_logprobs(hidden, weight, labels, 30, 0.7, chunk=2)
    dense = torch.log_softmax(torch.tanh((hidden[0, 2:5] @ weight.t()) / 30) * 30 / 0.7, dim=-1)
    expected = dense.gather(-1, labels[0, 3:, None]).squeeze(-1)
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    assert hidden.grad[0, :2].abs().sum() == 0
    assert hidden.grad[0, 2:5].abs().sum() > 0


def test_real_optimizer_increases_success_and_decreases_failure_probability():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    probabilities = torch.log_softmax(model(torch.ones(1, 1))[0], dim=-1)
    objective = RLObjective(normalization_tokens=1)
    losses = [
        policy_loss(
            probabilities[i : i + 1],
            probabilities[i : i + 1].detach(),
            probabilities[i : i + 1].detach(),
            a,
            2,
            objective,
        )[0]
        for i, a in ((0, -1), (1, 1))
    ]
    sum(losses).backward()
    finite_optimizer_step(model, optimizer)
    after = torch.softmax(model(torch.ones(1, 1))[0], dim=-1)
    assert after[1] > 0.5
    assert after[0] < 0.5


def test_extreme_but_finite_importance_diagnostics_remain_finite():
    torch = pytest.importorskip("torch")
    loss, metrics = policy_loss(
        torch.tensor([-79.0]), torch.tensor([-79.0]), torch.tensor([-1.0]), 1, 4, RLObjective()
    )
    assert torch.isfinite(loss)
    assert all(math.isfinite(value) for value in metrics.values())


def test_nonfinite_behavior_probability_is_not_silently_masked():
    torch = pytest.importorskip("torch")
    with pytest.raises(FloatingPointError):
        policy_loss(
            torch.tensor([-1.0]),
            torch.tensor([-1.0]),
            torch.tensor([float("nan")]),
            1,
            4,
            RLObjective(),
        )


@pytest.mark.parametrize(("old", "behavior"), [(-100.0, -1.0), (-1.0, -400.0)])
def test_capped_behavior_correction_is_stable_before_exponentiation(old, behavior):
    torch = pytest.importorskip("torch")
    current = torch.tensor([old], requires_grad=True)
    loss, metrics = policy_loss(
        current,
        current.detach(),
        torch.tensor([behavior]),
        1,
        1,
        RLObjective(normalization_tokens=1),
    )
    assert torch.isfinite(loss)
    assert all(math.isfinite(value) for value in metrics.values())
    loss.backward()
    assert torch.isfinite(current.grad).all()
    if old > behavior:
        assert loss.item() == pytest.approx(-2.0)
        assert current.grad.item() == pytest.approx(-2.0)


def test_stable_cap_preserves_previous_in_range_loss_and_gradient():
    torch = pytest.importorskip("torch")
    old = torch.full((5,), -50.0)
    behavior = old - torch.tensor([-20.0, -3.0, -0.1, 0.7, 8.0])
    current = old.clone().requires_grad_()
    loss, _ = policy_loss(current, old, behavior, 1, 3, RLObjective(normalization_tokens=10))
    previous_weight = (old - behavior).exp().clamp(max=2)
    expected = -previous_weight.sum() / 30
    assert torch.equal(loss, expected)
    loss.backward()
    torch.testing.assert_close(current.grad, -previous_weight / 30)


def test_all_underflowed_behavior_weights_stop_before_update():
    torch = pytest.importorskip("torch")
    with pytest.raises(FloatingPointError, match="underflowed"):
        policy_loss(
            torch.tensor([-1000.0]),
            torch.tensor([-1000.0]),
            torch.tensor([-1.0]),
            1,
            1,
            RLObjective(),
        )
