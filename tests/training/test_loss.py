import pytest


def test_target_loss_and_gradients_match_dense_ce() -> None:
    torch = pytest.importorskip("torch")
    from gemma4_agent.training.model import target_nll

    torch.manual_seed(3)
    hidden = torch.randn(2, 7, 5, requires_grad=True)
    weight = torch.randn(19, 5)
    labels = torch.randint(0, 19, (2, 7))
    labels[:, 0] = -100
    labels[0, 2] = -100
    loss = target_nll(hidden, weight, labels, 30, 2).mean()
    logits = torch.tanh((hidden[:, :-1] @ weight.t()) / 30) * 30
    expected = torch.nn.functional.cross_entropy(logits.reshape(-1, 19), labels[:, 1:].reshape(-1))
    torch.testing.assert_close(loss, expected)
    grad = torch.autograd.grad(loss, hidden, retain_graph=True)[0]
    dense_grad = torch.autograd.grad(expected, hidden)[0]
    torch.testing.assert_close(grad, dense_grad)


def test_sliding_attention_keeps_sequence_axis() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import AttentionInterface

    from gemma4_agent.training.model import install_sliding_blocks

    class Attention:
        training = False
        num_key_value_groups = 1
        sliding_window = 16

    query = torch.randn(1, 2, 4103, 8)
    keys = torch.randn_like(query)
    values = torch.randn_like(query)
    positions = torch.arange(4103)
    mask = (
        (positions[:, None] >= positions[None, :]) & (positions[:, None] - positions[None, :] <= 16)
    )[None, None]
    expected, _ = sdpa_attention_forward(Attention(), query, keys, values, mask, is_causal=False)
    try:
        install_sliding_blocks(2048)
        actual, _ = AttentionInterface()["sdpa"](
            Attention(), query, keys, values, mask, is_causal=False
        )
        assert actual.shape == expected.shape == (1, 4103, 2, 8)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    finally:
        AttentionInterface.register("sdpa", sdpa_attention_forward)
