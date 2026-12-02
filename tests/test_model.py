"""Rede: shapes, máscara causal, gradientes e número de parâmetros."""
import torch

from pokescolha.model import Config, MiniGPT


def modelo(v=50):
    torch.manual_seed(0)
    m = MiniGPT(Config(vocab_size=v, d=32, T=64, L=2, h=4, dropout=0.0))
    m.eval()
    return m


def test_shape_dos_logits():
    x = torch.randint(0, 50, (3, 20))
    assert modelo()(x).shape == (3, 20, 50)


def test_mascara_causal_nao_ve_o_futuro():
    m = modelo()
    x = torch.randint(0, 50, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 50          # altera só o "futuro"
    with torch.no_grad():
        a, b = m(x), m(y)
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-6)   # passado idêntico
    assert not torch.allclose(a[0, 10:], b[0, 10:])


def test_backward_gera_gradientes_em_todos_os_pesos():
    m = modelo()
    m.train()
    x = torch.randint(0, 50, (2, 12))
    loss = torch.nn.functional.cross_entropy(m(x)[:, :-1].reshape(-1, 50), x[:, 1:].reshape(-1))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_loss_inicial_proxima_de_ln_V():
    m = modelo(v=420)
    x = torch.randint(0, 420, (4, 30))
    with torch.no_grad():
        loss = torch.nn.functional.cross_entropy(m(x).reshape(-1, 420), torch.randint(0, 420, (120,)))
    assert abs(loss.item() - torch.log(torch.tensor(420.)).item()) < 0.3


def test_janela_de_contexto_respeitada():
    import pytest
    with pytest.raises(ValueError):
        modelo()(torch.zeros(1, 65, dtype=torch.long))
