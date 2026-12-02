import os
from pathlib import Path

import pytest
import torch

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


@pytest.fixture(scope="session")
def tok():
    from pokescolha.tokenizer import Tokenizador
    return Tokenizador.carregar(ROOT / "models" / "tokenizer.json")


@pytest.fixture(scope="session")
def sistema():
    from pokescolha.generation import PokEscolha
    return PokEscolha()
