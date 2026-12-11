import sys

import pytest
import torch
from safetensors.torch import save_file


@pytest.fixture
def module(load_script, pytestconfig):
    sys.path.insert(0, str(pytestconfig.rootpath / "scripts"))  # it imports embed_hup beside it
    return load_script("extract_tokens")


def test_embed_tokens_keeps_all_sixteen_tokens_per_window_and_contact(module):
    inputs = {"x": torch.arange(3 * 2 * 5, dtype=torch.float32).reshape(3, 2, 5)}

    def model(x):
        return x.sum(-1)[..., None, None].repeat(1, 1, 16, 4).reshape(len(x), 32, 4)

    out = module.embed_tokens(model, inputs, "cpu", batch=2)
    assert out.shape == (3, 2, 16, 4) and out.dtype == torch.float16
    assert out[2, 1, 15, 0] == inputs["x"][2, 1].sum()


def test_check_against_accepts_the_average_and_refuses_anything_else(module):
    tokens = torch.ones(3, 2, 16, 4)
    assert module.check_against(tokens, torch.ones(3, 2, 4), "a") == 0
    with pytest.raises(ValueError, match="differs"):
        module.check_against(tokens, torch.zeros(3, 2, 4), "a")
    with pytest.raises(ValueError, match="shapes"):
        module.check_against(tokens, torch.ones(2, 2, 4), "a")


def test_still_matches_refuses_stale_tokens(module, tmp_path):
    meta = {"contacts": '["a", "b"]'}
    save_file({"tokens": torch.ones(3, 2, 16, 4)}, tmp_path / "t", metadata=meta)
    save_file({"embedding": torch.ones(3, 2, 4)}, tmp_path / "same", metadata=meta)
    save_file({"embedding": torch.zeros(3, 2, 4)}, tmp_path / "new", metadata=meta)
    assert module.still_matches(tmp_path / "t", tmp_path / "same") == 0
    assert module.still_matches(tmp_path / "t", tmp_path / "new") is None
