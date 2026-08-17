import pytest
import torch


@pytest.fixture(scope="session")
def tiny_model():
    """A small TransformerLens toy model (a few MB, not the 500MB GPT-2)."""
    from transformer_lens import HookedTransformer

    torch.manual_seed(0)
    model = HookedTransformer.from_pretrained("attn-only-2l")
    model.eval()
    return model
