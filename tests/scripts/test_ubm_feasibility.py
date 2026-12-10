import torch


def test_finds_the_contact_whose_tokens_moved(load_script):
    module = load_script("ubm_feasibility")
    base = torch.zeros(1, 3 * module.PATCHES, 4)
    changed = base.clone()
    changed[0, module.PATCHES : 2 * module.PATCHES] = 1.0
    assert module.channel_of_largest_change(base, changed, 3) == 1
