def test_compare_counts_agreement(load_script):
    module = load_script("check_aied_port")
    theirs = {(1000, frozenset({1})), (5000, frozenset({2}))}
    mine = {(1000, frozenset({1})), (9000, frozenset({2}))}
    result = module.compare(theirs, mine)
    assert (result["published"], result["ours"], result["identical"]) == (2, 2, 1)
    assert result["published_within_half_second"] == 0.5
