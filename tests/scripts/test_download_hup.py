import io

import pytest


def page(keys, token=None):
    body = "".join(f"<Contents><Key>{k}</Key><Size>{s}</Size></Contents>" for k, s in keys)
    more = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    return io.BytesIO(f"<R>{body}{more}</R>".encode())


def test_listing_follows_continuation(load_script, monkeypatch):
    module = load_script("download_hup")
    pages = iter([page([("a", 1)], token="t/1"), page([("b", 2)])])
    asked = []
    monkeypatch.setattr(
        module.urllib.request, "urlopen", lambda url, timeout: asked.append(url) or next(pages)
    )
    assert module.listing("ds004100/x") == [("a", 1), ("b", 2)]
    assert asked[1].endswith("continuation-token=t%2F1")


def test_fetch_refuses_paths_outside_root(load_script, monkeypatch, tmp_path):
    module = load_script("download_hup")
    monkeypatch.setattr(module, "ROOT", tmp_path / "root")
    with pytest.raises(ValueError):
        module.fetch("ds004100/../../escape", 1)


def test_main_trims_ids_and_selects_interictal(load_script, monkeypatch, tmp_path):
    module = load_script("download_hup")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "participants.tsv").write_text("participant_id\timplant\nsub-X \tSEEG\n")
    listed, fetched = [], []

    def listing(prefix):
        listed.append(prefix)
        if prefix != "ds004100/sub-X/":
            return []
        return [("k_task-interictal_ieeg.edf", 1), ("k_task-ictal_ieeg.edf", 1)]

    monkeypatch.setattr(module, "listing", listing)
    monkeypatch.setattr(module, "fetch", lambda key, size: fetched.append(key))
    module.main([])
    assert "ds004100/sub-X/" in listed
    assert fetched == ["k_task-interictal_ieeg.edf"]
