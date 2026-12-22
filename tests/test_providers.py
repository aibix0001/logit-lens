import json
import stat
import urllib.error

import pytest

from lens import providers


@pytest.fixture
def store(tmp_path):
    return providers.ProviderStore(tmp_path / "data" / "providers.json")


def test_a_key_is_stored_but_never_part_of_the_public_view(store):
    saved = store.save("openrouter", " OpenRouter ", "https://openrouter.ai/api/v1/", "m", "sk-secret")
    assert saved == {"id": "openrouter", "name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1", "model": "m", "key_set": True}
    assert store.public() == [saved] and "sk-secret" not in json.dumps(store.public())
    assert store.get("openrouter")["api_key"] == "sk-secret"
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600


def test_the_key_is_kept_on_a_change_but_dropped_with_a_new_address(store):
    store.save("p", "P", "https://a.example/v1", "", "k1")
    assert store.save("p", "P renamed", "https://a.example/v1", "m2", None)["key_set"] is True
    assert store.get("p")["api_key"] == "k1"
    # the address changes and no key comes with it: the stored key must not go to the new address
    assert store.save("p", "P", "https://b.example/v1", "", None)["key_set"] is False
    assert store.get("p")["api_key"] == ""
    # an empty key removes it
    store.save("p", "P", "https://b.example/v1", "", "k2")
    assert store.save("p", "P", "https://b.example/v1", "", "")["key_set"] is False


def test_delete_and_missing(store):
    store.save("p", "P", "https://a.example/v1", "", None)
    assert store.delete("p") is True and store.delete("p") is False
    assert store.public() == [] and store.get("p") is None


@pytest.mark.parametrize(
    "pid, name, url",
    [
        ("Bad Id", "P", "https://a.example/v1"),
        ("p", "", "https://a.example/v1"),
        ("p", "P", "ftp://a.example/v1"),
        ("p", "P", "https://"),
        ("p", "P", "https://user:pw@a.example/v1"),
        ("p", "P", "https://a.example/v1?key=1"),
    ],
)
def test_entries_that_cannot_be_stored(store, pid, name, url):
    with pytest.raises(providers.Invalid):
        store.save(pid, name, url, "", None)
    assert store.public() == []


def test_the_test_says_what_happened():
    provider = {"base_url": "https://a.example/v1", "model": "m1", "api_key": "k"}
    ok = providers.test(provider, request=lambda p, path: {"data": [{"id": "m1"}, {"id": "m2"}]})
    assert ok == {"ok": True, "message": "The provider answered with 2 models. m1 is one of them."}
    assert providers.test({**provider, "model": "m9"}, request=lambda p, path: {"data": [{"id": "m1"}]})["ok"] is False

    def refuse(p, path):
        raise urllib.error.HTTPError(p["base_url"] + path, 401, "Unauthorized", None, None)

    assert providers.test(provider, request=refuse) == {"ok": False, "message": "The provider answered 401 Unauthorized."}

    def silent(p, path):
        raise urllib.error.URLError("no route")

    assert "did not answer" in providers.test(provider, request=silent)["message"]
    assert "OpenAI format" in providers.test(provider, request=lambda p, path: {"models": []})["message"]
