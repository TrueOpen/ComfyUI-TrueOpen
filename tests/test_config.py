import json

import pytest

from trueopen import config
from trueopen.errors import TrueOpenError


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.delenv("TRUEOPEN_API_KEY", raising=False)
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config.json")
    return tmp_path / "config.json"


def test_environment_variable_wins_over_the_file(monkeypatch, isolated):
    isolated.write_text(json.dumps({"api_key": "sk-tollm-file"}))
    monkeypatch.setenv("TRUEOPEN_API_KEY", "  sk-tollm-env\n")
    assert config.load_api_key() == "sk-tollm-env"


def test_file_is_used_when_the_variable_is_empty(monkeypatch, isolated):
    monkeypatch.setenv("TRUEOPEN_API_KEY", "")
    isolated.write_text(json.dumps({"api_key": "sk-tollm-file"}), encoding="utf-8-sig")  # Windows Notepad adds a BOM
    assert config.load_api_key() == "sk-tollm-file"


@pytest.mark.parametrize("content", [None, "{}", '{"api_key": ""}', "[]", '{"api_key": 5}'])
def test_missing_key_explains_both_places(isolated, content):
    if content is not None:
        isolated.write_text(content)
    with pytest.raises(TrueOpenError) as e:
        config.load_api_key()
    assert "TRUEOPEN_API_KEY" in str(e.value) and "config.json" in str(e.value)
    assert "https://platform.trueopen.ai/keys" in str(e.value)


def test_broken_json_is_reported_without_its_content(isolated):
    isolated.write_text('{"api_key": "sk-tollm-secret"')
    with pytest.raises(TrueOpenError) as e:
        config.load_api_key()
    assert "not valid JSON" in str(e.value)
    assert "secret" not in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__


@pytest.mark.parametrize("key", ["sk-tollm-a\nb", "sk-tollm-a b", "sk-tollm-\u4e2d\u6587", "\u201csk-tollm-a\u201d"])
def test_malformed_key_is_rejected_without_echoing_it(monkeypatch, key):
    # requests would put the whole header value, key included, into its own exception
    monkeypatch.setenv("TRUEOPEN_API_KEY", key)
    with pytest.raises(TrueOpenError) as e:
        config.load_api_key()
    assert "sk-tollm-" not in str(e.value)
