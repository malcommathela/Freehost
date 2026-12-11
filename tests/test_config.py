import pytest

from freehost.config import MODEL_PROFILES, Settings, model_profile

ENV_KEYS = (
    "FREEHOST_MODEL",
    "FREEHOST_MODEL_ID",
    "FREEHOST_CONTEXT_TOKENS",
    "FREEHOST_OUTPUT_TOKENS",
    "FREEHOST_CACHE_MAX_BYTES",
    "FREEHOST_DISK_RESERVE_BYTES",
    "FREEHOST_QUANTIZATION",
    "FREEHOST_MODEL_REVISION",
    "FREEHOST_ALLOW_RESOURCE_OVERRIDE",
)


@pytest.fixture(autouse=True)
def clean_model_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_default_selection_is_qwen25_15b():
    settings = Settings.from_env()
    assert settings.model_id == "qwen2.5-1.5b-instruct"
    assert settings.model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert settings.context_tokens == 32768
    assert settings.output_tokens == 2048


def test_model_id_selects_profile(monkeypatch):
    monkeypatch.setenv("FREEHOST_MODEL_ID", "qwen3-4b-instruct-2507")
    settings = Settings.from_env()
    assert settings.model == "Qwen/Qwen3-4B-Instruct-2507"
    assert settings.context_tokens == 32768


def test_legacy_qwen_pair_still_works(monkeypatch):
    monkeypatch.setenv("FREEHOST_MODEL_ID", "qwen2.5-3b-instruct")
    monkeypatch.setenv("FREEHOST_MODEL", "Qwen/Qwen2.5-3B-Instruct")
    settings = Settings.from_env()
    assert settings.model_id == "qwen2.5-3b-instruct"
    assert settings.model == "Qwen/Qwen2.5-3B-Instruct"


def test_explicit_model_wins_over_profile(monkeypatch):
    monkeypatch.setenv("FREEHOST_MODEL_ID", "qwen2.5-3b-instruct")
    monkeypatch.setenv("FREEHOST_MODEL", "org/custom-model")
    settings = Settings.from_env()
    assert settings.model == "org/custom-model"


def test_unknown_model_id_without_explicit_model_rejected(monkeypatch):
    monkeypatch.setenv("FREEHOST_MODEL_ID", "no-such-model")
    with pytest.raises(ValueError, match="unknown FREEHOST_MODEL_ID"):
        Settings.from_env()


def test_unknown_model_id_with_explicit_model_allowed(monkeypatch):
    monkeypatch.setenv("FREEHOST_MODEL_ID", "my-custom")
    monkeypatch.setenv("FREEHOST_MODEL", "org/custom-model")
    settings = Settings.from_env()
    assert settings.model_id == "my-custom"
    assert settings.model == "org/custom-model"


def test_context_override_beats_profile(monkeypatch):
    monkeypatch.setenv("FREEHOST_MODEL_ID", "qwen3-4b-instruct-2507")
    monkeypatch.setenv("FREEHOST_CONTEXT_TOKENS", "8192")
    settings = Settings.from_env()
    assert settings.model == "Qwen/Qwen3-4B-Instruct-2507"
    assert settings.context_tokens == 8192


def test_cache_defaults_are_bounded_and_validated(monkeypatch):
    settings = Settings.from_env()
    assert settings.cache_max_bytes > 0
    assert settings.disk_reserve_bytes > 0
    monkeypatch.setenv("FREEHOST_CACHE_MAX_BYTES", "12345")
    monkeypatch.setenv("FREEHOST_DISK_RESERVE_BYTES", "0")
    settings = Settings.from_env()
    assert settings.cache_max_bytes == 12345
    assert settings.disk_reserve_bytes == 0
    monkeypatch.setenv("FREEHOST_CACHE_MAX_BYTES", "0")
    with pytest.raises(ValueError, match="must be positive"):
        Settings.from_env()
    with pytest.raises(ValueError, match="must be positive"):
        Settings(cache_max_bytes=0)


def test_profiles_are_isolated_and_complete():
    assert model_profile("qwen2.5-1.5b-instruct").hf_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert model_profile("does-not-exist") is None
    for profile in MODEL_PROFILES.values():
        assert profile.context_tokens == 32768
        assert profile.output_tokens == 2048
    assert Settings().model_id == "qwen2.5-1.5b-instruct"
