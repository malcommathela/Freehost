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


def test_default_selection_is_qwen25_3b():
    settings = Settings.from_env()
    assert settings.model_id == "qwen2.5-3b-instruct"
    assert settings.model == "Qwen/Qwen2.5-3B-Instruct"
    assert settings.context_tokens == 32768
    assert settings.output_tokens == 2048
    assert Settings().model_id == "qwen2.5-3b-instruct"
    assert Settings().model == "Qwen/Qwen2.5-3B-Instruct"


def test_lightweight_15b_remains_available_as_opt_in(monkeypatch):
    monkeypatch.setenv("FREEHOST_MODEL_ID", "qwen2.5-1.5b-instruct")
    settings = Settings.from_env()
    assert settings.model_id == "qwen2.5-1.5b-instruct"
    assert settings.model == "Qwen/Qwen2.5-1.5B-Instruct"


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


def test_quantization_env_is_explicit_and_validated(monkeypatch):
    monkeypatch.setenv("FREEHOST_QUANTIZATION", "bnb-4bit")
    assert Settings.from_env().quantization == "bnb-4bit"
    monkeypatch.setenv("FREEHOST_QUANTIZATION", "none")
    assert Settings.from_env().quantization is None
    monkeypatch.setenv("FREEHOST_QUANTIZATION", "gguf")
    with pytest.raises(ValueError, match="unsupported FREEHOST_QUANTIZATION"):
        Settings.from_env()


def test_profiles_are_isolated_and_complete():
    assert model_profile("qwen2.5-1.5b-instruct").hf_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert model_profile("does-not-exist") is None
    for profile in MODEL_PROFILES.values():
        assert profile.context_tokens == 32768
        assert profile.output_tokens == 2048
    assert Settings().model_id == "qwen2.5-3b-instruct"


def test_all_profiles_carry_requirements_and_provenance():
    for profile in MODEL_PROFILES.values():
        assert profile.revision and len(profile.revision) == 40
        assert profile.artifact_bytes and profile.artifact_bytes > 0
        assert profile.min_ram_bytes and profile.min_ram_bytes > 0
        assert profile.min_vram_bytes and profile.min_vram_bytes > 0
        assert profile.license
        assert profile.resources_source
        assert profile.precision in {"fp16", "bnb-4bit", "bnb-8bit"}
        assert profile.min_vram_bytes < 14 * 1024**3
        assert profile.min_ram_bytes < 12 * 1024**3
    assert model_profile("qwen2.5-3b-instruct-bnb4").precision == "bnb-4bit"


def test_preflight_exact_fit_passes_and_one_byte_under_fails():
    from freehost.config import check_preflight, preflight_issues

    profile = model_profile("qwen2.5-3b-instruct")
    fit = dict(
        disk_free_bytes=profile.artifact_bytes + 1000,
        ram_bytes=profile.min_ram_bytes,
        vram_total_mb=15360,
        vram_used_mb=0,
        disk_reserve_bytes=1000,
        cache_max_bytes=20 * 1024**3,
    )
    assert preflight_issues(profile, **fit) == []
    check_preflight(profile, **fit)
    under_disk = dict(fit, disk_free_bytes=profile.artifact_bytes + 999)
    assert any("disk:" in issue for issue in preflight_issues(profile, **under_disk))
    under_ram = dict(fit, ram_bytes=profile.min_ram_bytes - 1)
    assert any("RAM:" in issue for issue in preflight_issues(profile, **under_ram))
    used_gpu = dict(fit, vram_used_mb=15360 - 1024)
    assert any("VRAM:" in issue for issue in preflight_issues(profile, **used_gpu))


def test_preflight_missing_measurements_fail_closed():
    from freehost.config import preflight_issues

    profile = model_profile("qwen2.5-1.5b-instruct")
    issues = preflight_issues(profile)
    assert any("disk:" in issue for issue in issues)
    assert any("RAM:" in issue for issue in issues)


def test_preflight_override_bypasses_resource_shortfalls_but_not_cache_cap():
    from freehost.config import preflight_issues

    profile = model_profile("qwen2.5-1.5b-instruct")
    short = dict(disk_free_bytes=0, ram_bytes=0, override=True)
    assert preflight_issues(profile, **short) == []
    capped = dict(short, cache_max_bytes=100)
    assert any(issue.startswith("cache:") for issue in preflight_issues(profile, **capped))


def test_preflight_cached_snapshot_needs_only_reserve(monkeypatch):
    from freehost.config import preflight_issues

    profile = model_profile("qwen2.5-1.5b-instruct")
    issues = preflight_issues(
        profile,
        disk_free_bytes=1000,
        ram_bytes=profile.min_ram_bytes,
        disk_reserve_bytes=1000,
        artifact_cached=True,
    )
    assert issues == []
    below = preflight_issues(
        profile,
        disk_free_bytes=999,
        ram_bytes=profile.min_ram_bytes,
        disk_reserve_bytes=1000,
        artifact_cached=True,
    )
    assert any("reserve" in issue for issue in below)


def test_custom_model_requirements_are_unknown_until_override(monkeypatch):
    from freehost.config import ModelProfile, preflight_issues, requirements_for

    monkeypatch.setenv("FREEHOST_MODEL_ID", "custom")
    monkeypatch.setenv("FREEHOST_MODEL", "org/custom-model")
    requirements = requirements_for(Settings.from_env())
    assert requirements.known is False
    assert requirements.artifact_bytes is None
    custom = ModelProfile("custom", "org/custom-model")
    assert any("unknown" in issue for issue in preflight_issues(custom, disk_free_bytes=10**12))
    assert preflight_issues(custom, override=True) == []


def test_quantized_vram_estimate_is_smaller_than_fp16():
    from freehost.config import precision_vram_bytes

    profile = model_profile("qwen2.5-3b-instruct")
    assert precision_vram_bytes(profile, "bnb-4bit") < precision_vram_bytes(profile, "fp16")
    assert precision_vram_bytes(profile, "bnb-8bit") < precision_vram_bytes(profile, "fp16")


def test_quantized_profile_resolves_its_precision(monkeypatch):
    from freehost.config import requirements_for

    monkeypatch.setenv("FREEHOST_MODEL_ID", "qwen2.5-3b-instruct-bnb4")
    requirements = requirements_for(Settings.from_env())
    assert requirements.known is True
    assert requirements.precision == "bnb-4bit"
    assert requirements.min_vram_bytes == 2_400_000_000
    assert requirements.revision == "aa8e72537993ba99e69dfaafa59ed015b17504d1"


def test_requirements_for_known_profile_uses_immutable_revision(monkeypatch):
    from freehost.config import requirements_for

    monkeypatch.setenv("FREEHOST_MODEL_ID", "qwen2.5-coder-3b-instruct")
    requirements = requirements_for(Settings.from_env())
    assert requirements.known is True
    assert requirements.revision == "488639f1ff808d1d3d0ba301aef8c11461451ec5"
    assert requirements.precision == "fp16"
