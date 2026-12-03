"""Tests for the licence guard's purposes.

Settings are built with ``_env_file=None`` and dummy values, so these tests
never read ``.env`` and never hold a real key.
"""

from __future__ import annotations

import pytest

from app.core.config import ALLOWLISTED_TEST_RENDERERS, GatewaySettings


def settings_for(model: str) -> GatewaySettings:
    return GatewaySettings(
        _env_file=None, base_url="https://gateway.invalid", api_key="dummy", model=model
    )


def test_evaluation_is_allowed_for_the_training_allowlist() -> None:
    settings_for("deepseek/deepseek-v4.1-flash-1017").assert_generation_allowed(
        purpose="evaluation"
    )


def test_evaluation_is_not_widened_to_test_renderers() -> None:
    """Naming a run "evaluation" must never unlock more models than "training".

    A model that may render test documents is not thereby allowed here.
    """
    renderer = ALLOWLISTED_TEST_RENDERERS[0]
    settings_for(renderer).assert_generation_allowed(purpose="test_rendering")
    with pytest.raises(RuntimeError, match="not allowlisted for evaluation"):
        settings_for(renderer).assert_generation_allowed(purpose="evaluation")


def test_evaluation_refuses_an_unlisted_provider() -> None:
    with pytest.raises(RuntimeError, match="not allowlisted"):
        settings_for("someprovider/some-model").assert_generation_allowed(
            purpose="evaluation"
        )


def test_unknown_purpose_is_refused() -> None:
    with pytest.raises(RuntimeError, match="unknown purpose"):
        settings_for("deepseek/deepseek-v4.1-flash-1017").assert_generation_allowed(
            purpose="benchmarking"
        )


def test_unconfigured_gateway_is_refused_for_evaluation() -> None:
    settings = GatewaySettings(_env_file=None, base_url="", api_key="", model="")
    with pytest.raises(RuntimeError, match="not configured"):
        settings.assert_generation_allowed(purpose="evaluation")


def test_second_family_purpose_allows_only_the_listed_model() -> None:
    from app.core.config import ALLOWLISTED_SECOND_FAMILY

    settings_for(ALLOWLISTED_SECOND_FAMILY[0]).assert_generation_allowed(
        purpose="second_family_evaluation"
    )
    for other in ("microsoft/phi-4", "mistralai/some-other-mistral"):
        with pytest.raises(RuntimeError, match="not allowlisted for second_family_evaluation"):
            settings_for(other).assert_generation_allowed(purpose="second_family_evaluation")


def test_second_family_entries_are_licence_checked_renderers() -> None:
    from app.core.config import ALLOWLISTED_SECOND_FAMILY

    assert set(ALLOWLISTED_SECOND_FAMILY) <= set(ALLOWLISTED_TEST_RENDERERS)


def test_plain_evaluation_still_refuses_the_second_family() -> None:
    from app.core.config import ALLOWLISTED_SECOND_FAMILY

    with pytest.raises(RuntimeError, match="not allowlisted for evaluation"):
        settings_for(ALLOWLISTED_SECOND_FAMILY[0]).assert_generation_allowed(purpose="evaluation")


def test_serving_is_held_to_the_training_allowlist() -> None:
    settings_for("deepseek/deepseek-v4.1-flash-1017").assert_generation_allowed(purpose="serving")
    with pytest.raises(RuntimeError, match="not allowlisted for serving"):
        settings_for(ALLOWLISTED_TEST_RENDERERS[0]).assert_generation_allowed(purpose="serving")
