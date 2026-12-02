from unittest.mock import patch

import pytest
from pdf2epub.core.validators import agent


def test_default_verifier_uses_luna():
    with patch.object(agent, "create_configured_model", create=True) as factory:
        agent.get_verification_model({})
    factory.assert_called_once_with("gpt-6-luna", provider_name="codex", provider_config={"type": "codex"})


@pytest.mark.parametrize("validator", [agent.PolishBatchValidator, agent.TranslationBatchValidator])
def test_batch_verifier_uses_selected_config_not_cwd(validator):
    config = {"batch": {"verification": {"provider": "custom", "model": "chosen"}},
              "credentials": {"providers": {"custom": {"type": "openai", "api_key": "test"}}}}
    with patch.object(agent, "create_configured_model", create=True) as factory, \
         patch.object(agent.AgentVerifier, "verify", return_value=[]), \
         patch.object(agent, "Agent"):
        validator(config=config).validate_batch({"x": agent.VerificationFile(key="x", original="x", processed="x")})
    factory.assert_called_once_with("chosen", provider_name="custom", provider_config=config["credentials"]["providers"]["custom"])

@pytest.mark.parametrize("task_type", ["polish", "translate"])
def test_pipeline_passes_task_configuration(tmp_path, task_type):
    from types import SimpleNamespace
    from pdf2epub.core.factory_v2 import create_processing_pipeline_v2
    config = {"batch": {"verification": {"provider": "codex", "model": "gpt-6-luna"}}}
    pipeline = create_processing_pipeline_v2(
        processor=SimpleNamespace(name=task_type), output_dir=tmp_path,
        llm_client=None, config=config, task_type=task_type,
    )
    assert pipeline._batch_validators[0].config is config
