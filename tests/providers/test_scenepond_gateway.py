import json

import httpx
import pytest
from openai import AsyncOpenAI

from nanobot.config.schema import Config, ProvidersConfig
from nanobot.providers.factory import make_provider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.providers.registry import PROVIDERS, find_by_name
from nanobot.providers.routing import resolve_provider_route
from nanobot.webui.settings_models import provider_models_payload


def test_scenepond_config_and_registry_contract() -> None:
    assert hasattr(ProvidersConfig(), "scenepond")
    specs = {spec.name: spec for spec in PROVIDERS}
    assert "scenepond" in specs
    spec = specs["scenepond"]
    assert spec.backend == "openai_compat"
    assert spec.env_key == "SCENEPOND_API_KEY"
    assert spec.display_name == "Scenepond"
    assert spec.is_gateway is True
    assert spec.detect_by_base_keyword == "scenepond"
    assert spec.default_api_base == "https://open.scenepond.ai/v1"
    assert spec.request_model_name("scenepond/deepseek-flash") == "deepseek-flash"
    assert spec.request_model_name("deepseek-v4-pro") == "deepseek-v4-pro"


@pytest.mark.parametrize("api_base", [None, "https://proxy.example/v1"])
async def test_scenepond_chat_and_custom_endpoint(api_base: str | None) -> None:
    config = Config.model_validate({
        "providers": {"scenepond": {"apiKey": "sp-test-key", "apiBase": api_base}},
        "agents": {"defaults": {"provider": "scenepond", "model": "deepseek-flash"}},
    })
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert json.loads(request.content)["model"] == "deepseek-flash"
        assert request.headers["Authorization"] == "Bearer sp-test-key"
        return httpx.Response(200, json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-flash",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "OK"},
            }],
        })

    route = resolve_provider_route(config, preset=config.resolve_preset())
    assert route.provider_name == "scenepond"
    assert find_by_name("scenepond") is not None

    provider = make_provider(config)
    assert isinstance(provider, OpenAICompatProvider)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        provider._client = AsyncOpenAI(
            api_key="sp-test-key",
            base_url=provider._effective_base,
            http_client=http,
        )
        result = await provider.chat([{"role": "user", "content": "Hello"}])
        assert result.content == "OK"
    assert str(requests[0].url) == f"{api_base or 'https://open.scenepond.ai/v1'}/chat/completions"


def test_scenepond_model_catalog_discovery() -> None:
    config = Config.model_validate({"providers": {"scenepond": {"apiKey": "sp-test-key"}}})

    def get(url: str, **kwargs: object) -> httpx.Response:
        assert url == "https://open.scenepond.ai/v1/models"
        return httpx.Response(200, json={
            "object": "list",
            "data": [
                {"id": "deepseek-flash", "object": "model"},
                {"id": "deepseek-v4-pro", "object": "model"},
                {"id": "gpt-6.1-sol", "object": "model"},
            ],
        }, request=httpx.Request("GET", url))

    payload = provider_models_payload(config, {"provider": ["scenepond"]}, http_get=get)
    assert payload["status"] == "available"
    assert [item["id"] for item in payload["models"]] == [
        "deepseek-flash",
        "deepseek-v4-pro",
        "gpt-6.1-sol",
    ]
