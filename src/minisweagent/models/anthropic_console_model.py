"""Claude Console workspace authentication via Anthropic's official SDK."""

from litellm import AnthropicConfig, ModelResponse
from litellm.utils import get_optional_params

from minisweagent.models.litellm_model import LitellmModel, LitellmModelConfig

CONSOLE_BASE_URL = "https://api.anthropic.com"
DEFAULT_CONSOLE_PROFILE = "mini-swe-agent"


class AnthropicConsoleModelConfig(LitellmModelConfig):
    anthropic_profile: str = DEFAULT_CONSOLE_PROFILE
    """Named profile created by `ant auth login`."""


class AnthropicConsoleModel(LitellmModel):
    def __init__(self, **kwargs):
        try:
            import anthropic
        except ImportError as e:
            raise ValueError(
                'Install Claude Console support with pip install "mini-swe-agent[anthropic-console]"'
            ) from e

        super().__init__(config_class=AnthropicConsoleModelConfig, **kwargs)
        try:
            self._client = anthropic.Anthropic(
                profile=self.config.anthropic_profile,
                base_url=CONSOLE_BASE_URL,
                http_client=anthropic.DefaultHttpxClient(follow_redirects=False),
                max_retries=1,
            )
        except anthropic.CredentialsError as e:
            profile = self.config.anthropic_profile
            command = (
                "mini-extra login anthropic-enterprise"
                if profile == DEFAULT_CONSOLE_PROFILE
                else f"ant auth login --profile {profile}"
            )
            raise ValueError(f"{e}\nSign in with `{command}`.") from e
        self.abort_exceptions = [
            *self.abort_exceptions,
            anthropic.AuthenticationError,
            anthropic.BadRequestError,
            anthropic.CredentialsError,
            anthropic.NotFoundError,
            ValueError,
            anthropic.PermissionDeniedError,
            anthropic.UnprocessableEntityError,
        ]

    def _query(self, messages: list[dict], **kwargs) -> ModelResponse:
        import anthropic

        model = self.config.model_name.removeprefix("anthropic/")
        options = self.config.model_kwargs | kwargs
        timeout = options.pop("timeout", 300.0)
        drop_params = options.pop("drop_params", False)
        if options.get("stream"):
            raise ValueError("The Claude Console model does not support streaming.")
        params = get_optional_params(
            model=model, custom_llm_provider="anthropic", tools=self._tools(), drop_params=drop_params, **options
        )
        headers: dict[str, str] = dict(params.pop("extra_headers", None) or {})
        json_mode = params.pop("json_mode", None)
        transform = AnthropicConfig()
        body = transform.transform_request(
            model, messages, params, {"api_base": CONSOLE_BASE_URL, "drop_params": drop_params}, headers
        )
        # The SDK owns credential loading, refresh, and transport; LiteLLM only translates the wire format.
        reply = self._client.post(
            "/v1/messages",
            cast_to=anthropic.APIResponse[dict],
            body=body,
            options={"timeout": timeout, "headers": headers},
        ).http_response
        return transform.transform_parsed_response(reply.json(), reply, ModelResponse(), json_mode=json_mode)
