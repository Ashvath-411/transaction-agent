from __future__ import annotations

import json
import os
from typing import Any, AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr
from sarvamai import AsyncSarvamAI


def _schema_to_dict(schema: types.Schema | dict[str, Any]) -> dict[str, Any]:
    schema_dict = (
        schema.model_dump(exclude_none=True)
        if isinstance(schema, types.Schema)
        else dict(schema)
    )

    enum_values = schema_dict.get("enum")
    if isinstance(enum_values, (list, tuple)):
        schema_dict["enum"] = [value for value in enum_values if value is not None]

    if "type" in schema_dict and schema_dict["type"] is not None:
        schema_type = schema_dict["type"]
        schema_dict["type"] = (
            schema_type.value
            if isinstance(schema_type, types.Type)
            else str(schema_type)
        ).lower()

    if "items" in schema_dict:
        items = schema_dict["items"]
        schema_dict["items"] = (
            _schema_to_dict(items)
            if isinstance(items, (types.Schema, dict))
            else items
        )

    if "properties" in schema_dict:
        schema_dict["properties"] = {
            key: _schema_to_dict(value)
            if isinstance(value, (types.Schema, dict))
            else value
            for key, value in schema_dict["properties"].items()
        }

    return schema_dict


def _function_declaration_to_tool(function_declaration: types.FunctionDeclaration) -> dict[str, Any]:
    assert function_declaration.name

    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {},
    }
    if function_declaration.parameters and function_declaration.parameters.properties:
        parameters = {
            "type": "object",
            "properties": {
                key: _schema_to_dict(value)
                for key, value in function_declaration.parameters.properties.items()
            },
        }
    elif function_declaration.parameters_json_schema:
        parameters = function_declaration.parameters_json_schema

    required_fields = (
        getattr(function_declaration.parameters, "required", None)
        if function_declaration.parameters
        else None
    )
    if required_fields:
        parameters["required"] = required_fields

    return {
        "type": "function",
        "function": {
            "name": function_declaration.name,
            "description": function_declaration.description or "",
            "parameters": parameters,
        },
    }


def _text_from_parts(parts: list[types.Part]) -> str:
    return "\n".join(part.text for part in parts if part.text)


def _messages_from_contents(contents: list[types.Content]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []

    for content in contents or []:
        parts = content.parts or []
        function_responses = [part.function_response for part in parts if part.function_response]
        if function_responses:
            text = _text_from_parts(parts)
            if text:
                messages.append({"role": "user", "content": text})
            for function_response in function_responses:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": function_response.id or function_response.name or "tool_call",
                        "content": json.dumps(function_response.response or {}, default=str),
                    }
                )
            continue

        function_calls = [part.function_call for part in parts if part.function_call]
        if function_calls:
            assistant: dict[str, Any] = {"role": "assistant"}
            text = _text_from_parts(parts)
            if text:
                assistant["content"] = text
            assistant["tool_calls"] = [
                {
                    "id": function_call.id or f"call_{index}",
                    "type": "function",
                    "function": {
                        "name": function_call.name or "",
                        "arguments": json.dumps(function_call.args or {}, default=str),
                    },
                }
                for index, function_call in enumerate(function_calls)
            ]
            messages.append(assistant)
            continue

        text = _text_from_parts(parts)
        if text:
            role = "assistant" if content.role == "model" else "user"
            messages.append({"role": role, "content": text})

    return messages


def _tools_from_request(llm_request: LlmRequest) -> list[dict[str, Any]] | None:
    if (
        not llm_request.config
        or not llm_request.config.tools
        or not llm_request.config.tools[0].function_declarations
    ):
        return None
    return [
        _function_declaration_to_tool(function_declaration)
        for function_declaration in llm_request.config.tools[0].function_declarations
    ]


class SarvamLlm(BaseLlm):
    """Minimal ADK BaseLlm adapter for Sarvam Chat Completions."""

    model: str = "sarvam-105b"
    reasoning_effort: str = "low"
    tool_choice: str = "auto"

    _client: AsyncSarvamAI | None = PrivateAttr(default=None)

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"sarvam-.*"]

    @property
    def client(self) -> AsyncSarvamAI:
        if self._client is None:
            self._client = AsyncSarvamAI(
                api_subscription_key=os.getenv("SARVAM_API_KEY")
            )
        return self._client

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        if stream:
            yield LlmResponse(
                error_code="SARVAM_STREAM_UNSUPPORTED",
                error_message="Sarvam streaming is not supported by this adapter.",
                model_version=self.model,
            )
            return

        self._maybe_append_user_content(llm_request)

        messages = _messages_from_contents(llm_request.contents)
        system_instruction = getattr(llm_request.config, "system_instruction", None)
        if system_instruction:
            messages.insert(0, {"role": "system", "content": system_instruction})

        tools = _tools_from_request(llm_request)
        kwargs: dict[str, Any] = {
            "messages": messages,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = self.tool_choice

        try:
            response = await self.client.chat.completions(**kwargs)
        except Exception as error:
            yield LlmResponse(
                error_code="SARVAM_API_ERROR",
                error_message=f"{error.__class__.__name__}: {error}",
                model_version=self.model,
            )
            return

        yield self._response_to_llm_response(response)

    def _response_to_llm_response(self, response) -> LlmResponse:
        if not getattr(response, "choices", None):
            return LlmResponse(
                error_code="SARVAM_EMPTY_RESPONSE",
                error_message="Sarvam returned no choices.",
                model_version=getattr(response, "model", self.model),
            )

        message = response.choices[0].message
        parts: list[types.Part] = []

        if getattr(message, "content", None):
            parts.append(types.Part.from_text(text=message.content))

        for tool_call in getattr(message, "tool_calls", None) or []:
            if getattr(tool_call, "type", None) != "function":
                continue
            try:
                args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError as error:
                return LlmResponse(
                    error_code="SARVAM_TOOL_ARGS_PARSE_ERROR",
                    error_message=f"Invalid native tool-call arguments: {error}",
                    model_version=getattr(response, "model", self.model),
                )
            if not isinstance(args, dict):
                return LlmResponse(
                    error_code="SARVAM_TOOL_ARGS_PARSE_ERROR",
                    error_message="Native tool-call arguments were not a JSON object.",
                    model_version=getattr(response, "model", self.model),
                )

            part = types.Part.from_function_call(
                name=tool_call.function.name,
                args=args,
            )
            part.function_call.id = tool_call.id
            parts.append(part)

        usage = getattr(response, "usage", None)
        usage_metadata = None
        if usage is not None:
            usage_metadata = types.GenerateContentResponseUsageMetadata(
                prompt_token_count=getattr(usage, "prompt_tokens", 0) or 0,
                candidates_token_count=getattr(usage, "completion_tokens", 0) or 0,
                total_token_count=getattr(usage, "total_tokens", 0) or 0,
            )

        return LlmResponse(
            content=types.Content(role="model", parts=parts),
            model_version=getattr(response, "model", self.model),
            usage_metadata=usage_metadata,
        )
