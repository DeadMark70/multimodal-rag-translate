"""Validated structured output for the local OpenAI-compatible adapter."""

import json
import re
from typing import Any, TypeVar

from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from core.llm_response import final_answer_text
from core.runtime_config import StructuredOutputMode, get_runtime_provider_config

T = TypeVar("T", bound=BaseModel)


def is_local_llm(llm: Any) -> bool:
    return isinstance(llm, ChatOpenAI)


async def invoke_pydantic_structured(
    llm: Any, schema_cls: type[T], messages, *, mode: StructuredOutputMode | None = None
) -> tuple[T, Any]:
    local = is_local_llm(llm)
    mode = mode or (
        get_runtime_provider_config().structured_mode if local else "json_schema"
    )
    if mode in ("auto", "json_schema"):
        try:
            adapter = llm.with_structured_output(
                schema_cls, method="json_schema", include_raw=True
            )
            result = (
                await adapter.ainvoke(messages)
                if hasattr(adapter, "ainvoke")
                else adapter.invoke(messages)
            )
            parsed = result.get("parsed") if isinstance(result, dict) else result
            if parsed is None:
                raise ValueError("StructuredOutputInvalid")
            return schema_cls.model_validate(parsed), result.get("raw") if isinstance(
                result, dict
            ) else result
        except Exception:
            if not local:
                raise
    adapter = (
        llm
        if mode == "prompt_only"
        else llm.bind(response_format={"type": "json_object"})
    )
    instruction = {
        "role": "user",
        "content": "Return only JSON matching this schema: "
        + json.dumps(schema_cls.model_json_schema()),
    }
    raw = await adapter.ainvoke([*messages, instruction])
    text = final_answer_text(raw)
    block = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    candidate = block.group(1) if block else text
    start = candidate.index("{")
    data, _ = json.JSONDecoder().raw_decode(candidate[start:])
    return schema_cls.model_validate(data), raw
