import base64
import functools
import hashlib
import html
import ipaddress
import mimetypes
import re
import reprlib
import socket
import struct
import tempfile
import time
import unicodedata
from collections.abc import Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import orjson
import referencing
import regex
from curl_cffi import CurlFollow, CurlHttpVersion, requests
from jsonschema import SchemaError, ValidationError, validators
from jsonschema.validators import validator_for
from loguru import logger
from pydantic import BaseModel
from pydantic.alias_generators import to_camel

from app.models import (
    AppContentItem,
    AppMessage,
    AppMessageRole,
    AppToolCall,
    AppToolCallFunction,
    ChatCompletionMessage,
    ChatCompletionNamedToolChoice,
    ImageGeneration,
    StructuredOutputRequirement,
    ToolChoiceFunction,
    ToolChoiceTypes,
)
from app.utils import g_config

MAX_REMOTE_FETCH_BYTES = 20 * 1024 * 1024

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None

TOOL_WRAP_HINT = (
    "\n\nSYSTEM: TOOL CALLING PROTOCOL (MANDATORY)\n"
    "Either emit the tool-call block alone, or answer in natural language with no protocol tags. Never both.\n\n"
    "1. Names MUST match the schemas exactly; every required parameter MUST be present with its declared JSON type.\n"
    "2. Each value MUST stand alone between two fences of 3 backticks with no language tag; if it contains a backtick run, both fences MUST be longer.\n"
    "3. Every opening tag MUST be closed in reverse order of opening. A fence closes only itself, never a tag. An unclosed tag voids the call.\n"
    "4. Emit the block and nothing else. No preamble or commentary.\n\n"
    "REQUIRED SYNTAX, reproduce literally:\n"
    "[ToolCalls]\n"
    "[Call:tool_name]\n"
    "[CallParameter:parameter_name]\n"
    "```\n"
    "value\n"
    "```\n"
    "[/CallParameter]\n"
    "[/Call]\n"
    "[/ToolCalls]\n\n"
    "END TOOL CALLING PROTOCOL"
)
STRUCTURED_JSON_WRAP_HINT = (
    "\n\nSYSTEM: STRUCTURED JSON PROTOCOL (MANDATORY)\n"
    "1. Return exactly one fenced block holding one strict JSON document. No prose, no second block.\n"
    "2. Open with ```json and close with a fence of the same length; if the JSON contains a backtick run, both fences MUST be longer.\n"
    "3. NEVER truncate the document or omit the closing fence.\n\n"
    "REQUIRED SYNTAX:\n"
    "```json\n"
    '{"field":"value"}\n'
    "```\n\n"
    "END STRUCTURED JSON PROTOCOL"
)
# Appended to the protocol above when the client supplied a schema; JSON mode sends the
# protocol alone, because valid JSON of any shape satisfies it.
SCHEMA_ADHERENCE_PROMPT = (
    "The JSON document MUST validate against the JSON Schema below. "
    "Emit every required field with its declared type."
)
STRICT_SCHEMA_ADHERENCE_PROMPT = (
    "Strict schema adherence is required: the JSON must conform exactly to the schema."
)
TOOL_INTERFACE_PROMPT = (
    "SYSTEM INTERFACE: Call an available tool whenever the request requires one, with arguments that "
    "validate against its JSON Schema. Never invent an undeclared tool or parameter."
)
TOOL_DESCRIPTION_PROMPT = "Tool `{name}`: {description}"
TOOL_ARGUMENTS_SCHEMA_PROMPT = "Parameters JSON Schema:"
TOOL_EMPTY_ARGUMENTS_SCHEMA_PROMPT = "Parameters JSON Schema: {} (takes no parameters)"
TOOL_CHOICE_NONE_PROMPT = (
    "TOOL CHOICE = none: You MUST NOT call a tool or emit any protocol tag this turn. "
    "Answer in natural language."
)
TOOL_CHOICE_REQUIRED_PROMPT = (
    "TOOL CHOICE = required: You MUST call at least one tool this turn; "
    "a natural-language answer alone is invalid."
)
TOOL_CHOICE_NAMED_PROMPT = (
    "TOOL CHOICE = `{target_name}`: You MUST call `{target_name}` this turn and no other tool."
)
IMAGE_GENERATION_PROMPT = "\n\n".join(
    (
        "IMAGE PROTOCOL: Every image request MUST be answered with a generated image attachment.",
        "A new request MUST produce a new image; an edit MUST return the edited image.",
        "NEVER substitute text for the image: no explanation, apology, progress note, or placeholder.",
    )
)
IMAGE_GENERATION_FORCED_PROMPT = (
    "IMAGE REQUIRED: You MUST return at least one generated image; a text-only reply is a failure."
)
TOOL_BLOCK_RE = re.compile(
    r"\\?\[ToolCalls\\?](.*?)\\?\[\\?/ToolCalls\\?]",
    re.DOTALL | re.IGNORECASE,
)
TOOL_CALL_RE = re.compile(
    r"\\?\[Call\\?:(?P<name>[^]]+)\\?](?P<body>.*?)\\?\[\\?/Call\\?]",
    re.DOTALL | re.IGNORECASE,
)
RESPONSE_BLOCK_RE = re.compile(
    r"\\?\[ToolResults\\?](.*?)\\?\[\\?/ToolResults\\?]",
    re.DOTALL | re.IGNORECASE,
)
RESPONSE_ITEM_RE = re.compile(
    r"\\?\[Result\\?:(?P<name>[^]]+)\\?](?P<body>.*?)\\?\[\\?/Result\\?]",
    re.DOTALL | re.IGNORECASE,
)
TAGGED_ARG_RE = re.compile(
    r"\\?\[CallParameter\\?:(?P<name>[^]]+)\\?](?P<body>.*?)\\?\[\\?/CallParameter\\?]",
    re.DOTALL | re.IGNORECASE,
)
TAGGED_RESULT_RE = re.compile(
    r"\\?\[ToolResult\\?](.*?)\\?\[\\?/ToolResult\\?]",
    re.DOTALL | re.IGNORECASE,
)
CONTROL_TOKEN_RE = re.compile(r"\\?<\\?\|im\\?_(?:start|end)\\?\|\\?>", re.IGNORECASE)
CHATML_START_RE = re.compile(r"\\?<\\?\|im\\?_start\\?\|\\?>(\w+)\n?", re.IGNORECASE)
CHATML_END_RE = re.compile(r"\\?<\\?\|im\\?_end\\?\|\\?>", re.IGNORECASE)
COMMONMARK_UNESCAPE_RE = re.compile(r"\\([!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~])")
CODE_FENCE_RE = re.compile(r"(?P<fence>`{3,}).*?(?:(?P=fence)|\Z)", re.DOTALL)
PARAM_FENCE_RE = re.compile(r"^(?P<fence>`{3,})(?P<tag>[A-Za-z0-9_+-]*)[ \t]*(?:\r?\n)?")
MIME_SUBTYPE_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]")
TOOL_HINT_STRIPPED = TOOL_WRAP_HINT.strip()
SYSTEM_HINTS = (TOOL_WRAP_HINT, STRUCTURED_JSON_WRAP_HINT)


def _hint_anchors(hint: str) -> tuple[str, str]:
    """Return a hint's first and last non-empty lines, used to locate echoed copies."""
    lines = [line.strip() for line in hint.split("\n") if line.strip()]
    return lines[0], lines[-1]


HINT_START_ANCHORS: list[str] = []
HINT_END_ANCHORS: list[str] = []
HINT_FULL_RES: list[re.Pattern[str]] = []
HINT_START_RES: list[re.Pattern[str]] = []
HINT_END_RES: list[re.Pattern[str]] = []

for _hint in SYSTEM_HINTS:
    _start, _end = _hint_anchors(_hint)
    _start_esc, _end_esc = re.escape(_start), re.escape(_end)
    HINT_START_ANCHORS.append(_start)
    HINT_END_ANCHORS.append(_end)
    HINT_FULL_RES.append(
        re.compile(rf"\n?{_start_esc}:?.*?{_end_esc}\n?", re.DOTALL | re.IGNORECASE)
    )
    HINT_START_RES.append(re.compile(rf"\n?{_start_esc}:?\s*", re.IGNORECASE))
    HINT_END_RES.append(re.compile(rf"\s*{_end_esc}\n?", re.IGNORECASE))

_START_PATTERNS = {
    "TOOL": r"\\?\[ToolCalls\\?]",
    "ORPHAN": r"\\?\[Call\\?:[^]]+\\?]",
    "RESP": r"\\?\[ToolResults\\?]",
    "ARG": r"\\?\[CallParameter\\?:[^]]+\\?]",
    "RESULT": r"\\?\[ToolResult\\?]",
    "ITEM": r"\\?\[Result\\?:[^]]+\\?]",
    "TAG": r"\\?<\\?\|im\\?_start\\?\|\\?>",
}

_PROTOCOL_ENDS = r"\\?\[\\?/(?:ToolCalls|Call|ToolResults|CallParameter|ToolResult|Result)\\?]"
_TAG_END = r"\\?<\\?\|im\\?_end\\?\|\\?>"

_starts = "|".join(re.escape(anchor) for anchor in HINT_START_ANCHORS)
_START_PATTERNS["HINT"] = rf"\n?(?:{_starts}):?\s*"

_master_parts = [f"(?P<{name}_START>{pattern})" for name, pattern in _START_PATTERNS.items()]
_master_parts.extend((f"(?P<PROTOCOL_EXIT>{_PROTOCOL_ENDS})", f"(?P<TAG_EXIT>{_TAG_END})"))
_ends = "|".join(re.escape(anchor) for anchor in HINT_END_ANCHORS)
_master_parts.append(f"(?P<HINT_EXIT>(?:{_ends})\n?)")

STREAM_MASTER_RE = re.compile("|".join(_master_parts), re.IGNORECASE)

# Partial markers held back until the next chunk completes them.
_PARTIAL_PROTOCOL = r"\\|\\?\[[^]]*|\\?<\\?\|?i?m?\\?_?(?:s?t?a?r?t?|e?n?d?)\\?\|?\\?>?"

# Hint anchors are prose, so a chunk boundary inside one leaks the header.
# The line-start requirement spares ordinary words sharing a prefix.
_partial_anchors = sorted(
    {
        anchor[:length]
        for anchor in (*HINT_START_ANCHORS, *HINT_END_ANCHORS)
        for length in range(1, len(anchor))
    },
    key=len,
    reverse=True,
)
_partial_anchor_alt = "|".join(re.escape(prefix) for prefix in _partial_anchors)
STREAM_TAIL_RE = re.compile(
    rf"(?:{_PARTIAL_PROTOCOL}|(?:^|\n)(?:{_partial_anchor_alt}))$", re.IGNORECASE
)
# Flush discards what it matches, so it may only drop genuine protocol fragments.
STREAM_FLUSH_TAIL_RE = re.compile(rf"(?:{_PARTIAL_PROTOCOL})$", re.IGNORECASE)


def add_tag(role: AppMessageRole, content: str, unclose: bool = False) -> str:
    """Surround content with ChatML role tags."""
    return f"<|im_start|>{role}\n{content}" + ("" if unclose else "\n<|im_end|>")


def normalize_llm_text(s: str) -> str:
    """
    Safely normalize LLM-generated text for both display and hashing.
    Includes: HTML unescaping, NFC normalization, and line ending standardization.
    """
    s = html.unescape(s)
    s = unicodedata.normalize("NFC", s)
    return s.replace("\r\n", "\n").replace("\r", "\n")


def unescape_text(s: str) -> str:
    """Remove CommonMark backslash escapes from LLM-generated text.

    Fenced code is left alone: nothing is escaped inside it, so a backslash there belongs to the
    code, such as `\\.` in a regex or `\\"` in JSON. An unclosed fence runs to the end.
    """
    parts: list[str] = []
    pos = 0
    for fenced in CODE_FENCE_RE.finditer(s):
        parts.append(COMMONMARK_UNESCAPE_RE.sub(r"\1", s[pos : fenced.start()]))
        parts.append(fenced.group())
        pos = fenced.end()
    parts.append(COMMONMARK_UNESCAPE_RE.sub(r"\1", s[pos:]))
    return "".join(parts)


def strip_markdown_fence(s: str) -> str:
    """
    Remove one outer Markdown code fence layer for protected LLM payloads.

    The fence length is detected from the opening fence so tool parameters and
    structured JSON can safely contain shorter backtick sequences inside.
    Any optional language tag on the opening fence is stripped cleanly.
    """
    s = s.strip()
    match = PARAM_FENCE_RE.match(s)
    if not match:
        return s

    fence = match.group("fence")
    if len(s) < len(fence) * 2 or not s.endswith(fence):
        return s

    lines = s.splitlines()
    if len(lines) >= 3 and lines[-1].strip() == fence:
        return "\n".join(lines[1:-1])

    return s[len(match.group(0)) : -len(fence)].strip()


def _parse_tool_argument_value(raw_value: str, validator: Any) -> JsonValue:
    """A tagged tool argument as JSON when it parses, else as text.

    The text is kept when only it fits the parameter's schema, which `validator` checks: a ZIP
    code `10001` declared as a string stays a string.
    """
    value = strip_markdown_fence(raw_value)
    try:
        parsed = orjson.loads(value)
    except orjson.JSONDecodeError:
        return value
    if (
        validator is not None
        and not isinstance(parsed, str)
        and _accepts(validator, value)
        and _accepts(validator, parsed) is False
    ):
        return value
    return parsed


def estimate_tokens(text: str | None) -> int:
    return len(text) // 3 if text else 0


class StructuredOutputValidationError(ValueError):
    """Raised when model output cannot satisfy a requested JSON Schema."""


class ToolCallValidationError(ValueError):
    """Raised when the model calls a tool the request does not offer, or breaks a strict one's
    parameter schema."""


class SchemaEvaluationTimeoutError(ValueError):
    """Raised when a client-provided schema exhausts its regex evaluation budget."""


# One cumulative budget for every regex keyword in a response, so it is sized for total workload,
# not for a single pattern: a large conforming payload is ordinary, not pathological.
SCHEMA_REGEX_BUDGET_SECONDS: float = g_config.server.schema_validation_budget_seconds
_schema_regex_deadline: ContextVar[float | None] = ContextVar("schema_regex_deadline", default=None)
# The schema is client input. jsonschema's default registry fetches a remote `$ref` over the
# network, which would let any caller make this server request an arbitrary URL. An empty
# registry resolves only in-document references and the bundled metaschemas; a remote one is
# then just an unusable schema.
_SCHEMA_REGISTRY: referencing.Registry = referencing.Registry()


def _bounded_regex_search(pattern: str, value: str) -> bool:
    """Search with the remaining request-scoped regex budget."""
    deadline = _schema_regex_deadline.get()
    remaining = SCHEMA_REGEX_BUDGET_SECONDS if deadline is None else deadline - time.monotonic()
    if remaining <= 0:
        raise SchemaEvaluationTimeoutError("JSON Schema regex evaluation exceeded its time limit")
    try:
        return regex.search(pattern, value, timeout=remaining) is not None
    except TimeoutError as exc:
        raise SchemaEvaluationTimeoutError(
            "JSON Schema regex evaluation exceeded its time limit"
        ) from exc


def _validate_bounded_pattern(validator, pattern, instance, schema):
    if validator.is_type(instance, "string") and not _bounded_regex_search(pattern, instance):
        yield ValidationError(f"{instance!r} does not match {pattern!r}")


def _validate_bounded_pattern_properties(validator, pattern_properties, instance, schema):
    if not validator.is_type(instance, "object"):
        return
    for pattern, subschema in pattern_properties.items():
        for key, value in instance.items():
            if _bounded_regex_search(pattern, key):
                yield from validator.descend(
                    value,
                    subschema,
                    path=key,
                    schema_path=pattern,
                )


def _validate_bounded_additional_properties(validator, additional, instance, schema):
    if not validator.is_type(instance, "object"):
        return

    properties = schema.get("properties", {})
    patterns = tuple(schema.get("patternProperties", {}))
    extras = {
        key
        for key in instance
        if key not in properties
        and not any(_bounded_regex_search(pattern, key) for pattern in patterns)
    }
    if validator.is_type(additional, "object"):
        for extra in extras:
            yield from validator.descend(instance[extra], additional, path=extra)
    elif not additional and extras:
        joined = ", ".join(repr(each) for each in sorted(extras, key=str))
        yield ValidationError(f"Additional properties are not allowed ({joined} unexpected)")


@functools.cache
def _bounded(validator_class: type[Any]) -> type[Any]:
    """A validator class whose regex keywords run against the request's time budget."""
    return validators.extend(
        validator_class,
        {
            "pattern": _validate_bounded_pattern,
            "patternProperties": _validate_bounded_pattern_properties,
            "additionalProperties": _validate_bounded_additional_properties,
        },
    )


def _bounded_validator_for(schema: dict[str, Any]):
    """Return a dialect-appropriate validator with timeout-bounded regex keywords."""
    return _bounded(validator_for(schema))(schema, registry=_SCHEMA_REGISTRY)


# Not being able to evaluate a schema is this wrapper failing to check, not the model failing to
# comply, so the two functions below log it and never report a violation: under `strict` that
# would 502 a conforming reply.
def _schema_validator(schema: dict[str, Any], subject: str) -> Any:
    """A validator for a client's schema; None, logged, when it is not valid JSON Schema."""
    try:
        validator = _bounded_validator_for(schema)
        validator.check_schema(schema)
    except Exception as exc:
        logger.warning(f"{subject} left unverified, schema is not usable: {exc}")
        return None
    return validator


def _schema_violation(validator: Any, instance: Any, subject: str) -> str | None:
    """How `instance` fails the validator's schema; None when it conforms or cannot be checked."""
    try:
        validator.validate(instance)
    except ValidationError as exc:
        return exc.message
    except SchemaEvaluationTimeoutError as exc:
        logger.warning(f"{subject} left unverified, schema evaluation timed out: {exc}")
    except Exception as exc:
        # `check_schema` does not resolve `$ref`s, so unresolvable references surface only here.
        logger.warning(f"{subject} left unverified, schema is not usable: {exc}")
    return None


def _accepts(validator: Any, value: Any) -> bool | None:
    """Whether the validator's schema accepts `value`; None when that cannot be evaluated."""
    try:
        return validator.is_valid(value)
    except Exception:
        return None


def validate_json_schema(schema: dict[str, Any]) -> None:
    """Raise ValueError when a client-provided JSON Schema is not valid."""
    try:
        validator_cls = validator_for(schema)
        validator_cls.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Invalid JSON Schema: {exc.message}") from exc


_JSON_SCHEMA_TYPE_NAMES = frozenset(
    {"string", "number", "integer", "boolean", "array", "object", "null"}
)
_NESTED_SCHEMA_KEYS = frozenset(
    {"items", "additionalProperties", "not", "if", "then", "else", "contains", "propertyNames"}
)
_SCHEMA_LIST_KEYS = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})
_SCHEMA_MAP_KEYS = frozenset({"properties", "$defs", "definitions", "patternProperties"})
# OpenAPI-only annotations with no JSON Schema equivalent.
_OPENAPI_ONLY_KEYS = frozenset({"propertyOrdering", "example"})


def normalize_openapi_schema(schema: Any) -> Any:
    """Translate Gemini's OpenAPI 3.0 Schema subset into equivalent JSON Schema.

    `generationConfig.responseSchema` and a function declaration's `parameters` spell their types
    in uppercase (`STRING`, `OBJECT`) and mark optional values with OpenAPI's `nullable` flag.
    Neither is valid JSON Schema, so the schema has to be translated before it can be checked or
    used to validate a reply. `responseJsonSchema` and `parametersJsonSchema` are already JSON
    Schema and do not go through here.
    """
    if isinstance(schema, list):
        return [normalize_openapi_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    result: dict[str, Any] = {}
    for key, value in schema.items():
        if "_" in key:  # a proto field name, such as `max_items`; see `_GeminiModel`
            key = to_camel(key)
        if key in _OPENAPI_ONLY_KEYS:
            continue
        if key == "type" and isinstance(value, str) and value.lower() in _JSON_SCHEMA_TYPE_NAMES:
            result[key] = value.lower()
        elif key in _SCHEMA_MAP_KEYS and isinstance(value, dict):
            result[key] = {name: normalize_openapi_schema(sub) for name, sub in value.items()}
        elif key in _SCHEMA_LIST_KEYS and isinstance(value, list):
            result[key] = [normalize_openapi_schema(sub) for sub in value]
        elif key in _NESTED_SCHEMA_KEYS:
            result[key] = normalize_openapi_schema(value)
        else:
            result[key] = value

    if result.pop("nullable", None) is True:
        declared = result.get("type")
        if isinstance(declared, str):
            result["type"] = [declared, "null"]
        elif isinstance(declared, list) and "null" not in declared:
            result["type"] = [*declared, "null"]
    return result


def decode_base64_data(value: str | bytes) -> bytes:
    """Decode raw or data-URL Base64 strictly, ignoring transport whitespace.

    Both the standard and URL-safe alphabets are accepted, since clients that build a payload
    with `base64.urlsafe_b64encode` send `-` and `_`. Validation stays on either way: a decode
    that silently discarded stray characters would hand Gemini a corrupt file - which is also
    why a non-ASCII character is an error rather than something to strip, since dropping it
    could turn a corrupt payload into one that decodes cleanly to the wrong bytes.
    """
    if isinstance(value, str):
        try:
            raw = value.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("Base64 payload contains non-ASCII characters") from exc
    else:
        raw = value
    if raw.startswith(b"data:"):
        metadata, separator, raw = raw.partition(b",")
        if not separator or b";base64" not in metadata.lower():
            raise ValueError("Data URL must contain a Base64 payload")

    payload = b"".join(raw.split())
    for altchars in (None, b"-_"):
        try:
            return base64.b64decode(payload, altchars=altchars, validate=True)
        except ValueError:
            continue
    raise ValueError("Invalid Base64 payload")


def guess_extension_for_mime(mime_type: str | None) -> str:
    """Best-effort filename extension for a MIME type, never empty.

    `mimetypes` only knows registered types, so unregistered but widely sent ones (`audio/mp3`,
    `application/x-*`) fall back to the subtype. That subtype is client-controlled and ends up in
    a `NamedTemporaryFile` suffix, so it is scrubbed of anything that could escape the directory.
    """
    if not mime_type:
        return ".bin"

    mime_type = mime_type.split(";")[0].strip()
    if suffix := mimetypes.guess_extension(mime_type):
        return suffix

    _, _, subtype = mime_type.partition("/")
    subtype = MIME_SUBTYPE_UNSAFE_RE.sub("", subtype).lstrip(".")
    return f".{subtype}" if subtype else ".bin"


async def save_file_to_tempfile(
    file_in_base64: str | bytes, file_name: str = "", tempdir: Path | None = None
) -> Path:
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=Path(file_name).suffix if file_name else ".bin", dir=tempdir
    ) as tmp:
        tmp.write(decode_base64_data(file_in_base64))
        return Path(tmp.name)


def reject_unsafe_url(url: str) -> None:
    """Reject remote URLs that could target internal/private networks (SSRF guard).

    Allows only http/https. When `gemini.allow_private_url_fetch` is false (default),
    any resolved address that is loopback, RFC1918-private, link-local, reserved,
    multicast or unspecified is refused. DNS-rebinding TOCTOU between resolve and
    fetch is a known residual; the opt-out knob exists for localhost-served images.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r} (only http/https allowed)")

    host = parsed.hostname
    if not host:
        raise ValueError("URL must include a hostname")

    if g_config.gemini.allow_private_url_fetch:
        return

    try:
        addrinfos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise ValueError(f"Could not resolve host {host!r}: {e}") from e

    for addrinfo in addrinfos:
        ip = ipaddress.ip_address(addrinfo[4][0])
        # `is_global` covers private, loopback, link-local, reserved, unspecified,
        # documentation and shared-address ranges. Multicast is the exception:
        # ipaddress reports it as global even though it is not a valid fetch target.
        if not ip.is_global or ip.is_multicast:
            raise ValueError(
                f"Refusing to fetch private/reserved address {ip} for host {host!r} "
                "(set gemini.allow_private_url_fetch=true to override)"
            )


async def save_url_to_tempfile(url: str, tempdir: Path | None = None) -> Path:
    """Download content from a URL and save to a temporary file."""
    if url.startswith("data:"):
        metadata_part = url.split(",")[0]
        mime_type = metadata_part.split(":")[1].split(";")[0]
        data = decode_base64_data(url)
        suffix = guess_extension_for_mime(mime_type)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=tempdir) as tmp:
            tmp.write(data)
            return Path(tmp.name)

    reject_unsafe_url(url)
    url_suffix = Path(urlparse(url).path).suffix or ".bin"
    downloaded = 0
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=url_suffix, dir=tempdir) as tmp:
            temp_path = Path(tmp.name)

            def receive_chunk(chunk: bytes) -> None:
                nonlocal downloaded
                downloaded += len(chunk)
                if downloaded > MAX_REMOTE_FETCH_BYTES:
                    raise ValueError(f"Remote fetch exceeded {MAX_REMOTE_FETCH_BYTES} bytes: {url}")
                tmp.write(chunk)

            async with requests.AsyncSession(
                impersonate="chrome",
                allow_redirects=CurlFollow.SAFE,
                http_version=CurlHttpVersion.NONE,
                timeout=g_config.gemini.url_fetch_timeout,
            ) as client:
                resp = await client.get(url, content_callback=receive_chunk)
                resp.raise_for_status()
                content_type = resp.headers.get("content-type")

            suffix = (
                mimetypes.guess_extension(content_type.split(";")[0].strip())
                if content_type
                else None
            )
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise

    assert temp_path is not None
    if suffix and suffix != temp_path.suffix:
        final_path = temp_path.with_suffix(suffix)
        temp_path.rename(final_path)
        return final_path
    return temp_path


def strip_tagged_blocks(text: str) -> str:
    """
    Remove ChatML role blocks (<|im_start|>role...<|im_end|>).
    Role 'tool' blocks are removed entirely; others have markers stripped but content preserved.
    """
    result = []
    idx = 0
    while idx < len(text):
        match_start = CHATML_START_RE.search(text, idx)
        if not match_start:
            result.append(text[idx:])
            break

        result.append(text[idx : match_start.start()])
        role = match_start.group(1).lower()
        content_start = match_start.end()

        match_end = CHATML_END_RE.search(text, content_start)
        if not match_end:
            if role != "tool":
                result.append(text[content_start:])
            break

        if role != "tool":
            result.append(text[content_start : match_end.start()])
        idx = match_end.end()

    return "".join(result)


def strip_system_hints(text: str) -> str:
    """Undo markdown escaping, then remove echoed hints, ChatML tags (tool-role blocks with
    their content) and every tool-call and tool-result block."""
    cleaned = unescape_text(text)
    for hint in SYSTEM_HINTS:
        cleaned = cleaned.replace(hint, "").replace(hint.strip(), "")

    for pattern in (*HINT_FULL_RES, *HINT_START_RES, *HINT_END_RES):
        cleaned = pattern.sub("", cleaned)

    cleaned = strip_tagged_blocks(cleaned)
    cleaned = CONTROL_TOKEN_RE.sub("", cleaned)
    cleaned = TOOL_BLOCK_RE.sub("", cleaned)
    cleaned = TOOL_CALL_RE.sub("", cleaned)
    cleaned = RESPONSE_BLOCK_RE.sub("", cleaned)
    cleaned = RESPONSE_ITEM_RE.sub("", cleaned)
    cleaned = TAGGED_ARG_RE.sub("", cleaned)
    return TAGGED_RESULT_RE.sub("", cleaned)


def extract_tool_calls(text: str, tools: Sequence[Any]) -> tuple[str, list[AppToolCall]]:
    """The tool calls in a reply, and the reply with every protocol block and hint removed.

    `tools` are the tools the model may call, in either API's layout. A call to another one, or
    whose arguments fail a `strict` tool's schema, raises `ToolCallValidationError`; a non-strict
    tool's violation is only logged. Tagged arguments keep their JSON types unless only their text
    fits the parameter's schema. A call's id is derived from its content, so the same reply always
    yields the same ids.
    """
    offered = {fn.name: fn for fn in (getattr(tool, "function", tool) for tool in tools)}
    tool_calls: list[AppToolCall] = []
    for match in TOOL_CALL_RE.finditer(text):
        name = unescape_text(match.group(1).strip())
        raw_args = unescape_text(match.group(2))

        if (fn := offered.get(name)) is None:
            raise ToolCallValidationError(
                f"The model called {name!r}, which the request does not offer"
            )
        # Leftovers mean the call was cut short: drop it rather than emit partial arguments.
        if residue := TAGGED_ARG_RE.sub("", raw_args).strip():
            logger.warning(
                f"Dropping malformed tool call '{name}'. Unparsed content: {reprlib.repr(residue)}"
            )
            continue

        subject = f"Arguments of tool call {name!r}"
        validator = _schema_validator(fn.parameters, subject) if fn.parameters else None
        properties = (fn.parameters or {}).get("properties")
        if not isinstance(properties, dict):
            properties = {}
        args_dict = {}
        for arg_name, arg_value in TAGGED_ARG_RE.findall(raw_args):
            arg_name = arg_name.strip()
            param = properties.get(arg_name)
            # Evolved from the root, so a `$ref` in the parameter still resolves.
            param_validator = (
                validator.evolve(schema=param) if validator and param is not None else None
            )
            args_dict[arg_name] = _parse_tool_argument_value(arg_value, param_validator)
        if validator and (violation := _schema_violation(validator, args_dict, subject)):
            if fn.strict:
                raise ToolCallValidationError(
                    f"The arguments of the model's call to {name!r} fail its strict schema: "
                    f"{violation}"
                )
            logger.warning(f"The arguments of tool call {name!r} fail its schema: {violation}")

        arguments = orjson.dumps(args_dict).decode("utf-8")
        seed = f"{name}:{arguments}:{len(tool_calls)}".encode()
        tool_calls.append(
            AppToolCall(
                id=f"call_{hashlib.sha256(seed).hexdigest()[:24]}",
                type="function",
                function=AppToolCallFunction(name=name, arguments=arguments),
            )
        )

    return strip_system_hints(text), tool_calls


def text_from_message(message: AppMessage) -> str:
    """The text of a message followed by the arguments of its tool calls."""
    base_text = ""
    if isinstance(message.content, str):
        base_text = message.content
    elif isinstance(message.content, list):
        base_text = "\n".join(item.text or "" for item in message.content if item.type == "text")

    if message.tool_calls:
        tool_arg_text = "".join(call.function.arguments or "" for call in message.tool_calls)
        base_text = f"{base_text}\n{tool_arg_text}" if base_text else tool_arg_text

    return base_text


def extract_image_dimensions(data: bytes) -> tuple[int | None, int | None]:
    """Return image dimensions (width, height) if PNG or JPEG headers are present."""
    if len(data) >= 24 and data.startswith(b"\x89PNG\r\n\x1a\n"):
        try:
            width, height = struct.unpack(">II", data[16:24])
            return int(width), int(height)
        except struct.error:
            return None, None

    if len(data) >= 4 and data[:2] == b"\xff\xd8":
        idx = 2
        length = len(data)
        sof_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
        while idx < length:
            if data[idx] != 0xFF:
                idx += 1
                continue
            while idx < length and data[idx] == 0xFF:
                idx += 1
            if idx >= length:
                break
            marker = data[idx]
            idx += 1
            if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            if idx + 1 >= length:
                break
            segment_length = (data[idx] << 8) + data[idx + 1]
            idx += 2
            if segment_length < 2:
                break
            if marker in sof_markers:
                if idx + 4 < length:
                    height = (data[idx + 1] << 8) + data[idx + 2]
                    width = (data[idx + 3] << 8) + data[idx + 4]
                    return int(width), int(height)
                break
            idx += segment_length - 2
    return None, None


def dump_model(model: BaseModel) -> dict[str, Any]:
    """Serialize a Pydantic model into a JSON-compatible dict with None values excluded."""
    return model.model_dump(mode="json", exclude_none=True)


def calculate_usage(
    messages: list[AppMessage],
    assistant_text: str | None,
    tool_calls: list[AppToolCall] | None,
    thoughts: str | None = None,
) -> tuple[int, int, int, int]:
    """Calculate prompt, completion, total and reasoning tokens consistently."""
    prompt_tokens = sum(estimate_tokens(text_from_message(msg)) for msg in messages)
    reply = AppMessage(role="assistant", content=assistant_text, tool_calls=tool_calls)
    completion_tokens = estimate_tokens(text_from_message(reply))
    reasoning_tokens = estimate_tokens(thoughts)
    total_completion_tokens = completion_tokens + reasoning_tokens

    return (
        prompt_tokens,
        total_completion_tokens,
        prompt_tokens + total_completion_tokens,
        reasoning_tokens,
    )


def normalize_app_message_role(role_name: str) -> AppMessageRole:
    """Map an API role to an internal one; a role this server does not know becomes system."""
    roles: dict[str, AppMessageRole] = {
        "developer": "system",
        "function": "tool",
        "user": "user",
        "assistant": "assistant",
        "tool": "tool",
        "system": "system",
    }
    return roles.get(role_name, "system")


def convert_to_app_messages(messages: list[ChatCompletionMessage]) -> list[AppMessage]:
    app_messages: list[AppMessage] = []
    for msg in messages:
        app_content: str | list[AppContentItem] | None = None
        if isinstance(msg.content, str):
            app_content = msg.content
        elif isinstance(msg.content, list):
            app_content = []
            for item in msg.content:
                if item.type == "text":
                    app_content.append(AppContentItem(type="text", text=item.text))
                elif item.type == "image_url":
                    media_dict = getattr(item, "image_url", None)
                    url = media_dict.get("url") if media_dict else None
                    app_content.append(AppContentItem(type="image_url", url=url))
                elif item.type == "file":
                    file_dict = getattr(item, "file", None)
                    filename = file_dict.get("filename") if file_dict else None
                    file_data = file_dict.get("file_data") if file_dict else None
                    app_content.append(
                        AppContentItem(type="file", filename=filename, file_data=file_data)
                    )
                elif item.type == "input_audio":
                    audio_dict = getattr(item, "input_audio", None)
                    audio_data = audio_dict.get("data") if audio_dict else None
                    app_content.append(
                        AppContentItem(
                            type="input_audio",
                            file_data=audio_data,
                            raw_data=audio_dict,
                        )
                    )
                elif item.type in ("refusal", "reasoning"):
                    text_val = getattr(item, "text", None) or getattr(item, item.type, None)
                    app_content.append(AppContentItem(type=item.type, text=text_val))

        tool_calls = None
        if msg.tool_calls:
            tool_calls = [
                AppToolCall(
                    id=tc.id,
                    type="function",
                    function=AppToolCallFunction(
                        name=tc.function.name,
                        arguments=tc.function.arguments,
                    ),
                )
                for tc in msg.tool_calls
            ]

        role = normalize_app_message_role(msg.role)

        app_messages.append(
            AppMessage(
                role=role,
                content=app_content,
                tool_calls=tool_calls,
                tool_call_id=msg.tool_call_id,
                name=msg.name,
            )
        )
    return app_messages


def canonicalize_structured_output(
    visible_output: str, structured_requirement: StructuredOutputRequirement
) -> str | None:
    """Parse raw or fenced structured JSON and return its canonical JSON representation.

    `None` means the model failed the format, never that this wrapper could not run the check:
    a schema that cannot be evaluated still yields the canonical payload, so only the model's
    own failures can be enforced against it.
    """
    candidate = strip_markdown_fence(visible_output)
    try:
        structured_payload = orjson.loads(candidate)
    except orjson.JSONDecodeError:
        logger.warning(
            f"Failed to decode JSON for structured response (schema={structured_requirement.schema_name})."
        )
        return None

    # An empty schema is JSON mode: parsing was the whole requirement.
    name = structured_requirement.schema_name
    subject = f"Structured response ({name!r})"
    if (
        structured_requirement.schema
        and (validator := _schema_validator(structured_requirement.schema, subject))
        and (violation := _schema_violation(validator, structured_payload, subject))
    ):
        logger.warning(f"Structured response failed schema validation (schema={name}): {violation}")
        return None

    canonical_output = orjson.dumps(structured_payload).decode("utf-8")
    logger.debug(f"Structured response fulfilled (schema={name}).")
    return canonical_output


def process_llm_output(
    thoughts: str | None,
    raw_text: str,
    structured_requirement: StructuredOutputRequirement | None,
    tools: Sequence[Any] = (),
    tool_choice: object = None,
) -> tuple[str, str, list[AppToolCall]]:
    """A finished reply as (thoughts, text, tool calls), both texts normalized.

    The text has the protocol blocks removed and, under a response format, is the canonical JSON
    the reply held. Raises `StructuredOutputValidationError` when a strict format is not met, and
    `ToolCallValidationError` for a call `tools` and `tool_choice` do not allow.
    """
    # One regex budget for the whole reply, shared by every tool call and the response format.
    deadline_token = _schema_regex_deadline.set(time.monotonic() + SCHEMA_REGEX_BUDGET_SECONDS)
    try:
        thoughts = normalize_llm_text(thoughts or "").strip()
        visible_output, tool_calls = extract_tool_calls(
            normalize_llm_text(raw_text), () if tool_choice == "none" else tools
        )
        if tool_calls:
            logger.debug(f"Detected {len(tool_calls)} tool call(s) in model output.")

        visible_output = visible_output.strip()

        if structured_requirement and visible_output:
            canonical_output = canonicalize_structured_output(
                visible_output, structured_requirement
            )
            if canonical_output is not None:
                visible_output = canonical_output
            elif tool_calls:
                # The format constrains the final answer, not a turn that asks for a tool.
                logger.debug(
                    "Skipping structured-output enforcement for a turn that returned tool call(s)."
                )
            elif structured_requirement.strict:
                raise StructuredOutputValidationError(
                    f"Model output did not satisfy JSON Schema {structured_requirement.schema_name!r}"
                )
            else:
                logger.warning(
                    f"Returning unstructured text for best-effort response format "
                    f"{structured_requirement.schema_name!r}."
                )
    finally:
        _schema_regex_deadline.reset(deadline_token)

    return thoughts, visible_output, tool_calls


def extract_named_tool_choice(tool_choice: object) -> str | None:
    """Name of the function a tool choice forces, in either API's layout; None if it names none."""
    if isinstance(tool_choice, ChatCompletionNamedToolChoice):
        return tool_choice.function.name
    if isinstance(tool_choice, ToolChoiceFunction):
        return tool_choice.name
    return None


def build_tool_prompt(
    tools: Sequence[Any],
    tool_choice: (
        Literal["none", "auto", "required"]
        | ChatCompletionNamedToolChoice
        | ToolChoiceFunction
        | ToolChoiceTypes
        | None
    ),
) -> str:
    """Generate a system prompt describing available tools and the PascalCase protocol."""
    if not tools:
        return ""

    lines: list[str] = [TOOL_INTERFACE_PROMPT]

    for tool in tools:
        fn = getattr(tool, "function", tool)  # nested in Chat Completions, flat in Responses
        description = fn.description or "No description provided."
        lines.append(TOOL_DESCRIPTION_PROMPT.format(name=fn.name, description=description))
        if fn.parameters:
            schema_text = orjson.dumps(fn.parameters, option=orjson.OPT_SORT_KEYS).decode("utf-8")
            lines.extend((TOOL_ARGUMENTS_SCHEMA_PROMPT, schema_text))
        else:
            lines.append(TOOL_EMPTY_ARGUMENTS_SCHEMA_PROMPT)

    if tool_choice == "none":
        lines.append(TOOL_CHOICE_NONE_PROMPT)
    elif tool_choice == "required":
        lines.append(TOOL_CHOICE_REQUIRED_PROMPT)
    elif (target_name := extract_named_tool_choice(tool_choice)) is not None:
        lines.append(TOOL_CHOICE_NAMED_PROMPT.format(target_name=target_name))

    lines.append(TOOL_WRAP_HINT)

    return "\n".join(lines)


def build_image_generation_instruction(
    tools: list[ImageGeneration] | None,
    tool_choice: ToolChoiceTypes | None,
) -> str | None:
    """Construct explicit guidance so Gemini emits images when requested."""
    if tool_choice is not None:
        return f"{IMAGE_GENERATION_PROMPT}\n\n{IMAGE_GENERATION_FORCED_PROMPT}"
    return IMAGE_GENERATION_PROMPT if tools else None


def append_tool_hint_to_last_user_message(messages: list[AppMessage]) -> None:
    """Ensure the last user message carries the tool wrap hint."""
    for msg in reversed(messages):
        if msg.role != "user" or msg.content is None:
            continue

        if isinstance(msg.content, str):
            if TOOL_HINT_STRIPPED not in msg.content:
                msg.content = f"{msg.content}\n{TOOL_WRAP_HINT}"
            return

        if isinstance(msg.content, list):
            for part in reversed(msg.content):
                if part.type != "text":
                    continue
                text_value = part.text or ""
                if TOOL_HINT_STRIPPED in text_value:
                    return
                part.text = f"{text_value}\n{TOOL_WRAP_HINT}"
                return

            msg.content.append(AppContentItem(type="text", text=TOOL_HINT_STRIPPED))
            return
