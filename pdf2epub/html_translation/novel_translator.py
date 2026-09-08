"""Long-context novel translation with deterministic recovery stages."""

import os
import re
import json
import time
import signal
import logging
import tiktoken
from pathlib import Path
from typing import List, Optional, Tuple

from .novel_extractor import NovelUnit
from .glossary_manager import GlossaryManager

logger = logging.getLogger(__name__)

# Maximum input tokens before fail-fast (user should split the chapter)
MAX_CHAPTER_TOKENS = 50_000

# Output token budget per streaming request.
CHUNK_OUTPUT_TOKEN_BUDGET = 20000

IMAGE_RE = re.compile(r'\[Image:\s*[^\]]+\]')
_MARKDOWN_HEADING_RE = re.compile(r'^#+\s+')


class _EmptyNovelTranslationResponse(RuntimeError):
    """The provider completed a translation stream without any text."""


class _NovelGenerationRetriesExhausted(RuntimeError):
    """Retryable translation generation failures exhausted their local budget."""


def _is_http_400_error(exception: Exception) -> bool:
    """Recognize SDK and proxy representations of an HTTP 400 response."""
    status_code = getattr(exception, "status_code", None)
    if status_code is None:
        response = getattr(exception, "response", None)
        status_code = getattr(response, "status_code", None)
    if status_code == 400:
        return True

    return bool(
        re.search(
            r"(?:error\s+code|status(?:\s+code)?|http)\D{0,8}400\b",
            str(exception),
            flags=re.IGNORECASE,
        )
    )


def _is_retryable_novel_generation_error(exception: Exception) -> bool:
    return isinstance(exception, _EmptyNovelTranslationResponse) or _is_http_400_error(exception)

NOVEL_TRANSLATE_PROMPT = (
    "你是一位精通二次元文化的资深轻小说翻译家。"
    "请将日文文本翻译成流畅、优美的中文。\n\n"
    "**核心要求：**\n"
    "1. **信达雅：** 译文需符合中文轻小说阅读习惯，还原原作的沉浸感与文学性。\n"
    "2. **段落对应：** 保持每行翻译对应原文一行，不要合并或拆分段落。\n"
    "3. **保留标记：** [Image: xxx] 等标记原样保留，不要翻译或删除。\n"
    "4. **引号格式：** 对话使用直角引号「」和『』，不要替换为""或其他引号。"
)


# ─── State ───

class NovelState:
    """Persistent state for novel translation (resume support)."""

    def __init__(
        self,
        current_unit_index: int = 0,
        validated_spine_indices: List[int] = None,
        recovery_exemplar_spine_indices: List[int] = None,
        model_recovery_stages: Optional[dict] = None,
        success_origins: Optional[dict] = None,
        legacy_primary_recovery_stages: Optional[dict] = None,
    ):
        self.current_unit_index = current_unit_index
        self.validated_spine_indices = validated_spine_indices or []
        self.recovery_exemplar_spine_indices = (
            recovery_exemplar_spine_indices or []
        )
        self.model_recovery_stages = model_recovery_stages or {}
        self.success_origins = success_origins or {}
        self.legacy_primary_recovery_stages = legacy_primary_recovery_stages or {}

    def save(self, path: Path):
        payload = json.dumps({
            "current_unit_index": self.current_unit_index,
            "validated_spine_indices": self.validated_spine_indices,
            "recovery_exemplar_spine_indices": (
                self.recovery_exemplar_spine_indices
            ),
            "model_recovery_stages": [
                [target, provider, model, stage]
                for (target, provider, model), stage in sorted(
                    self.model_recovery_stages.items()
                )
            ],
            "success_origins": [
                [target, provider, model, stage]
                for target, (provider, model, stage) in sorted(
                    self.success_origins.items()
                )
            ],
            "recovery_state_version": 3,
        }, ensure_ascii=False, indent=2)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        temporary_path.write_text(payload, encoding="utf-8")
        temporary_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> "NovelState":
        data = json.loads(path.read_text(encoding="utf-8"))
        if "primary_recovery_stages" in data:
            legacy_primary_recovery_stages = {
                int(item[0]): int(item[1])
                for item in data.get("primary_recovery_stages", [])
                if isinstance(item, list) and len(item) == 2
            }
        else:
            # One-way migration from the old exemplar-combination state. The
            # old implementation could record unbounded replacement sets; only
            # the highest completed stage remains meaningful.
            legacy_primary_recovery_stages = {}
            for item in data.get("recovery_attempted_states", []):
                if not isinstance(item, list) or len(item) != 2:
                    continue
                target, references = item
                stage = min(2, len(references))
                legacy_primary_recovery_stages[int(target)] = max(
                    stage,
                    legacy_primary_recovery_stages.get(int(target), 0),
                )
        model_recovery_stages = {
            (int(item[0]), item[1], item[2]): int(item[3])
            for item in data.get("model_recovery_stages", [])
            if isinstance(item, list) and len(item) == 4
        }
        for item in data.get("fallback_attempted_states", []):
            if not isinstance(item, list) or len(item) != 3:
                continue
            target, provider, model = item
            model_recovery_stages[(int(target), provider, model)] = 2
        success_origins = {
            int(item[0]): (item[1], item[2], int(item[3]))
            for item in data.get("success_origins", [])
            if isinstance(item, list) and len(item) == 4
        }
        return cls(
            current_unit_index=data.get("current_unit_index", 0),
            validated_spine_indices=data.get("validated_spine_indices", []),
            recovery_exemplar_spine_indices=(
                data.get("recovery_exemplar_spine_indices", [])
                if data.get("recovery_state_version", 0) >= 3
                else []
            ),
            model_recovery_stages=model_recovery_stages,
            success_origins=success_origins,
            legacy_primary_recovery_stages=legacy_primary_recovery_stages,
        )




# ─── Image Repair ───

def strip_spurious_headings(translated_text: str, source_text: str) -> str:
    """Remove markdown heading prefixes (# ## etc.) that don't exist in source.

    Haiku sometimes adds # to the first line or after section breaks.
    If the source line at the same position doesn't start with #, strip it.
    """
    trans_lines = translated_text.splitlines()
    src_lines = source_text.splitlines()

    for i, line in enumerate(trans_lines):
        if _MARKDOWN_HEADING_RE.match(line):
            # Check if source at same position also has #
            src_line = src_lines[i] if i < len(src_lines) else ""
            if not src_line.strip().startswith('#'):
                trans_lines[i] = _MARKDOWN_HEADING_RE.sub('', line)

    return '\n'.join(trans_lines)


def repair_images(source_text: str, translated_text: str) -> str:
    """Ensure image placeholders match source exactly.

    - Remove hallucinated image placeholders (not in source)
    - Re-insert missing image placeholders at original line positions
    """
    source_images = {}
    for i, line in enumerate(source_text.splitlines()):
        m = IMAGE_RE.search(line)
        if m:
            source_images[i] = m.group(0)

    translated_lines = translated_text.splitlines()
    source_filenames = set(source_images.values())

    # Remove hallucinated image placeholders
    for i, line in enumerate(translated_lines):
        m = IMAGE_RE.search(line)
        if m and m.group(0) not in source_filenames:
            translated_lines[i] = IMAGE_RE.sub('', line).strip()

    # Find which images survived
    translated_images = set()
    for line in translated_lines:
        m = IMAGE_RE.search(line)
        if m:
            translated_images.add(m.group(0))

    # Re-insert missing images at original positions
    for line_idx, placeholder in sorted(source_images.items()):
        if placeholder not in translated_images:
            insert_at = min(line_idx, len(translated_lines))
            translated_lines.insert(insert_at, placeholder)

    return '\n'.join(translated_lines)


# ─── Translator ───

class NovelTranslator:
    """Translate light novel chapters with deterministic verification and glossary memory."""

    def __init__(
        self,
        config: dict,
        book_title: str,
        source_language: str = "Japanese",
        target_language: str = "Chinese",
        glossary_manager: Optional[GlossaryManager] = None,
        resume: bool = False,
        output_dir: Optional[Path] = None,
    ):
        self.config = config
        self.book_title = book_title
        self.source_language = source_language
        self.target_language = target_language
        self.glossary_manager = glossary_manager
        self.resume = resume

        self.output_dir = output_dir or Path(f"output/{book_title}")
        self.translated_dir = self.output_dir / "translated_novel"
        self.translated_dir.mkdir(parents=True, exist_ok=True)

        self.state_path = self.output_dir / "novel_state.json"

        # Tokenizer for input length guard
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        # LLM client (lazy init)
        self._llm_client = None
        self._model_configs = None

        # Embedding config for verifier/position alignment (optional)
        novel_config = config.get("novel", {})
        self._embedding_provider = novel_config.get("embedding_provider")
        self._embedding_model = novel_config.get("embedding_model", "gemini-embedding-001")
        self._hallucination_threshold = novel_config.get("hallucination_threshold", 0.75)

        # Cheap model for bilingual stripping (optional)
        strip_model = novel_config.get("strip_model")
        if strip_model:
            self._strip_model_configs = [{
                "provider": strip_model.get("provider"),
                "model": strip_model.get("model"),
            }]
        else:
            self._strip_model_configs = None

    def _get_llm_client(self):
        if self._llm_client is None:
            from ..utils.llm_client import LLMClient
            self._llm_client = LLMClient(self.config)
        return self._llm_client

    def _get_model_configs(self):
        if getattr(self, "_model_configs", None) is None:
            translation_config = getattr(self, "config", {}).get("translation", {})
            self._model_configs = translation_config.get("models", [
                {"provider": "anthropic", "model": "claude-haiku-4-5-20251001"}
            ])
        return self._model_configs

    def _get_body_model_configs(self) -> List[dict]:
        """Return the ordered unique online body-model chain."""
        online = [
            model
            for model in self._get_model_configs()
            if model.get("mode") != "batch"
        ]
        if not online:
            return []

        seen = set()
        models = []
        for model in online:
            identity = (model.get("provider"), model.get("model"))
            if identity in seen:
                continue
            seen.add(identity)
            models.append(model)
        return models

    def _get_anthropic_client(self, provider_name: str = "anthropic"):
        """Get the raw Anthropic client for streaming calls."""
        if not hasattr(self, "_anthropic_clients"):
            self._anthropic_clients = {}
        if provider_name not in self._anthropic_clients:
            from ..utils.network_utils import AnthropicClient
            providers = self.config.get("credentials", {}).get("providers", {})
            anthropic_cfg = providers.get(provider_name, {})
            api_key = anthropic_cfg.get("api_key", "")
            if anthropic_cfg.get("api_key_env"):
                api_key = os.environ.get(anthropic_cfg["api_key_env"], "")
            self._anthropic_clients[provider_name] = AnthropicClient(
                api_key=api_key,
                base_url=anthropic_cfg.get("base_url"),
            )
        return self._anthropic_clients[provider_name]

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def _stream_with_token_cutoff(
        self,
        messages: list,
        system_text: str,
        max_output_tokens: int,
        operation_name: str,
        model_config: dict,
    ) -> str:
        """Stream from Anthropic, stop when output reaches token budget.

        After hitting the budget, continues streaming until the next newline
        to avoid cutting a line in half.
        """
        client = self._get_anthropic_client(model_config["provider"])
        model = model_config["model"]

        # Use cache_control on system prompt and first user message
        # so source text is cached across continuation rounds
        system_with_cache = [
            {"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}},
        ]

        # Add cache_control to first user message and last assistant message
        # so the entire conversation prefix is cached across continuation rounds
        cached_messages = []
        for i, msg in enumerate(messages):
            if i == 0 and msg.get("role") == "user":
                cached_messages.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": msg["content"], "cache_control": {"type": "ephemeral"}},
                    ],
                })
            else:
                cached_messages.append(msg)

        # Mark the last assistant message for caching (if exists)
        for i in range(len(cached_messages) - 1, -1, -1):
            if cached_messages[i].get("role") == "assistant":
                content = cached_messages[i].get("content", "")
                if isinstance(content, str):
                    cached_messages[i] = {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}},
                        ],
                    }
                break

        request_kwargs = {
            "model": model,
            "messages": cached_messages,
            "max_tokens": 64000,
            "stream": True,
            "system": system_with_cache,
        }
        # Opus 4.7+ deprecates temperature; only set for older models.
        if not any(tag in model for tag in ("opus-4-7", "opus-4-8")):
            request_kwargs["temperature"] = 0.1

        import time as _time
        from pdf2epub.utils.network_utils import (
            _write_trace, _detect_streaming_hallucination,
            is_transient_anthropic_error, extract_anthropic_stream_usage,
            usage_status,
        )

        _trace_start = _time.monotonic()
        _trace_error = None
        response_text = ""
        stopped_early = False
        _usage = {}
        _usage_source = "missing"

        max_retries = client.num_retries
        last_error = None

        try:
            for attempt in range(1 + max_retries):
                if attempt > 0:
                    wait = min(2 ** attempt, client.max_backoff_seconds)
                    logger.warning(
                        f"Retry {attempt}/{max_retries} for {operation_name}: "
                        f"waiting {wait}s | {last_error}"
                    )
                    _time.sleep(wait)
                    # Reset state for retry
                    response_text = ""
                    stopped_early = False
                    _usage = {}
                    _usage_source = "missing"

                try:
                    stream = client.client.messages.create(**request_kwargs)

                    budget_hit = False
                    stream_events = []
                    chunk_count = 0

                    for event in stream:
                        if event.type in ("message_start", "message_delta"):
                            stream_events.append(event)
                        elif event.type == "content_block_delta":
                            if hasattr(event.delta, 'text'):
                                chunk = event.delta.text
                                response_text += chunk
                                chunk_count += 1

                                # Hallucination guard: detect repetition loops
                                if chunk_count % 20 == 0:
                                    halt_reason = _detect_streaming_hallucination(response_text)
                                    if halt_reason:
                                        logger.warning(
                                            f"Hallucination detected for {operation_name}: {halt_reason}. "
                                            f"Halting stream at {len(response_text)} chars."
                                        )
                                        last_nl = response_text.rfind('\n')
                                        if last_nl > 0:
                                            response_text = response_text[:last_nl]
                                        stopped_early = True
                                        stream.close()
                                        break

                                if budget_hit:
                                    # We hit the budget — finish the current line
                                    if '\n' in chunk:
                                        last_nl = response_text.rfind('\n')
                                        if last_nl > 0:
                                            response_text = response_text[:last_nl]
                                        stopped_early = True
                                        stream.close()
                                        break
                                elif '\n' in chunk:
                                    # Check token count at line boundaries
                                    current_tokens = self._count_tokens(response_text)
                                    if current_tokens >= max_output_tokens:
                                        budget_hit = True
                                        last_nl = response_text.rfind('\n')
                                        if last_nl > 0:
                                            response_text = response_text[:last_nl]
                                        stopped_early = True
                                        stream.close()
                                        break
                    # Extract cumulative usage from all stream events.
                    _usage, _usage_source = extract_anthropic_stream_usage(stream_events)
                    _status = usage_status(_usage, response_text)
                    if _usage:
                        logger.info(f"Anthropic {operation_name} usage ({_status}): {_usage}")
                    else:
                        logger.warning(f"Anthropic {operation_name} usage unavailable")

                    # Clean: remove empty lines
                    cleaned = '\n'.join(l for l in response_text.splitlines() if l.strip())
                    return cleaned

                except Exception as e:
                    last_error = str(e)
                    if is_transient_anthropic_error(e) and attempt < max_retries:
                        continue  # retry
                    _trace_error = str(e)
                    raise
        finally:
            _write_trace({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "operation": operation_name,
                "provider": model_config["provider"],
                "model": model,
                "duration_ms": int((_time.monotonic() - _trace_start) * 1000),
                "input_tokens": _usage.get("input_tokens", 0),
                "output_tokens": _usage.get("output_tokens", 0),
                "cache_read_tokens": _usage.get("cache_read_input_tokens", 0),
                "cache_write_tokens": _usage.get("cache_creation_input_tokens", 0),
                "usage_source": _usage_source,
                "usage_status": usage_status(_usage, response_text),
                "raw_request": cached_messages,
                "raw_response": response_text,
                "stopped_early": stopped_early,
                "error": _trace_error,
                "partial_response_length": len(response_text) if _trace_error else 0,
            })

    def _generate_with_model_config(
        self,
        messages: list,
        system_text: str,
        model_config: dict,
        operation_name: str,
    ) -> str:
        """Generate one body response through one explicitly selected model."""
        provider_config = (
            getattr(self, "config", {}).get("credentials", {})
            .get("providers", {})
            .get(model_config["provider"], {})
        )
        provider_type = provider_config.get("type")
        if provider_type == "anthropic" or model_config["provider"] == "anthropic":
            return self._stream_with_token_cutoff(
                messages=messages,
                system_text=system_text,
                max_output_tokens=CHUNK_OUTPUT_TOKEN_BUDGET,
                operation_name=operation_name,
                model_config=model_config,
            )

        from ..utils.llm_client import LLMGenerateConfig

        prompt = [
            {"role": "system", "content": system_text},
            *messages,
        ]
        result = self._get_llm_client().generate_content_stream(
            provider=model_config["provider"],
            model=model_config["model"],
            contents=prompt,
            config=LLMGenerateConfig(temperature=0.1, max_tokens=64000),
            operation_name=operation_name,
        )
        return "\n".join(line for line in result.splitlines() if line.strip())

    # ─── Main Loop ───

    def _translation_pair(
        self,
        unit: NovelUnit,
    ) -> Optional[Tuple[str, str]]:
        """Load a structurally complete pair without asserting semantic validity."""
        if not unit.has_content or not unit.text_path:
            return None

        destination = self.translated_dir / unit.text_path.name
        if not destination.exists():
            return None

        from .chunked_translator import compress_repetitive_source

        source = compress_repetitive_source(
            unit.text_path.read_text(encoding="utf-8")
        )
        translated = destination.read_text(encoding="utf-8")
        source_lines = [line for line in source.splitlines() if line.strip()]
        translated_lines = [line for line in translated.splitlines() if line.strip()]
        if not source_lines or len(source_lines) != len(translated_lines):
            return None
        return source, translated

    def invalidate_translation_validation(self, spine_index: int) -> None:
        """Invalidate persisted recovery trust before replacing an output."""
        if not self.state_path.exists():
            return
        state = NovelState.load(self.state_path)
        validated = set(state.validated_spine_indices)
        validated.discard(spine_index)
        was_recovery_exemplar = (
            spine_index in state.recovery_exemplar_spine_indices
        )
        state.validated_spine_indices = sorted(validated)
        state.recovery_exemplar_spine_indices = [
            reference
            for reference in state.recovery_exemplar_spine_indices
            if reference != spine_index
        ]
        state.model_recovery_stages = {
            key: stage
            for key, stage in state.model_recovery_stages.items()
            if key[0] != spine_index
            and not (was_recovery_exemplar and key[0] not in validated)
        }
        state.legacy_primary_recovery_stages.pop(spine_index, None)
        state.success_origins.pop(spine_index, None)
        state.save(self.state_path)

    def mark_translation_validated(self, spine_index: int) -> None:
        """Persist that the current output and its glossary update completed."""
        state = (
            NovelState.load(self.state_path)
            if self.state_path.exists()
            else NovelState()
        )
        validated = set(state.validated_spine_indices)
        validated.add(spine_index)
        state.validated_spine_indices = sorted(validated)
        state.save(self.state_path)

    def _validate_existing_translation(self, unit: NovelUnit) -> bool:
        """Run an existing output through the same verifier as live translation."""
        if not unit.has_content or not unit.text_path:
            return False
        destination = self.translated_dir / unit.text_path.name
        if not destination.exists():
            return False

        from .chunked_translator import compress_repetitive_source
        from .novel_verifier import verify_translation

        source_raw = unit.text_path.read_text(encoding="utf-8")
        source = compress_repetitive_source(source_raw)
        translated = destination.read_text(encoding="utf-8")
        fixed, action = verify_translation(
            source_text=source,
            translated_text=translated,
            llm_client=self._get_llm_client(),
            model_configs=self._get_model_configs(),
            embedding_provider=self._embedding_provider,
            embedding_model=self._embedding_model,
            hallucination_threshold=self._hallucination_threshold,
            strip_model_configs=self._strip_model_configs,
        )
        if action != "complete" or fixed is None:
            return False

        fixed = repair_images(source_raw, fixed)
        source_lines = [line for line in source.splitlines() if line.strip()]
        fixed_lines = [line for line in fixed.splitlines() if line.strip()]
        if len(source_lines) != len(fixed_lines):
            return False

        normalized = "\n".join(fixed_lines)
        if normalized != translated:
            destination.write_text(normalized, encoding="utf-8")
            logger.info(f"Validated and repaired existing {unit.text_path.name}")
        return True

    def _select_recovery_exemplars(
        self,
        units: List[NovelUnit],
        validated_spine_indices: set,
        excluded_spine_indices: set,
        success_origins: Optional[dict] = None,
        limit: int = 2,
    ) -> List[Tuple[NovelUnit, Tuple[str, str]]]:
        """Choose fixed recovery examples, preferring proven hard chapters."""
        success_origins = success_origins or {}
        body_models = self._get_body_model_configs()
        primary_identity = (
            (body_models[0]["provider"], body_models[0]["model"])
            if body_models
            else (None, None)
        )
        fallback_recovered = {
            target
            for target, (provider, model, _stage) in success_origins.items()
            if (provider, model) != primary_identity
        }
        primary_recovered = {
            target
            for target, (provider, model, stage) in success_origins.items()
            if (provider, model) == primary_identity and stage > 0
        }
        candidates = []
        for unit in units:
            if unit.spine_index not in validated_spine_indices:
                continue
            if unit.spine_index in excluded_spine_indices:
                continue
            pair = self._translation_pair(unit)
            if pair is None:
                continue
            source_lines = len([line for line in pair[0].splitlines() if line.strip()])
            candidates.append((
                unit.spine_index in fallback_recovered,
                unit.spine_index in primary_recovered,
                source_lines,
                len(pair[0]),
                unit,
                pair,
            ))

        candidates.sort(key=lambda item: item[:4], reverse=True)
        return [(unit, pair) for *_, unit, pair in candidates[:limit]]

    def _refresh_translation_glossary(
        self,
        unit: NovelUnit,
        model_configs: Optional[List[dict]] = None,
    ):
        if not self.glossary_manager or not unit.text_path:
            return

        from .chunked_translator import compress_repetitive_source

        self.glossary_manager.rollback_chapter(unit.text_path.stem)
        source = compress_repetitive_source(
            unit.text_path.read_text(encoding="utf-8")
        )
        translated = (self.translated_dir / unit.text_path.name).read_text(
            encoding="utf-8"
        )
        glossary_prompt = self.glossary_manager.recall(source)
        system_prompt = NOVEL_TRANSLATE_PROMPT
        if glossary_prompt:
            system_prompt = f"{NOVEL_TRANSLATE_PROMPT}\n\n{glossary_prompt}"
        self.glossary_manager.extract_and_update(
            source,
            translated,
            unit.text_path.stem,
            translation_system_prompt=system_prompt,
            model_configs=model_configs,
        )

    def _recover_failed_with_model_stages(
        self,
        failed_units: List[NovelUnit],
        all_units: List[NovelUnit],
        validated_spine_indices: set,
        model_recovery_stages: dict,
        success_origins: dict,
        references: Optional[List[Tuple[NovelUnit, Tuple[str, str]]]] = None,
        progress_callback=None,
    ) -> dict:
        """Advance each chapter monotonically through provider/example stages."""
        models = self._get_body_model_configs()
        remaining = list(dict.fromkeys(unit.spine_index for unit in failed_units))
        units_by_spine = {unit.spine_index: unit for unit in failed_units}
        failed_spines = set(remaining)
        validated_spine_indices.difference_update(failed_spines)
        if not models:
            return {
                "attempts": 0,
                "recovered": 0,
                "remaining": remaining,
                "reference_spine_indices": [],
                "recovered_by_model": {},
            }

        fixed_references = []
        for reference in references or []:
            if (
                reference[0].spine_index in validated_spine_indices
                and reference[0].spine_index not in failed_spines
                and self._translation_pair(reference[0]) is not None
            ):
                fixed_references.append(reference)
        selected_ids = {unit.spine_index for unit, _ in fixed_references}
        fixed_references.extend(self._select_recovery_exemplars(
            all_units,
            validated_spine_indices,
            failed_spines | selected_ids,
            success_origins=success_origins,
            limit=max(0, 2 - len(fixed_references)),
        ))
        fixed_references = fixed_references[:2]

        def persist_progress():
            if progress_callback is not None:
                progress_callback(
                    [unit.spine_index for unit, _ in fixed_references],
                    model_recovery_stages,
                    success_origins,
                    validated_spine_indices,
                )

        persist_progress()
        attempts = 0
        recovered = 0
        recovered_by_model = {}

        for spine_index in remaining:
            unit = units_by_spine[spine_index]
            recovered_unit = False

            for model_index, model_config in enumerate(models):
                identity = (model_config["provider"], model_config["model"])
                available_stages = [(0, [])]
                if fixed_references:
                    available_stages.append((1, fixed_references[:1]))
                if len(fixed_references) == 2:
                    available_stages.append((2, fixed_references))
                highest_stage = available_stages[-1][0]

                if model_index > 0:
                    previous = models[model_index - 1]
                    previous_key = (
                        spine_index,
                        previous["provider"],
                        previous["model"],
                    )
                    if model_recovery_stages.get(previous_key, -1) < highest_stage:
                        break

                for stage, stage_references in available_stages:
                    state_key = (spine_index, *identity)
                    if model_recovery_stages.get(state_key, -1) >= stage:
                        continue

                    logger.info(
                        "Recovery %s/%s stage %s for %s",
                        identity[0],
                        identity[1],
                        stage,
                        unit.text_path.name,
                    )
                    if self.glossary_manager:
                        self.glossary_manager.rollback_chapter(unit.text_path.stem)

                    attempts += 1
                    destination = self.translated_dir / unit.text_path.name
                    existing_translation = (
                        destination.read_text(encoding="utf-8")
                        if destination.exists()
                        else None
                    )
                    failed = self._translate_chapter(
                        unit,
                        existing_translation=existing_translation,
                        exemplar=(
                            [pair for _, pair in stage_references]
                            if stage_references
                            else None
                        ),
                        model_config=model_config,
                        save_best_effort=False,
                    )
                    # Provider exceptions do not reach this point and therefore
                    # do not advance the persistent stage.
                    model_recovery_stages[state_key] = stage
                    persist_progress()

                    pair = None if failed else self._translation_pair(unit)
                    if pair is None:
                        continue

                    validated_spine_indices.add(spine_index)
                    success_origins[spine_index] = (*identity, stage)
                    recovered += 1
                    recovered_unit = True
                    model_name = f"{identity[0]}/{identity[1]}"
                    recovered_by_model[model_name] = (
                        recovered_by_model.get(model_name, 0) + 1
                    )
                    persist_progress()

                    try:
                        self._refresh_translation_glossary(
                            unit,
                            model_configs=[model_config],
                        )
                    except Exception as exc:
                        logger.warning(
                            "Glossary refresh failed after validated recovery "
                            "for %s: %s",
                            unit.text_path.name,
                            exc,
                        )
                    break

                if recovered_unit:
                    break

                # A provider cannot be left before its highest available stage.
                state_key = (spine_index, *identity)
                if model_recovery_stages.get(state_key, -1) < highest_stage:
                    break

        unresolved = [
            spine_index
            for spine_index in remaining
            if spine_index not in validated_spine_indices
        ]
        return {
            "attempts": attempts,
            "recovered": recovered,
            "remaining": unresolved,
            "reference_spine_indices": [
                unit.spine_index for unit, _ in fixed_references
            ],
            "recovered_by_model": recovered_by_model,
        }

    def translate_all(self, units: List[NovelUnit]) -> dict:
        """Translate the initial pass, then run one monotonic recovery state machine."""
        if self.resume and self.state_path.exists():
            state = NovelState.load(self.state_path)
            logger.info("Resuming from unit %s", state.current_unit_index)
        else:
            state = NovelState()

        start_time = time.time()
        models = self._get_body_model_configs()
        if not models:
            raise ValueError("translate-novel requires at least one online translation model")
        primary_model = models[0]
        primary_identity = (primary_model["provider"], primary_model["model"])

        model_recovery_stages = dict(state.model_recovery_stages)
        for spine_index, stage in state.legacy_primary_recovery_stages.items():
            key = (spine_index, *primary_identity)
            model_recovery_stages[key] = max(
                stage,
                model_recovery_stages.get(key, -1),
            )
            if spine_index in state.validated_spine_indices:
                state.success_origins.setdefault(
                    spine_index,
                    (*primary_identity, stage),
                )
        state.legacy_primary_recovery_stages = {}
        success_origins = dict(state.success_origins)
        validated_spine_indices = set(state.validated_spine_indices)
        failed_units = []
        translated_count = 0
        skipped_count = 0
        hallucinated_count = 0
        recovery_attempts = 0
        recovery_recovered = 0
        recovered_by_model = {}
        active_references = []
        units_by_spine = {unit.spine_index: unit for unit in units}

        def persist_state():
            state.model_recovery_stages = dict(model_recovery_stages)
            state.success_origins = dict(success_origins)
            state.validated_spine_indices = sorted(validated_spine_indices)
            state.save(self.state_path)

        if state.recovery_exemplar_spine_indices:
            for reference_spine in state.recovery_exemplar_spine_indices:
                reference_unit = units_by_spine.get(reference_spine)
                if (
                    reference_unit is None
                    or reference_spine not in validated_spine_indices
                ):
                    continue
                reference_pair = self._translation_pair(reference_unit)
                if reference_pair is not None:
                    active_references.append((reference_unit, reference_pair))

        _prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _sigterm_handler(signum, frame):
            logger.warning("SIGTERM received — saving state")
            persist_state()
            if self.glossary_manager:
                self.glossary_manager.save()
            raise SystemExit(128 + signum)

        def mark_initial_failure(unit):
            nonlocal hallucinated_count
            validated_spine_indices.discard(unit.spine_index)
            success_origins.pop(unit.spine_index, None)
            key = (unit.spine_index, *primary_identity)
            model_recovery_stages[key] = max(
                0,
                model_recovery_stages.get(key, -1),
            )
            if all(
                failed.spine_index != unit.spine_index
                for failed in failed_units
            ):
                failed_units.append(unit)
            hallucinated_count += 1

        def accept_initial_success(unit):
            validated_spine_indices.add(unit.spine_index)
            success_origins[unit.spine_index] = (*primary_identity, 0)
            persist_state()
            try:
                self._refresh_translation_glossary(
                    unit,
                    model_configs=[primary_model],
                )
            except Exception as exc:
                logger.warning(
                    "Glossary refresh failed after validated initial translation "
                    "for %s: %s",
                    unit.text_path.name,
                    exc,
                )

        signal.signal(signal.SIGTERM, _sigterm_handler)
        try:
            initial_pass_complete = (
                self.resume and state.current_unit_index >= len(units)
            )
            if initial_pass_complete:
                skipped_count = len(units)
                for unit in units:
                    if not unit.has_content or not unit.text_path:
                        continue
                    if (
                        unit.spine_index in validated_spine_indices
                        and self._translation_pair(unit) is not None
                    ):
                        continue
                    if any(
                        target == unit.spine_index
                        for target, _provider, _model in model_recovery_stages
                    ):
                        # Recovery itself validates/sanitizes the on-disk
                        # prefix with the selected stage model. Do not spend a
                        # primary-model verifier call before resuming it.
                        mark_initial_failure(unit)
                        continue
                    if self._validate_existing_translation(unit):
                        validated_spine_indices.add(unit.spine_index)
                        success_origins.setdefault(
                            unit.spine_index,
                            (*primary_identity, 0),
                        )
                    else:
                        mark_initial_failure(unit)
                persist_state()
            else:
                for idx, unit in enumerate(units):
                    if not unit.has_content or not unit.text_path:
                        if unit.text_path and unit.text_path.exists():
                            destination = self.translated_dir / unit.text_path.name
                            destination.write_text(
                                unit.text_path.read_text(encoding="utf-8"),
                                encoding="utf-8",
                            )
                        skipped_count += 1
                        state.current_unit_index = max(
                            state.current_unit_index,
                            idx + 1,
                        )
                        persist_state()
                        continue

                    if (
                        unit.spine_index in validated_spine_indices
                        and self._translation_pair(unit) is not None
                    ):
                        skipped_count += 1
                        state.current_unit_index = max(
                            state.current_unit_index,
                            idx + 1,
                        )
                        persist_state()
                        continue

                    already_processed = idx < state.current_unit_index
                    if already_processed and self._validate_existing_translation(unit):
                        validated_spine_indices.add(unit.spine_index)
                        success_origins.setdefault(
                            unit.spine_index,
                            (*primary_identity, 0),
                        )
                        skipped_count += 1
                        continue
                    if already_processed:
                        mark_initial_failure(unit)
                        skipped_count += 1
                        continue

                    logger.info(
                        "Translating [%s/%s]: %s",
                        idx + 1,
                        len(units),
                        unit.text_path.name,
                    )
                    chapter_failed = self._translate_chapter(
                        unit,
                        model_config=primary_model,
                    )
                    translated_count += 1
                    if (
                        chapter_failed
                        or self._translation_pair(unit) is None
                    ):
                        mark_initial_failure(unit)
                    else:
                        accept_initial_success(unit)

                    state.current_unit_index = idx + 1
                    persist_state()

            if failed_units:
                def persist_recovery_progress(
                    reference_spines,
                    recovery_stages,
                    origins,
                    validated_spines,
                ):
                    state.recovery_exemplar_spine_indices = list(reference_spines)
                    # The recovery runner mutates these exact objects. Never
                    # clear/update a callback argument into itself.
                    assert recovery_stages is model_recovery_stages
                    assert origins is success_origins
                    assert validated_spines is validated_spine_indices
                    persist_state()

                result = self._recover_failed_with_model_stages(
                    failed_units,
                    units,
                    validated_spine_indices,
                    model_recovery_stages,
                    success_origins,
                    references=active_references or None,
                    progress_callback=persist_recovery_progress,
                )
                recovery_attempts = result["attempts"]
                recovery_recovered = result["recovered"]
                recovered_by_model = result["recovered_by_model"]
                remaining = set(result["remaining"])
                failed_units = [
                    unit
                    for unit in failed_units
                    if unit.spine_index in remaining
                ]

            persist_state()

        except BaseException:
            logger.warning("Interrupted — saving state")
            persist_state()
            if self.glossary_manager:
                self.glossary_manager.save()
            raise
        finally:
            signal.signal(signal.SIGTERM, _prev_sigterm)

        elapsed = time.time() - start_time
        logger.info(
            "Translation complete: %s translated, %s skipped, %s unresolved in %.1fs",
            translated_count,
            skipped_count,
            len(failed_units),
            elapsed,
        )
        return {
            "translated": translated_count,
            "skipped": skipped_count,
            "hallucinated": hallucinated_count,
            "recovery_attempts": recovery_attempts,
            "recovery_recovered": recovery_recovered,
            "recovered_by_model": recovered_by_model,
            "unresolved": len(failed_units),
            "elapsed": elapsed,
        }

    def _translate_chapter(
        self,
        unit: NovelUnit,
        existing_translation: Optional[str] = None,
        exemplar: Optional[
            Tuple[str, str] | List[Tuple[str, str]]
        ] = None,
        model_config: Optional[dict] = None,
        save_best_effort: bool = True,
    ) -> bool:
        """Translate and validate one chapter body.

        Returns True if the chapter hallucinated (exhausted retries), False if OK.
        """
        source_text_raw = unit.text_path.read_text(encoding="utf-8")

        # Degeneration guard: truncate repetitive kana sequences in source
        from .chunked_translator import compress_repetitive_source
        source_text = compress_repetitive_source(source_text_raw)

        # Input length guard
        tokens = self._count_tokens(source_text)
        if tokens > MAX_CHAPTER_TOKENS:
            raise ValueError(
                f"Chapter {unit.file_name} is {tokens} tokens — too long. "
                f"Please split the chapter before translating."
            )

        # Step 1: Recall glossary
        glossary_prompt = ""
        if self.glossary_manager:
            glossary_prompt = self.glossary_manager.recall(source_text)

        # Step 2: Translate
        translated, exhausted = self._run_translation(
            unit,
            source_text,
            glossary_prompt,
            existing_translation=existing_translation,
            exemplar=exemplar,
            model_config=model_config,
        )

        # Step 3: Repair images (using raw source for correct placeholders)
        translated = repair_images(source_text_raw, translated)

        dest = self.translated_dir / unit.text_path.name
        src_lines = len([l for l in source_text.splitlines() if l.strip()])
        tl_lines = len([l for l in translated.splitlines() if l.strip()])
        logger.info(f"  Lines: {src_lines} → {tl_lines} (diff={tl_lines - src_lines:+d})")

        # A resume repair must never replace the recoverable prefix with another
        # structurally incomplete attempt.
        if existing_translation is not None and tl_lines != src_lines:
            existing_lines = len([
                line
                for line in existing_translation.splitlines()
                if line.strip()
            ])
            if tl_lines > existing_lines:
                temporary_path = dest.with_suffix(dest.suffix + ".tmp")
                temporary_path.write_text(translated, encoding="utf-8")
                temporary_path.replace(dest)
                logger.info(
                    "  Preserved longer verified continuation prefix for %s: %s -> %s lines",
                    unit.file_name,
                    existing_lines,
                    tl_lines,
                )
            else:
                logger.warning(
                    "  Continuation did not extend verified prefix for %s: %s -> %s lines",
                    unit.file_name,
                    existing_lines,
                    tl_lines,
                )
            logger.warning(
                f"  Continuation repair remains incomplete for {unit.file_name}: "
                f"{tl_lines}/{src_lines} lines; preserving existing translation"
            )
            return True

        # Save the body before any best-effort glossary work performed by the
        # caller. A valid body must never be lost behind a glossary failure.
        if existing_translation is None and (save_best_effort or not exhausted):
            dest.write_text(translated, encoding="utf-8")

        if existing_translation is not None:
            dest.write_text(translated, encoding="utf-8")

        return exhausted

    def _run_translation(
        self,
        unit: NovelUnit,
        source_text: str,
        glossary_prompt: str,
        existing_translation: Optional[str] = None,
        exemplar: Optional[
            Tuple[str, str] | List[Tuple[str, str]]
        ] = None,
        model_config: Optional[dict] = None,
    ) -> tuple:
        """Run translation with deterministic verification.

        Returns ``(translated_text, failed)``. Provider 400/empty responses get
        one clean retry inside this stage; semantic failure advances only in the
        outer persisted recovery state machine.
        """
        from .novel_verifier import verify_translation

        if model_config is None:
            body_models = self._get_body_model_configs()
            if not body_models:
                raise ValueError("translate-novel requires an online translation model")
            model_config = body_models[0]

        # Build system prompt with glossary
        system_prompt = NOVEL_TRANSLATE_PROMPT
        if glossary_prompt:
            system_prompt = f"{NOVEL_TRANSLATE_PROMPT}\n\n{glossary_prompt}"

        # Stateful conversation history for cache-friendly continuations
        conversation_history = []
        prev_translated_lines = 0
        last_cont_output_lines = 0
        max_continuations = 10
        generation_error_retries = 1
        best_verified_prefix = ""

        def initial_history():
            history = []
            if exemplar is not None:
                exemplars = exemplar if isinstance(exemplar, list) else [exemplar]
                for exemplar_source, exemplar_translation in exemplars:
                    history.extend([
                        {"role": "user", "content": f"请翻译：\n{exemplar_source}"},
                        {"role": "assistant", "content": exemplar_translation},
                    ])
            history.append({"role": "user", "content": f"请翻译：\n{source_text}"})
            return history

        def reset_history_to_verified_prefix(prefix):
            nonlocal conversation_history, prev_translated_lines, last_cont_output_lines
            conversation_history = initial_history()
            if prefix:
                conversation_history.append({"role": "assistant", "content": prefix})
            prev_translated_lines = len(
                [line for line in (prefix or "").splitlines() if line.strip()]
            )
            last_cont_output_lines = 0

        def append_continuation(prefix, continuation):
            """Join a continuation, repairing only its newly split tail."""
            prefix_lines = [
                line for line in (prefix or "").splitlines() if line.strip()
            ]
            continuation_lines = [
                line for line in (continuation or "").splitlines() if line.strip()
            ]
            source_lines = [
                line for line in source_text.splitlines() if line.strip()
            ]
            remaining_source = source_lines[len(prefix_lines):]
            excess = len(continuation_lines) - len(remaining_source)
            if self._embedding_provider and 0 < excess <= 4:
                from .embedding_utils import repair_split_lines_embedding

                repaired = repair_split_lines_embedding(
                    remaining_source,
                    continuation_lines,
                    self._get_llm_client(),
                    embedding_provider=self._embedding_provider,
                    embedding_model=self._embedding_model,
                    confidence_threshold=self._hallucination_threshold,
                )
                if repaired is not None:
                    logger.info(
                        "  Repaired %s split line(s) in new continuation tail",
                        excess,
                    )
                    continuation_lines = repaired

            return "\n".join(prefix_lines + continuation_lines)

        def generate_fn(prefix=None):
            nonlocal conversation_history, prev_translated_lines, last_cont_output_lines

            history_before = list(conversation_history)
            prev_lines_before = prev_translated_lines
            last_cont_lines_before = last_cont_output_lines

            try:
                result = generate_once(prefix)
            except Exception:
                # A failed request must not leave its user turn (or an empty
                # assistant turn) in the cacheable conversation prefix.
                conversation_history = history_before
                prev_translated_lines = prev_lines_before
                last_cont_output_lines = last_cont_lines_before
                raise

            return result

        def generate_once(prefix=None):
            nonlocal conversation_history, prev_translated_lines, last_cont_output_lines

            if prefix is None:
                conversation_history = initial_history()
                prev_translated_lines = 0
                op_name = f"Novel translate {unit.file_name}"
            else:
                prefix_lines = [l for l in prefix.splitlines() if l.strip()]
                current_translated_lines = len(prefix_lines)
                last_line = prefix_lines[-1] if prefix_lines else ""

                conversation_history.append({
                    "role": "user",
                    "content": f"继续翻译，只输出中文译文。上一行译文：\n{last_line}",
                })
                op_name = f"Novel continue {unit.file_name} from line {current_translated_lines}"

            result = self._generate_with_model_config(
                messages=conversation_history,
                system_text=system_prompt,
                model_config=model_config,
                operation_name=op_name,
            )
            result = strip_spurious_headings(result, source_text)

            if not result.strip():
                raise _EmptyNovelTranslationResponse(
                    "translation model returned an empty response"
                )

            conversation_history.append({"role": "assistant", "content": result})
            last_cont_output_lines = len([l for l in result.splitlines() if l.strip()])
            if prefix is not None:
                prev_translated_lines = len([l for l in prefix.splitlines() if l.strip()])
            else:
                prev_translated_lines = 0

            return result

        def generate_with_retries(prefix=None):
            for error_attempt in range(generation_error_retries + 1):
                try:
                    return generate_fn(prefix)
                except Exception as exc:
                    if not _is_retryable_novel_generation_error(exc):
                        raise
                    if error_attempt >= generation_error_retries:
                        raise _NovelGenerationRetriesExhausted(
                            "translation generation retries exhausted"
                        ) from exc

                    category = (
                        "empty response"
                        if isinstance(exc, _EmptyNovelTranslationResponse)
                        else "HTTP 400"
                    )
                    logger.warning(
                        f"  Retrying translation generation after {category} "
                        f"({error_attempt + 1}/{generation_error_retries})"
                    )

        # Keep model-specific recovery self-contained. A fallback body must not
        # silently call the primary model during verification.
        verify_model_configs = [model_config]

        # One recovery stage: generate → verify → continue/complete.
        translated = None
        if existing_translation is not None:
            translated = existing_translation.strip()
            fixed_existing, existing_action = verify_translation(
                source_text=source_text,
                translated_text=translated,
                llm_client=self._get_llm_client(),
                model_configs=verify_model_configs,
                is_first_chunk=True,
                embedding_provider=self._embedding_provider,
                embedding_model=self._embedding_model,
                hallucination_threshold=self._hallucination_threshold,
                strip_model_configs=self._strip_model_configs,
            )
            if existing_action == "complete":
                return fixed_existing or "", False
            if existing_action == "continue" and fixed_existing:
                translated = fixed_existing
                best_verified_prefix = fixed_existing
                reset_history_to_verified_prefix(translated)
                verified_prefix_lines = prev_translated_lines
                try:
                    continuation = generate_with_retries(prefix=translated)
                except _NovelGenerationRetriesExhausted:
                    logger.warning(
                        "  Translation generation retries exhausted; preserving verified prefix"
                    )
                    return translated, True
                if continuation:
                    translated = append_continuation(translated, continuation)
                logger.info(
                    f"  Resumed verified translation: {verified_prefix_lines} + "
                    f"{last_cont_output_lines} lines"
                )
            else:
                logger.warning(
                    "  Existing translation has no valid prefix; retrying from clean context"
                )
                translated = None
                conversation_history = []

        if translated is None:
            try:
                translated = generate_with_retries(prefix=None)
            except _NovelGenerationRetriesExhausted:
                logger.warning(
                    "  Translation generation retries exhausted before producing a prefix"
                )
                return "", True
            init_lines = len([line for line in translated.splitlines() if line.strip()])
            logger.info(f"  Initial translation: {init_lines} lines")

        for cont_round in range(max_continuations + 1):
            fixed_text, action = verify_translation(
                source_text=source_text,
                translated_text=translated,
                llm_client=self._get_llm_client(),
                model_configs=verify_model_configs,
                is_first_chunk=(cont_round == 0),
                embedding_provider=self._embedding_provider,
                embedding_model=self._embedding_model,
                hallucination_threshold=self._hallucination_threshold,
                strip_model_configs=self._strip_model_configs,
            )

            if action == "complete":
                src_n = len([line for line in source_text.splitlines() if line.strip()])
                tl_n = len([line for line in fixed_text.splitlines() if line.strip()])
                logger.info(
                    f"  Lines: {src_n} source → {tl_n} translated "
                    f"(diff={tl_n - src_n:+d})"
                )
                return fixed_text, False

            if action == "continue":
                raw_translated = translated
                translated = fixed_text
                best_verified_prefix = fixed_text or ""
                if (fixed_text or "").strip() != (raw_translated or "").strip():
                    logger.info(
                        "  Verifier removed invalid output; rebuilding continuation history"
                    )
                    reset_history_to_verified_prefix(translated)
                prefix_lines = len([line for line in translated.splitlines() if line.strip()])
                try:
                    continuation = generate_with_retries(prefix=translated)
                except _NovelGenerationRetriesExhausted:
                    logger.warning(
                        "  Translation generation retries exhausted; preserving verified prefix"
                    )
                    return translated or "", True
                continuation_lines = len(
                    [line for line in continuation.splitlines() if line.strip()]
                )
                if continuation:
                    translated = append_continuation(translated, continuation)
                total_lines = len([line for line in translated.splitlines() if line.strip()])
                logger.info(
                    f"  Continuation {cont_round + 1}: "
                    f"+{continuation_lines} lines → {total_lines} total "
                    f"(was {prefix_lines})"
                )
                continue

            logger.warning("  Verifier rejected this recovery stage")
            if existing_translation is not None:
                return best_verified_prefix, True
            return fixed_text or translated or "", True

        tl_n = len([l for l in (translated or "").splitlines() if l.strip()])
        logger.warning(
            f"  Exhausted {max_continuations} continuations ({tl_n} lines)"
        )
        return best_verified_prefix or translated or "", True
