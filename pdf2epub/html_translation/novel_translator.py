"""Long-context novel translation with deterministic recovery stages."""

import re
import time
import signal
import logging
import tiktoken
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Tuple

from .novel_extractor import NovelUnit
from .glossary_manager import GlossaryManager
from .novel_source import compress_repetitive_source
from .novel_state import NovelState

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


class _NovelProviderQuotaExhausted(RuntimeError):
    """One configured body provider cannot serve more work in this run."""


@dataclass(frozen=True)
class TranslationOutcome:
    """Verified result of one chapter-stage attempt."""

    text: str
    status: Literal["complete", "verified_partial", "rejected"]

    @property
    def failed(self) -> bool:
        return self.status != "complete"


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
    from ..utils.llm_client import SafetyBlockError

    # Preserve safety errors for the caller's explicit provider routing.
    if isinstance(exception, SafetyBlockError) or any(
        marker in str(exception).lower()
        for marker in ("content_filter", "content_policy", "safety block",
                       "blocked due to safety", "prohibited_content")
    ):
        return False
    return isinstance(exception, _EmptyNovelTranslationResponse) or _is_http_400_error(exception)


def _is_provider_quota_exhausted(exception: Exception) -> bool:
    message = str(exception).lower()
    quota_signal = any(
        marker in message
        for marker in (
            "usage limit",
            "quota exceeded",
            "quota_exceeded",
            "resource exhausted",
            "resource_exhausted",
        )
    )
    return quota_signal and (
        "403" in message
        or "429" in message
        or "quota" in message
        or "limit" in message
    )

NOVEL_TRANSLATE_PROMPT = (
    "你是一位精通二次元文化的资深轻小说翻译家。"
    "请将日文文本翻译成流畅、优美的中文。\n\n"
    "**核心要求：**\n"
    "1. **信达雅：** 译文需符合中文轻小说阅读习惯，还原原作的沉浸感与文学性。\n"
    "2. **段落对应：** 保持每行翻译对应原文一行，不要合并或拆分段落。\n"
    "3. **保留标记：** [Image: xxx] 等标记原样保留，不要翻译或删除。\n"
    "4. **引号格式：** 对话使用直角引号「」和『』，不要替换为""或其他引号。"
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


def repair_images(
    source_text: str,
    translated_text: str,
    *,
    complete: bool = True,
) -> str:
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
    covered_lines = len(translated_lines)
    for line_idx, placeholder in sorted(source_images.items()):
        if not complete and line_idx >= covered_lines:
            continue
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
        source_name = source_language.strip().lower().replace("_", "-")
        target_name = target_language.strip().lower().replace("_", "-")
        if source_name not in {"japanese", "ja", "jp", "日文", "日语"}:
            raise ValueError("translate-novel currently supports Japanese source only")
        if target_name not in {
            "chinese",
            "simplified chinese",
            "zh",
            "zh-cn",
            "中文",
            "简体中文",
        }:
            raise ValueError("translate-novel currently supports Chinese target only")
        self.config = config
        self.book_title = book_title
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

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def _generate_with_model_config(
        self,
        messages: list,
        system_text: str,
        model_config: dict,
        operation_name: str,
    ) -> str:
        """Generate one body response through one explicitly selected model."""
        from ..utils.llm_client import LLMGenerateConfig

        prompt = [
            {"role": "system", "content": system_text},
            *messages,
        ]
        generation_config = LLMGenerateConfig(temperature=0.1, max_tokens=64000)
        generation_config.enable_cache = True
        generation_config.cache_last_assistant = True
        generation_config.soft_output_token_limit = CHUNK_OUTPUT_TOKEN_BUDGET
        generation_config.return_partial_on_hallucination = True
        try:
            result = self._get_llm_client().generate_content_stream(
                provider=model_config["provider"],
                model=model_config["model"],
                contents=prompt,
                config=generation_config,
                operation_name=operation_name,
            )
        except Exception as exc:
            if (
                isinstance(exc, ValueError)
                and "empty response" in str(exc).lower()
            ):
                raise _EmptyNovelTranslationResponse(str(exc)) from exc
            if _is_provider_quota_exhausted(exc):
                raise _NovelProviderQuotaExhausted(
                    f"{model_config['provider']}/{model_config['model']} quota exhausted"
                ) from exc
            raise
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

        source = compress_repetitive_source(
            unit.text_path.read_text(encoding="utf-8")
        )
        translated = destination.read_text(encoding="utf-8")
        source_lines = [line for line in source.splitlines() if line.strip()]
        translated_lines = [line for line in translated.splitlines() if line.strip()]
        if not source_lines or len(source_lines) != len(translated_lines):
            return None
        return source, translated

    @staticmethod
    def _file_sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _validation_record_matches(
        self,
        state: NovelState,
        unit: NovelUnit,
    ) -> bool:
        record = state.validation_records.get(unit.spine_index)
        if not record or not unit.text_path:
            return False
        destination = self.translated_dir / unit.text_path.name
        if not destination.exists():
            return False
        return (
            record.get("source_sha256") == self._file_sha256(unit.text_path)
            and record.get("translation_sha256") == self._file_sha256(destination)
        )

    def _record_validation(
        self,
        state: NovelState,
        unit: NovelUnit,
        origin: Tuple[Optional[str], Optional[str], int],
    ) -> None:
        if not unit.text_path:
            raise ValueError("validated novel unit has no source path")
        destination = self.translated_dir / unit.text_path.name
        if not destination.exists():
            raise ValueError("validated novel unit has no translated output")
        provider, model, stage = origin
        state.validation_records[unit.spine_index] = {
            "source_sha256": self._file_sha256(unit.text_path),
            "translation_sha256": self._file_sha256(destination),
            "provider": provider,
            "model": model,
            "stage": int(stage),
        }

    def invalidate_translation_validation(self, spine_index: int) -> None:
        """Invalidate persisted recovery trust before replacing an output."""
        if not self.state_path.exists():
            return
        state = NovelState.load(self.state_path)
        was_recovery_exemplar = (
            spine_index in state.recovery_exemplar_spine_indices
        )
        state.validation_records.pop(spine_index, None)
        state.recovery_exemplar_spine_indices = [
            reference
            for reference in state.recovery_exemplar_spine_indices
            if reference != spine_index
        ]
        state.model_recovery_stages = {
            key: stage
            for key, stage in state.model_recovery_stages.items()
            if key[0] != spine_index
            and not (
                was_recovery_exemplar
                and key[0] not in state.validation_records
            )
        }
        state.legacy_primary_recovery_stages.pop(spine_index, None)
        state.save(self.state_path)

    def mark_translation_validated(
        self,
        unit: NovelUnit,
        model_config: Optional[dict] = None,
        stage: int = 0,
    ) -> None:
        """Persist that the current output and its glossary update completed."""
        state = (
            NovelState.load(self.state_path)
            if self.state_path.exists()
            else NovelState()
        )
        model_config = model_config or self._get_body_model_configs()[0]
        self._record_validation(
            state,
            unit,
            (model_config["provider"], model_config["model"], stage),
        )
        state.save(self.state_path)

    def retranslate_unit(self, unit: NovelUnit) -> TranslationOutcome:
        """Replace one chapter only after a complete translation succeeds."""
        if not unit.has_content or not unit.text_path:
            raise ValueError("cannot retranslate an empty novel unit")
        models = self._get_body_model_configs()
        if not models:
            raise ValueError(
                "translate-novel requires at least one online translation model"
            )

        source_raw = unit.text_path.read_text(encoding="utf-8")
        source = compress_repetitive_source(source_raw)
        if self._count_tokens(source) > MAX_CHAPTER_TOKENS:
            raise ValueError(
                f"Chapter {unit.file_name} is too long to retranslate"
            )
        glossary_prompt = (
            self.glossary_manager.recall(source)
            if self.glossary_manager
            else ""
        )
        primary_model = models[0]
        outcome = self._run_translation(
            unit,
            source,
            glossary_prompt,
            model_config=primary_model,
        )
        if outcome.failed:
            return outcome

        translated = repair_images(source_raw, outcome.text)
        source_lines = [line for line in source.splitlines() if line.strip()]
        translated_lines = [
            line for line in translated.splitlines() if line.strip()
        ]
        if len(source_lines) != len(translated_lines):
            logger.warning(
                "Retranslation image repair broke line alignment for %s: %s → %s",
                unit.text_path.name,
                len(source_lines),
                len(translated_lines),
            )
            return TranslationOutcome(translated, "rejected")
        translated = "\n".join(translated_lines)
        destination = self.translated_dir / unit.text_path.name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(translated, encoding="utf-8")
        temporary.replace(destination)
        self.invalidate_translation_validation(unit.spine_index)
        self.mark_translation_validated(unit, model_config=primary_model)
        try:
            self._refresh_translation_glossary(
                unit,
                model_configs=[primary_model],
            )
        except Exception as exc:
            logger.warning(
                "Glossary refresh failed after retranslation for %s: %s",
                unit.text_path.name,
                exc,
            )
        return TranslationOutcome(translated, "complete")

    def _validate_existing_translation(self, unit: NovelUnit) -> bool:
        """Run an existing output through the same verifier as live translation."""
        if not unit.has_content or not unit.text_path:
            return False
        destination = self.translated_dir / unit.text_path.name
        if not destination.exists():
            return False

        from .novel_verifier import (
            VerificationUnavailableError,
            verify_translation,
        )

        source_raw = unit.text_path.read_text(encoding="utf-8")
        source = compress_repetitive_source(source_raw)
        translated = destination.read_text(encoding="utf-8")
        try:
            fixed, action = verify_translation(
                source_text=source,
                translated_text=translated,
                llm_client=self._get_llm_client(),
                model_configs=self._get_model_configs(),
                is_first_chunk=False,
                embedding_provider=self._embedding_provider,
                embedding_model=self._embedding_model,
                hallucination_threshold=self._hallucination_threshold,
                strip_model_configs=self._strip_model_configs,
            )
        except VerificationUnavailableError as exc:
            if exc.__cause__ is not None:
                raise exc.__cause__
            logger.warning(
                "Existing translation could not be verified for %s; "
                "routing it through recovery",
                unit.text_path.name,
            )
            return False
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
        fixed_references = fixed_references[:2]

        def grow_fixed_references():
            if len(fixed_references) >= 2:
                return
            selected_ids = {unit.spine_index for unit, _ in fixed_references}
            candidates = self._select_recovery_exemplars(
                all_units,
                validated_spine_indices,
                (
                    set(remaining) - validated_spine_indices
                ) | selected_ids,
                success_origins=success_origins,
                limit=len(all_units),
            )
            for candidate in candidates:
                fixed_references.append(candidate)
                if len(fixed_references) == 2:
                    break

        def persist_progress():
            if progress_callback is not None:
                progress_callback(
                    [unit.spine_index for unit, _ in fixed_references],
                    model_recovery_stages,
                    success_origins,
                    validated_spine_indices,
                )

        grow_fixed_references()
        persist_progress()
        attempts = 0
        recovered = 0
        recovered_by_model = {}

        for spine_index in remaining:
            unit = units_by_spine[spine_index]
            recovered_unit = False
            grow_fixed_references()
            stage_references = list(fixed_references)

            for model_index, model_config in enumerate(models):
                identity = (model_config["provider"], model_config["model"])
                available_stages = [(0, [])]
                if stage_references:
                    available_stages.append((1, stage_references[:1]))
                if len(stage_references) == 2:
                    available_stages.append((2, stage_references))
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

                    if len(fixed_references) < 2:
                        pair = self._translation_pair(unit)
                        if pair is not None:
                            fixed_references.append((unit, pair))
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
        units_by_spine = {unit.spine_index: unit for unit in units}

        model_recovery_stages = dict(state.model_recovery_stages)
        success_origins = dict(state.success_origins)
        for spine_index, stage in state.legacy_primary_recovery_stages.items():
            key = (spine_index, *primary_identity)
            model_recovery_stages[key] = max(
                stage,
                model_recovery_stages.get(key, -1),
            )
            if spine_index in state.validation_records:
                success_origins.setdefault(
                    spine_index,
                    (*primary_identity, stage),
                )
        state.legacy_primary_recovery_stages = {}

        legacy_unbound_validations = {
            spine_index
            for spine_index, record in state.validation_records.items()
            if spine_index in units_by_spine
            and (
                not record.get("source_sha256")
                or not record.get("translation_sha256")
            )
        }
        validated_spine_indices = {
            spine_index
            for spine_index in state.validation_records
            if spine_index in units_by_spine
            and self._validation_record_matches(
                state,
                units_by_spine[spine_index],
            )
        }
        stale_validations = (
            set(state.validation_records)
            - validated_spine_indices
            - legacy_unbound_validations
        )
        invalid_exemplar = bool(
            stale_validations & set(state.recovery_exemplar_spine_indices)
        )
        for spine_index in stale_validations:
            state.validation_records.pop(spine_index, None)
            success_origins.pop(spine_index, None)
            model_recovery_stages = {
                key: stage
                for key, stage in model_recovery_stages.items()
                if key[0] != spine_index
            }
        if invalid_exemplar:
            state.recovery_exemplar_spine_indices = [
                spine_index
                for spine_index in state.recovery_exemplar_spine_indices
                if spine_index in validated_spine_indices
            ]
            model_recovery_stages = {
                key: stage
                for key, stage in model_recovery_stages.items()
                if key[0] in validated_spine_indices
            }
            logger.warning(
                "Persisted recovery exemplar changed; invalidated dependent stages"
            )
        failed_units = []
        translated_count = 0
        skipped_count = 0
        hallucinated_count = 0
        recovery_attempts = 0
        recovery_recovered = 0
        recovered_by_model = {}
        active_references = []

        def persist_state():
            state.model_recovery_stages = dict(model_recovery_stages)
            state.save(self.state_path)

        def existing_output_origin(spine_index):
            if spine_index in stale_validations:
                return (None, None, 0)
            return success_origins.get(
                spine_index,
                (*primary_identity, 0),
            )

        _prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _sigterm_handler(signum, frame):
            logger.warning("SIGTERM received — saving state")
            persist_state()
            if self.glossary_manager:
                self.glossary_manager.save()
            raise SystemExit(128 + signum)

        def mark_initial_failure(unit, *, record_primary_stage=True):
            nonlocal hallucinated_count
            was_recovery_exemplar = (
                unit.spine_index in state.recovery_exemplar_spine_indices
            )
            validated_spine_indices.discard(unit.spine_index)
            success_origins.pop(unit.spine_index, None)
            state.validation_records.pop(unit.spine_index, None)
            if was_recovery_exemplar:
                state.recovery_exemplar_spine_indices = [
                    spine_index
                    for spine_index in state.recovery_exemplar_spine_indices
                    if spine_index != unit.spine_index
                ]
                model_recovery_stages.clear()
                logger.warning(
                    "Persisted recovery exemplar failed migration validation; "
                    "invalidated dependent stages"
                )
            if record_primary_stage:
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
            self._record_validation(
                state,
                unit,
                (*primary_identity, 0),
            )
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
                    if unit.spine_index in legacy_unbound_validations:
                        if self._validate_existing_translation(unit):
                            validated_spine_indices.add(unit.spine_index)
                            self._record_validation(
                                state,
                                unit,
                                success_origins.get(
                                    unit.spine_index,
                                    (*primary_identity, 0),
                                ),
                            )
                        else:
                            mark_initial_failure(unit)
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
                        origin = existing_output_origin(unit.spine_index)
                        self._record_validation(
                            state,
                            unit,
                            origin,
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

                    if unit.spine_index in legacy_unbound_validations:
                        if self._validate_existing_translation(unit):
                            validated_spine_indices.add(unit.spine_index)
                            self._record_validation(
                                state,
                                unit,
                                success_origins.get(
                                    unit.spine_index,
                                    (*primary_identity, 0),
                                ),
                            )
                            skipped_count += 1
                            state.current_unit_index = max(
                                state.current_unit_index,
                                idx + 1,
                            )
                            persist_state()
                            continue
                        mark_initial_failure(unit)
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
                        origin = existing_output_origin(unit.spine_index)
                        self._record_validation(
                            state,
                            unit,
                            origin,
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
                    for spine_index in list(state.validation_records):
                        if spine_index not in validated_spine_indices:
                            state.validation_records.pop(spine_index, None)
                    for spine_index in validated_spine_indices:
                        unit = units_by_spine.get(spine_index)
                        if unit is None or self._validation_record_matches(state, unit):
                            continue
                        self._record_validation(
                            state,
                            unit,
                            success_origins.get(
                                spine_index,
                                (*primary_identity, 0),
                            ),
                        )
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
    ) -> bool:
        """Translate and validate one chapter body.

        Returns ``True`` unless this stage produced a complete validated body.
        """
        source_text_raw = unit.text_path.read_text(encoding="utf-8")

        # Degeneration guard: truncate repetitive kana sequences in source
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
        outcome = self._run_translation(
            unit,
            source_text,
            glossary_prompt,
            existing_translation=existing_translation,
            exemplar=exemplar,
            model_config=model_config,
        )

        # Step 3: Repair images (using raw source for correct placeholders)
        translated = repair_images(
            source_text_raw,
            outcome.text,
            complete=outcome.status == "complete",
        )

        dest = self.translated_dir / unit.text_path.name
        src_lines = len([l for l in source_text.splitlines() if l.strip()])
        tl_lines = len([l for l in translated.splitlines() if l.strip()])
        logger.info(f"  Lines: {src_lines} → {tl_lines} (diff={tl_lines - src_lines:+d})")

        if outcome.status in ("complete", "verified_partial") and translated:
            temporary_path = dest.with_suffix(dest.suffix + ".tmp")
            temporary_path.write_text(translated, encoding="utf-8")
            temporary_path.replace(dest)
        if outcome.status == "verified_partial":
            logger.warning(
                "  Preserved verified continuation prefix for %s: %s/%s lines",
                unit.file_name,
                tl_lines,
                src_lines,
            )
        return outcome.failed

    def _repair_line_alignment(self, unit, source_text, translated, model_config):
        """Ask the selected body model for mechanical edits, then verify normally."""
        from .novel_alignment import (
            ALIGNMENT_REPAIR_PROMPT,
            apply_alignment_repair,
            numbered_lines,
        )

        messages = [{"role": "user", "content": (
            f"原文：\n{numbered_lines(source_text)}\n\n"
            f"现有译文：\n{numbered_lines(translated)}"
        )}]
        for attempt in range(2):
            try:
                response = self._generate_with_model_config(
                    messages=messages,
                    system_text=ALIGNMENT_REPAIR_PROMPT,
                    model_config=model_config,
                    operation_name=(
                        f"Novel repair line alignment {unit.file_name} "
                        f"(attempt {attempt + 1})"
                    ),
                )
            except Exception as exc:
                if not _is_retryable_novel_generation_error(exc):
                    raise
                logger.warning("  Retryable alignment repair request failure: %s", exc)
                continue
            try:
                candidate = apply_alignment_repair(translated, response, source_text)
            except ValueError as exc:
                logger.warning("  Invalid alignment repair operations: %s", exc)
                messages.extend([
                    {"role": "assistant", "content": response},
                    {"role": "user", "content": f"操作无法应用：{exc}。请更正JSON操作。"},
                ])
                continue
            return candidate if candidate != translated else None
        return None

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
    ) -> TranslationOutcome:
        """Run translation with deterministic verification.

        Returns a provenance-bearing outcome. Provider 400/empty responses get
        one clean retry inside this stage; semantic failure advances only in the
        outer persisted recovery state machine.
        """
        from .novel_verifier import (
            VerificationUnavailableError,
            _check_preamble,
            verify_translation,
        )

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
        alignment_repair_attempted = False
        completion_tail_rejected = False
        clean_completion_retry_attempted = False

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
            """Join a continuation without rewriting model output."""
            prefix_lines = [
                line for line in (prefix or "").splitlines() if line.strip()
            ]
            continuation_lines = [
                line for line in (continuation or "").splitlines() if line.strip()
            ]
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

        # A primary body may use later configured models when its verifier is
        # unavailable. A fallback body never calls an earlier model, so model
        # recovery remains monotonic while verification remains available.
        body_models = self._get_body_model_configs()
        selected_identity = (
            model_config.get("provider"),
            model_config.get("model"),
        )
        selected_index = next(
            (
                index
                for index, candidate in enumerate(body_models)
                if (
                    candidate.get("provider"),
                    candidate.get("model"),
                ) == selected_identity
            ),
            len(body_models),
        )
        verify_model_configs = (
            body_models[selected_index:]
            if selected_index < len(body_models)
            else [model_config]
        )

        def verify_body(text, first_chunk):
            nonlocal completion_tail_rejected
            completion_tail_rejected = False
            fixed, action = verify_translation(
                source_text=source_text,
                translated_text=text,
                llm_client=self._get_llm_client(),
                model_configs=verify_model_configs,
                is_first_chunk=first_chunk,
                embedding_provider=self._embedding_provider,
                embedding_model=self._embedding_model,
                hallucination_threshold=self._hallucination_threshold,
                strip_model_configs=self._strip_model_configs,
            )
            if action == "complete":
                # A model instruction must not masquerade as the chapter ending
                # on either ordinary completion or alignment recovery.
                source_last = [line for line in source_text.splitlines() if line.strip()][-1]
                target_last = [line for line in (fixed or "").splitlines() if line.strip()][-1]
                if _check_preamble(source_last, target_last, self._get_llm_client(),
                                   [model_config]) != "translation":
                    completion_tail_rejected = True
                    return fixed, "retry"
            return fixed, action

        # One recovery stage: generate → verify → continue/complete.
        translated = None
        if existing_translation is not None:
            translated = existing_translation.strip()
            try:
                fixed_existing, existing_action = verify_body(translated, True)
            except VerificationUnavailableError as exc:
                if exc.__cause__ is not None:
                    raise exc.__cause__
                logger.warning(
                    "  Existing translation could not be certified in this "
                    "recovery stage"
                )
                return TranslationOutcome("", "rejected")
            if existing_action == "complete":
                return TranslationOutcome(fixed_existing or "", "complete")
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
                    return TranslationOutcome(translated, "verified_partial")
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
                return TranslationOutcome("", "rejected")
            init_lines = len([line for line in translated.splitlines() if line.strip()])
            logger.info(f"  Initial translation: {init_lines} lines")

        for cont_round in range(max_continuations + 1):
            try:
                fixed_text, action = verify_body(translated, cont_round == 0)
                if completion_tail_rejected and not clean_completion_retry_attempted:
                    # The body may already reach the ending despite an internal
                    # omission. Reusing that prefix only asks for nonexistent text.
                    clean_completion_retry_attempted = True
                    logger.warning("  Invalid completion tail; retrying from clean context")
                    try:
                        translated = generate_with_retries(prefix=None)
                    except _NovelGenerationRetriesExhausted:
                        return TranslationOutcome(
                            best_verified_prefix,
                            "verified_partial" if best_verified_prefix else "rejected",
                        )
                    best_verified_prefix = ""
                    alignment_repair_attempted = False
                    fixed_text, action = verify_body(translated, True)
                prefix_lines = len((fixed_text or "").splitlines())
                previous_lines = len(best_verified_prefix.splitlines())
                if (
                    action == "continue"
                    and best_verified_prefix
                    and prefix_lines <= previous_lines
                    and not alignment_repair_attempted
                ):
                    # A stalled prefix can mean internal paragraph merges,
                    # even when the chapter's ending has already been translated.
                    alignment_repair_attempted = True
                    logger.info("  Continuation stalled; repairing paragraph alignment")
                    candidate = self._repair_line_alignment(
                        unit, source_text, translated, model_config
                    )
                    if candidate:
                        repaired_text, repaired_action = verify_body(candidate, True)
                        if repaired_action in ("complete", "continue"):
                            translated = candidate
                            fixed_text, action = repaired_text, repaired_action
                            reset_history_to_verified_prefix(repaired_text)
                        else:
                            return TranslationOutcome(best_verified_prefix, "verified_partial")
                    else:
                        # Do not turn an unresolved internal alignment error
                        # back into requests for a nonexistent chapter tail.
                        return TranslationOutcome(best_verified_prefix, "verified_partial")
            except VerificationUnavailableError as exc:
                if exc.__cause__ is not None:
                    raise exc.__cause__
                logger.warning(
                    "  Verifier unavailable for this recovery stage; "
                    "rejecting unverified output"
                )
                if best_verified_prefix:
                    return TranslationOutcome(
                        best_verified_prefix,
                        "verified_partial",
                    )
                return TranslationOutcome("", "rejected")

            if action == "complete":
                src_n = len([line for line in source_text.splitlines() if line.strip()])
                tl_n = len([line for line in fixed_text.splitlines() if line.strip()])
                logger.info(
                    f"  Lines: {src_n} source → {tl_n} translated "
                    f"(diff={tl_n - src_n:+d})"
                )
                return TranslationOutcome(fixed_text, "complete")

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
                    return TranslationOutcome(
                        translated or "",
                        "verified_partial" if translated else "rejected",
                    )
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
            if best_verified_prefix:
                return TranslationOutcome(
                    best_verified_prefix,
                    "verified_partial",
                )
            return TranslationOutcome("", "rejected")

        tl_n = len([l for l in (translated or "").splitlines() if l.strip()])
        logger.warning(
            f"  Exhausted {max_continuations} continuations ({tl_n} lines)"
        )
        return TranslationOutcome(
            best_verified_prefix,
            "verified_partial" if best_verified_prefix else "rejected",
        )
