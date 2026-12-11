"""
HTML Translation Processor.

Translates compressed HTML content line-by-line while preserving structure.
This is a standalone processor that does NOT use the V2 executor architecture.

Supports two modes:
- Single-pass: call LLM once, save result (legacy, for small files)
- Whole mode: agent-assisted loop with continuation for large files
"""

import re
import json
from typing import Dict, Optional, Tuple, List, Any
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger

from pdf2epub.utils.llm_client import LLMClient

from .prompts import create_compressed_translation_prompt, create_compressed_retry_prompt
from .validation import nonempty_lines, tag_sequence


class HTMLTranslateProcessor:
    """
    Processor for translating compressed HTML content.

    Works with HTMLCompressor output: one translation unit per line.
    Much simpler than raw HTML translation - just translate line by line.

    Input: compressed_units/ (.md files with compressed content)
    Output: translated_compressed/ (.md files with translated lines)

    This processor is standalone and does not use the V2 executor architecture.
    It processes files directly with its own retry and validation logic.
    """

    def __init__(
        self,
        config: Dict,
        book_title: str,
        source_language: str = "Japanese",
        target_language: str = "Chinese",
        max_workers: int = 4,
        resume: bool = False,
        translation_models: Optional[List] = None,
        use_entities: Optional[bool] = None,
        use_longest_on_failure: bool = False
    ):
        """
        Initialize HTML translation processor.

        Args:
            config: Configuration dictionary
            book_title: Title of the book
            source_language: Source language
            target_language: Target language
            max_workers: Concurrent workers
            resume: Resume from progress
            translation_models: Model configurations
            use_entities: Use entity consistency file
            use_longest_on_failure: Fallback behavior
        """
        self.config = config
        self.book_title = book_title
        self.max_workers = max_workers if max_workers != 4 else config.get('max_concurrent_workers', 4)
        self.resume = resume
        self.use_longest_on_failure = use_longest_on_failure

        self.source_language = source_language
        self.target_language = target_language

        # Setup directories
        self.input_dir = Path("output") / book_title / "compressed_units"
        self.output_dir = Path("output") / book_title / "translated_compressed"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set default translation models if not provided
        self.translation_models = translation_models or config.get('html_translation_models') or config.get('translation', {}).get('models') or [
            {"provider": "gemini", "model": "gemini-2.5-pro", "api_retries": 2, "validation_retries": 2},
            {"provider": "anthropic", "model": "claude-sonnet-4-5-20250929", "api_retries": 2, "validation_retries": 1}
        ]

        # Get validation settings
        validation_config = config.get('validation_strategy', {})
        self.validate_target_language = validation_config.get('validate_chinese_translation', True)

        # Load entities if available
        self.entities = None
        if use_entities:
            self.entities = self._load_entities()
        elif use_entities is None:
            entities_file = Path("output") / self.book_title / "translation_entities.json"
            if entities_file.exists():
                logger.info("Auto-detected translation entities file")
                self.entities = self._load_entities()

        # Initialize LLM client
        self.llm_client = LLMClient(config)

        # Track retry context for enhanced prompts
        self._retry_context: Dict[str, str] = {}

        # Agent model for whole mode (lazy-initialized)
        # Default to Haiku via Anthropic — avoids competing with translation model for Gemini quota
        self._agent_model = None
        self._agent_model_name = config.get('html_translation', {}).get(
            'agent_model', 'claude-haiku-4-5-20251001'
        )

    def _wrap_lines_with_div(self, content: str) -> str:
        """Wrap each line with <div> tags for line preservation."""
        lines = content.split('\n')
        return ''.join(f'<div>{line}</div>' for line in lines)

    def _load_entities(self) -> Optional[Dict]:
        """Load translation entities from file."""
        entities_file = Path("output") / self.book_title / "translation_entities.json"
        if entities_file.exists():
            try:
                with open(entities_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load entities: {e}")
        return None

    def get_model_configs(self) -> List[Dict]:
        """Get the model configurations for translation."""
        return self.translation_models

    def build_prompt(self, content: str, file_name: str) -> str:
        """
        Build the HTML translation prompt.

        Args:
            content: Compressed content (one translation unit per line)
            file_name: File name for tracking

        Returns:
            Prompt string with content appended
        """
        # Wrap each line with <div> tags to preserve line structure
        marked_content = self._wrap_lines_with_div(content)

        # Create the translation prompt
        prompt = create_compressed_translation_prompt(
            source_language=self.source_language,
            target_language=self.target_language,
            entities=self.entities
        )

        # Add retry context if this is a retry
        retry_error = self._retry_context.get(file_name)
        if retry_error:
            prompt += create_compressed_retry_prompt(retry_error)

        # Return prompt with content appended
        return f"{prompt}\n\n{marked_content}"

    def clean_response(self, response: str) -> str:
        """
        Clean LLM response.

        Removes markdown code blocks if present.
        Extracts content from <div>...</div> wrappers.
        """
        # Remove markdown code block wrappers
        if response.startswith("```"):
            lines = response.split('\n')
            # Remove first line (```xxx or ```)
            if lines[0].startswith("```"):
                lines = lines[1:]
            # Remove last line if it's ```
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            response = '\n'.join(lines)

        cleaned = response.strip()

        # Remove all real newlines (LLM may add arbitrary line breaks for formatting)
        cleaned = cleaned.replace('\n', '')

        # Extract content from <div>...</div> wrappers
        div_pattern = re.compile(r'<div>(.*?)</div>', re.DOTALL)
        matches = div_pattern.findall(cleaned)

        if matches:
            # Filter out empty <div></div> that LLM may produce
            matches = [m for m in matches if m.strip()]
            return '\n'.join(matches)

        # Fallback: try old <nl/> format for backward compatibility
        if '<nl' in cleaned:
            cleaned = re.sub(r'<nl\s*/?>', '\n', cleaned)
            return cleaned

        # Cannot parse, return as-is
        return cleaned

    @staticmethod
    def _get_tag_seq(text: str) -> list:
        """Extract tag name sequence from HTML text."""
        return tag_sequence(text)

    def validate_output(
        self,
        original: str,
        processed: str,
        file_name: str
    ) -> Tuple[bool, str]:
        """
        Validate translated compressed output.

        Checks:
        1. Line count matches
        2. Tag structure preserved for each line
        3. Target language content present (if configured)

        Args:
            original: Original compressed content (with \\n line breaks)
            processed: Translated compressed content (cleaned, with newlines restored)
            file_name: Name of the file

        Returns:
            Tuple of (is_valid, reason)
        """
        src_lines = nonempty_lines(original)
        tgt_lines = nonempty_lines(processed)

        # 1. Line count validation
        if len(src_lines) != len(tgt_lines):
            self._retry_context[file_name] = "div_count_mismatch"
            return False, f"Line count mismatch: expected {len(src_lines)}, got {len(tgt_lines)}"

        # 2. Tag structure validation
        mismatches = []
        for i, (src, tgt) in enumerate(zip(src_lines, tgt_lines)):
            st, tt = self._get_tag_seq(src), self._get_tag_seq(tgt)
            if st != tt:
                mismatches.append(f"Line {i}: expected {st}, got {tt}")
        if mismatches:
            self._retry_context[file_name] = "tag_mismatch"
            detail = "; ".join(mismatches[:5])
            return False, f"{len(mismatches)} tag mismatch(es): {detail}"

        # 3. Content coverage validation. Line/tag checks can still pass when a
        # model drops prose and preserves only citation links or page markers.
        if self._target_is_chinese():
            for i, (src, tgt) in enumerate(zip(src_lines, tgt_lines), start=1):
                if self._looks_like_omitted_translation(src, tgt):
                    self._retry_context[file_name] = "content_omission"
                    return False, f"Possible omitted translation on line {i}"

        # 4. Target language validation
        if self.validate_target_language:
            if self._target_is_chinese():
                if not self._contains_chinese(processed):
                    self._retry_context[file_name] = "language_wrong"
                    return False, "Translation does not contain Chinese characters"

        # Clear retry context on success
        if file_name in self._retry_context:
            del self._retry_context[file_name]

        return True, "OK"

    def _target_is_chinese(self) -> bool:
        target_lower = self.target_language.lower()
        return target_lower in ["chinese", "中文", "chinese simplified", "简体中文", "zh", "zh-cn"]

    @staticmethod
    def _visible_text(text: str) -> str:
        return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', text)).strip()

    @staticmethod
    def _latin_word_count(text: str) -> int:
        return len(re.findall(r"[A-Za-z][A-Za-z'’-]*", text))

    @staticmethod
    def _han_count(text: str) -> int:
        return len(re.findall(r'[\u4e00-\u9fff\u3400-\u4dbf]', text))

    @staticmethod
    def _is_reference_entry(text: str) -> bool:
        # Bibliography entries can legitimately remain mostly Latin names,
        # titles, journal names, and years.
        stripped = text.strip()
        if re.match(r'^(—+|[-–—]+)\s*(and\s+)?[A-Z]?', stripped):
            return True
        return bool(re.match(r"^[A-Z][A-Za-z'’.-]+,\s+[A-Z]", stripped) and re.search(r'\b(18|19|20)\d{2}\b', stripped))

    def _looks_like_omitted_translation(self, source: str, translated: str) -> bool:
        source_text = self._visible_text(source)
        target_text = self._visible_text(translated)
        source_words = self._latin_word_count(source_text)

        if source_words < 50 or self._is_reference_entry(source_text):
            return False

        target_han = self._han_count(target_text)
        target_latin = self._latin_word_count(target_text)

        # Good Chinese translation should have some CJK signal. If the output is
        # still mostly Latin prose, it may be untranslated but not omitted; leave
        # that to language validation and review rather than blocking tables and
        # bibliography-like material too aggressively.
        if target_han >= max(12, source_words // 8):
            return False
        if target_latin >= source_words * 0.45:
            return False

        return True

    def _contains_chinese(self, text: str) -> bool:
        """
        Check if text contains Chinese characters.

        Uses a fast prefix check first, then falls back to the full text. Some
        EPUB sections such as references and indexes can begin with long runs
        of names, years, and markup before Chinese text appears.
        """
        # Remove any HTML tags that might be in the content
        text_only = re.sub(r'<[^>]+>', '', text)

        if not text_only.strip():
            # No text content, consider valid
            return True

        # Check for Chinese characters
        chinese_pattern = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf]')

        # Sample check for efficiency
        sample_size = min(1000, len(text_only))
        sample = text_only[:sample_size]

        matches = chinese_pattern.findall(sample)
        if len(matches) >= 5:
            return True

        return len(chinese_pattern.findall(text_only)) >= 5  # At least 5 Chinese chars overall

    def _get_agent_model(self):
        """Get or create pydantic-ai Model for the verification agent.

        Priority: Anthropic (Haiku) > Google > Poe.
        Anthropic is preferred to avoid competing with translation model for Gemini quota.
        """
        if self._agent_model is not None:
            return self._agent_model

        providers = self.config.get('credentials', {}).get('providers', {})

        model_name = self._agent_model_name
        configured_agent_provider = next(
            (
                model_config.get('provider')
                for model_config in self.translation_models
                if model_config.get('model') == model_name
            ),
            None,
        )

        # Priority 1: Anthropic (default model is Haiku — different provider from translation)
        if 'anthropic' in providers and (
            model_name.startswith('claude')
            or configured_agent_provider == 'anthropic'
        ):
            from pdf2epub.core.whole.model_factory import create_anthropic_model
            p = providers['anthropic']
            logger.info(f"[html-translate] Agent model: {model_name} via anthropic (cached)")
            # Match the Anthropic generation path's output allowance. The SDK's
            # 4096-token default can exhaust repair reasoning before any tool call.
            output_limits = self.config.get('model_output_limits') or {}
            max_tokens = output_limits.get(model_name, output_limits.get('_default', 64000))
            self._agent_model = create_anthropic_model(
                model_name, api_key=p['api_key'], base_url=p.get('base_url'),
                settings={'max_tokens': max_tokens},
            )
            return self._agent_model

        # Priority 2: Google providers
        for provider_name in ('gemini-direct', 'gemini', 'gemini-cf'):
            if provider_name in providers:
                p = providers[provider_name]
                if p.get('type') == 'google':
                    from pydantic_ai.models.google import GoogleModel
                    from pydantic_ai.providers.google import GoogleProvider
                    from google.genai import Client
                    from google.genai.types import HttpOptions
                    client = Client(
                        api_key=p.get('api_key'),
                        http_options=HttpOptions(base_url=p.get('base_url')),
                    )
                    gp = GoogleProvider(client=client)
                    logger.info(f"[html-translate] Agent model: {model_name} via {provider_name}")
                    self._agent_model = GoogleModel(model_name, provider=gp)
                    return self._agent_model

        # Priority 3: Poe
        if 'poe' in providers:
            from pydantic_ai.models.openai import OpenAIChatModel
            from pydantic_ai.providers.openai import OpenAIProvider
            p = providers['poe']
            provider = OpenAIProvider(api_key=p.get('api_key'), base_url=p.get('base_url'))
            logger.info(f"[html-translate] Agent model: {model_name} via poe")
            self._agent_model = OpenAIChatModel(model_name, provider=provider)
            return self._agent_model

        raise RuntimeError("No suitable provider found for HTML translation agent model")

    def _process_single_file(self, file_name: str) -> Dict:
        """
        Process a single file using agent-assisted whole mode.

        Uses run_agent_loop to handle truncation, continuation, and tag repair.

        Args:
            file_name: Name of the file (without extension)

        Returns:
            Dict with status information
        """
        input_file = self.input_dir / f"{file_name}.md"
        output_file = self.output_dir / f"{file_name}.md"

        # Check if already completed
        if self.resume and output_file.exists():
            logger.debug(f"Skipping completed file: {file_name}")
            return {"file": file_name, "status": "skipped", "reason": "already completed"}

        # Read input content
        if not input_file.exists():
            return {"file": file_name, "status": "error", "reason": f"Input file not found: {input_file}"}

        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            return {"file": file_name, "status": "error", "reason": f"Failed to read input: {e}"}

        if not content.strip():
            # Empty file, just copy
            output_file.write_text("")
            return {"file": file_name, "status": "success", "reason": "empty file"}

        # Load mapping for agent reference
        mapping_file = self.input_dir / f"{file_name}.mapping.json"
        mapping_json = ""
        if mapping_file.exists():
            mapping_json = mapping_file.read_text(encoding="utf-8")

        model_configs = self.get_model_configs()

        try:
            result = self._translate_with_agent_loop(content, mapping_json, file_name, model_configs)

            output_file.write_text(result, encoding="utf-8")

            provider = model_configs[0].get('provider', 'unknown')
            model = model_configs[0].get('model', 'unknown')
            return {"file": file_name, "status": "success", "model": f"{provider}/{model}"}

        except Exception as e:
            logger.error(f"Failed to translate {file_name}: {e}")
            return {"file": file_name, "status": "error", "reason": str(e)}

    def _translate_with_agent_loop(
        self, content: str, mapping_json: str, file_name: str, model_configs: list
    ) -> str:
        """Translate compressed HTML content using agent-assisted whole mode."""
        from pdf2epub.core.whole.runner import run_agent_loop_sync
        from pdf2epub.core.whole.prompts.html_translate import HTML_TRANSLATE_SYSTEM, HTML_TRANSLATE_INSTRUCTIONS

        prompt_template = create_compressed_translation_prompt(
            source_language=self.source_language,
            target_language=self.target_language,
            entities=self.entities,
        )

        # If body generation succeeded but the repair/verification agent
        # failed, resume from that durable raw candidate instead of paying for
        # the same body translation again.
        artifacts_dir = self.output_dir.parent / "logs" / "agent_artifacts" / file_name
        recovery_raw = artifacts_dir / "originals" / "raw_output.txt"
        recovery_used = False

        def generate_fn(prefix=None):
            nonlocal recovery_used
            if (
                prefix is None
                and self.resume
                and not recovery_used
                and recovery_raw.is_file()
            ):
                candidate = recovery_raw.read_text(encoding="utf-8")
                if candidate.strip():
                    recovery_used = True
                    logger.info(
                        f"[html-translate] Reusing generated candidate for {file_name}"
                    )
                    return candidate
            if prefix is None:
                # Initial translation
                marked = self._wrap_lines_with_div(content)
                full_prompt = f"{prompt_template}\n\n{marked}"
            else:
                # Continuation with prefix
                marked = self._wrap_lines_with_div(content)
                prefix_wrapped = self._wrap_lines_with_div(prefix)
                full_prompt = [
                    {"role": "user", "content": f"{prompt_template}\n\n{marked}"},
                    {"role": "assistant", "content": prefix_wrapped},
                    {"role": "user", "content": "继续翻译，从上次停止的地方接着。保持相同的 <div> 格式。"},
                ]

            return self.llm_client.generate(
                prompt=full_prompt,
                model_configs=model_configs,
                operation_name=f"Translate {file_name}",
                # Numeric tables legitimately end in long runs of repeated
                # digits/cells. The structural validator below still enforces
                # every line and tag, so the character-tail guard would only
                # create false retries for this input class.
                streaming_repetition_max_period=(
                    0 if self._is_numeric_table_content(content) else 100
                ),
            )

        # Prepare extra originals for agent reference
        # Note: mapping.json is NOT included — it's only used by code (decompression),
        # not by the agent. Including it wastes context (can be 100k+ tokens).
        extra_originals = {"source.txt": content}

        # Content validator: reuse validate_output, return error string or None
        def validate_html_content(result_text: str) -> str | None:
            valid, reason = self.validate_output(content, result_text, file_name)
            return None if valid else reason

        return run_agent_loop_sync(
            generate_fn=generate_fn,
            system_prompt=HTML_TRANSLATE_SYSTEM,
            agent_model=self._get_agent_model(),
            max_continuations=10,
            request_limit=100,
            artifacts_dir=artifacts_dir,
            content_validator=validate_html_content,
            extra_originals=extra_originals,
            user_instructions=HTML_TRANSLATE_INSTRUCTIONS,
        )

    @classmethod
    def _is_numeric_table_content(cls, content: str) -> bool:
        """Detect line-oriented tables dominated by immutable numeric cells."""
        lines = nonempty_lines(content)
        if len(lines) < 40:
            return False
        numeric_lines = 0
        for line in lines:
            visible = cls._visible_text(line)
            if re.search(r'\d', visible) and not re.search(
                r'[^\W\d_]', visible, flags=re.UNICODE
            ):
                numeric_lines += 1
        return numeric_lines / len(lines) >= 0.6

    def process_all_files(self) -> Dict:
        """
        Process all files in the input directory.

        Returns:
            Summary dict with counts of successful, failed, etc.
        """
        # Get list of input files
        input_files = sorted(self.input_dir.glob("*.md"))
        file_names = [f.stem for f in input_files]

        if not file_names:
            logger.warning(f"No input files found in {self.input_dir}")
            return {"total": 0, "successful": 0, "failed": 0, "skipped": 0}

        logger.info(f"Processing {len(file_names)} files with {self.max_workers} workers")

        results = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_file = {
                executor.submit(self._process_single_file, name): name
                for name in file_names
            }

            for future in as_completed(future_to_file):
                file_name = future_to_file[future]
                try:
                    result = future.result()
                    results.append(result)
                    status = result.get('status', 'unknown')
                    if status == 'success':
                        logger.info(f"Completed: {file_name}")
                    elif status == 'skipped':
                        logger.debug(f"Skipped: {file_name}")
                    elif status == 'fallback':
                        logger.warning(f"Fallback: {file_name}")
                    else:
                        logger.error(f"Failed: {file_name} - {result.get('reason', 'unknown')}")
                except Exception as e:
                    logger.error(f"Exception processing {file_name}: {e}")
                    results.append({"file": file_name, "status": "error", "reason": str(e)})

        # Summarize
        successful = sum(1 for r in results if r.get('status') == 'success')
        failed = sum(1 for r in results if r.get('status') == 'error')
        skipped = sum(1 for r in results if r.get('status') == 'skipped')
        fallback = sum(1 for r in results if r.get('status') == 'fallback')

        summary = {
            "total": len(file_names),
            "successful": successful + fallback,
            "failed": failed,
            "skipped": skipped,
            "fallback": fallback
        }
        if failed:
            summary["error"] = f"{failed} of {len(file_names)} HTML files failed"
        return summary

    def process_specific_files(self, file_names: List[str]) -> Dict:
        """
        Process specific files by name.

        Args:
            file_names: List of file names (without extension)

        Returns:
            Summary dict with counts
        """
        if not file_names:
            return {"total": 0, "successful": 0, "failed": 0, "skipped": 0}

        logger.info(f"Processing {len(file_names)} specific files with {self.max_workers} workers")

        results = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_file = {
                executor.submit(self._process_single_file, name): name
                for name in file_names
            }

            for future in as_completed(future_to_file):
                file_name = future_to_file[future]
                try:
                    result = future.result()
                    results.append(result)
                    status = result.get('status', 'unknown')
                    if status == 'success':
                        logger.info(f"Completed: {file_name}")
                    elif status == 'skipped':
                        logger.debug(f"Skipped: {file_name}")
                    elif status == 'fallback':
                        logger.warning(f"Fallback: {file_name}")
                    else:
                        logger.error(f"Failed: {file_name} - {result.get('reason', 'unknown')}")
                except Exception as e:
                    logger.error(f"Exception processing {file_name}: {e}")
                    results.append({"file": file_name, "status": "error", "reason": str(e)})

        # Summarize
        successful = sum(1 for r in results if r.get('status') == 'success')
        failed = sum(1 for r in results if r.get('status') == 'error')
        skipped = sum(1 for r in results if r.get('status') == 'skipped')
        fallback = sum(1 for r in results if r.get('status') == 'fallback')

        return {
            "total": len(file_names),
            "successful": successful + fallback,
            "failed": failed,
            "skipped": skipped,
            "fallback": fallback
        }
