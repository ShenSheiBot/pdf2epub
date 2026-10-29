"""Persistent, resumable state for whole-chapter novel translation."""

import json
from pathlib import Path
from typing import List, Optional


class NovelState:
    """One durable source of truth for validation and recovery progress."""

    def __init__(
        self,
        current_unit_index: int = 0,
        validated_spine_indices: List[int] = None,
        recovery_exemplar_spine_indices: List[int] = None,
        model_recovery_stages: Optional[dict] = None,
        success_origins: Optional[dict] = None,
        legacy_primary_recovery_stages: Optional[dict] = None,
        validation_records: Optional[dict] = None,
    ):
        self.current_unit_index = current_unit_index
        self.recovery_exemplar_spine_indices = (
            recovery_exemplar_spine_indices or []
        )
        self.model_recovery_stages = model_recovery_stages or {}
        self.legacy_primary_recovery_stages = legacy_primary_recovery_stages or {}
        self.validation_records = {
            int(spine_index): dict(record)
            for spine_index, record in (validation_records or {}).items()
        }
        legacy_origins = success_origins or {}
        for spine_index in validated_spine_indices or []:
            provider, model, stage = legacy_origins.get(
                spine_index,
                (None, None, 0),
            )
            self.validation_records.setdefault(int(spine_index), {
                "source_sha256": None,
                "translation_sha256": None,
                "provider": provider,
                "model": model,
                "stage": stage,
            })

    @property
    def validated_spine_indices(self) -> List[int]:
        return sorted(self.validation_records)

    @property
    def success_origins(self) -> dict:
        return {
            spine_index: (
                record.get("provider"),
                record.get("model"),
                int(record.get("stage", 0)),
            )
            for spine_index, record in self.validation_records.items()
            if record.get("provider") and record.get("model")
        }

    def save(self, path: Path):
        payload = json.dumps({
            "current_unit_index": self.current_unit_index,
            "validation_records": [
                [
                    spine_index,
                    record.get("source_sha256"),
                    record.get("translation_sha256"),
                    record.get("provider"),
                    record.get("model"),
                    int(record.get("stage", 0)),
                ]
                for spine_index, record in sorted(self.validation_records.items())
            ],
            "recovery_exemplar_spine_indices": (
                self.recovery_exemplar_spine_indices
            ),
            "model_recovery_stages": [
                [target, provider, model, stage]
                for (target, provider, model), stage in sorted(
                    self.model_recovery_stages.items()
                )
            ],
            "recovery_state_version": 4,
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
        validation_records = {
            int(item[0]): {
                "source_sha256": item[1],
                "translation_sha256": item[2],
                "provider": item[3],
                "model": item[4],
                "stage": int(item[5]),
            }
            for item in data.get("validation_records", [])
            if isinstance(item, list) and len(item) == 6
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
            validation_records=validation_records,
        )
