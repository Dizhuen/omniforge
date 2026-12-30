"""Declarative JSON playbooks and deterministic keyword router for Stage-Gate execution."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..qa.checks import SpatialQAConfig
from .contracts import UNIVERSAL_SOCKETS

STAGE_ORDER: tuple[str, ...] = (
    "PLAN_BUDGET",
    "BLOCKOUT",
    "ASSEMBLY_DETAILING",
    "LOOKDEV_LIGHTING",
    "POLISH_EXPORT",
)

DEFAULT_PLAYBOOKS_DIR = Path(__file__).resolve().parents[2] / "playbooks"

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_EN_KW_ALLOWED_SUFFIXES = frozenset({"", "s", "es"})
_RU_KW_ALLOWED_SUFFIXES = frozenset(
    {
        "",
        "а",
        "я",
        "у",
        "ю",
        "е",
        "и",
        "ы",
        "ь",
        "ой",
        "ей",
        "ом",
        "ем",
        "ём",
        "ов",
        "ев",
        "ам",
        "ям",
        "ах",
        "ях",
        "ами",
        "ями",
        "ью",
        "ие",
        "ия",
        "ии",
        "ию",
        "ием",
        "ный",
        "ная",
        "ное",
        "ные",
        "ного",
        "ной",
        "ном",
        "ную",
        "ными",
        "ский",
        "ская",
        "ское",
        "ские",
        "ской",
        "ского",
        "ском",
        "скую",
    }
)


@dataclass(frozen=True)
class StageGatePolicy:
    stage: str
    allowed_sockets: tuple[str, ...]
    printable_cad: bool = False
    spatial_qa: SpatialQAConfig | None = None
    anti_slop: dict[str, Any] = field(default_factory=dict)
    inspect_modes: tuple[str, ...] = ()
    default_inspect_mode: str | None = None
    replaces_stages: tuple[str, ...] = ()

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "allowed_sockets": list(self.allowed_sockets),
            "printable_cad": self.printable_cad,
            "spatial_qa": (
                {
                    "check_overlap": self.spatial_qa.check_overlap,
                    "check_internal_overlap": self.spatial_qa.check_internal_overlap,
                    "check_grounding": self.spatial_qa.check_grounding,
                    "check_materials": self.spatial_qa.check_materials,
                    "ground_z": self.spatial_qa.ground_z,
                }
                if self.spatial_qa is not None
                else None
            ),
            "anti_slop": dict(self.anti_slop),
            "inspect_modes": list(self.inspect_modes),
            "default_inspect_mode": self.default_inspect_mode,
            "replaces_stages": list(self.replaces_stages),
        }


@dataclass(frozen=True)
class PlaybookSpec:
    id: str
    name: str
    description: str
    keywords: tuple[str, ...]
    stages: dict[str, StageGatePolicy]

    def policy_for(self, stage: str) -> StageGatePolicy:
        if stage not in self.stages:
            raise KeyError(f"Playbook {self.id!r} has no policy for stage {stage!r}")
        return self.stages[stage]


def _parse_spatial_qa(raw: dict[str, Any] | None) -> SpatialQAConfig | None:
    if raw is None:
        return None
    return SpatialQAConfig(
        check_overlap=bool(raw.get("check_overlap", False)),
        overlap_epsilon=float(raw.get("overlap_epsilon", 0.02)),
        check_internal_overlap=bool(raw.get("check_internal_overlap", False)),
        check_grounding=bool(raw.get("check_grounding", False)),
        ground_z=float(raw.get("ground_z", 0.0)),
        ground_tolerance=float(raw.get("ground_tolerance", 0.15)),
        max_penetration=float(raw.get("max_penetration", 0.25)),
        check_materials=bool(raw.get("check_materials", False)),
    )


def load_playbook(path: str | Path) -> PlaybookSpec:
    """Load and validate a declarative JSON playbook file."""
    p = Path(path).resolve()
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Playbook {p} root must be a JSON object")

    pb_id = str(raw["id"]).strip()
    name = str(raw.get("name", pb_id)).strip()
    desc = str(raw.get("description", "")).strip()
    keywords = tuple(str(k).strip().lower() for k in raw.get("keywords", []) if str(k).strip())

    raw_stages = raw.get("stages", {})
    if not isinstance(raw_stages, dict):
        raise ValueError(f"Playbook {pb_id!r} 'stages' must be an object")

    stages: dict[str, StageGatePolicy] = {}
    for stage_name in STAGE_ORDER:
        if stage_name not in raw_stages:
            raise ValueError(f"Playbook {pb_id!r} missing required stage {stage_name!r}")
        st = raw_stages[stage_name]
        allowed = tuple(str(s) for s in st.get("allowed_sockets", []))
        if not allowed:
            raise ValueError(f"Playbook {pb_id!r} stage {stage_name!r} has empty allowed_sockets")
        for s in allowed:
            if s not in UNIVERSAL_SOCKETS:
                raise ValueError(f"Playbook {pb_id!r} stage {stage_name!r} has invalid socket {s!r}")
        inspect_modes = tuple(str(m) for m in st.get("inspect_modes", []))
        default_inspect = st.get("default_inspect_mode")
        if default_inspect is None and inspect_modes:
            default_inspect = inspect_modes[0]
        replaces_stages = tuple(str(rs) for rs in st.get("replaces_stages", []))
        for rs in replaces_stages:
            if rs not in STAGE_ORDER:
                raise ValueError(f"Playbook {pb_id!r} stage {stage_name!r} has invalid replaces_stages entry {rs!r}")
        stages[stage_name] = StageGatePolicy(
            stage=stage_name,
            allowed_sockets=allowed,
            printable_cad=bool(st.get("printable_cad", False)),
            spatial_qa=_parse_spatial_qa(st.get("spatial_qa")),
            anti_slop=dict(st.get("anti_slop", {})),
            inspect_modes=inspect_modes,
            default_inspect_mode=str(default_inspect) if default_inspect else None,
            replaces_stages=replaces_stages,
        )

    return PlaybookSpec(
        id=pb_id,
        name=name,
        description=desc,
        keywords=keywords,
        stages=stages,
    )


def build_default_playbook() -> PlaybookSpec:
    """Fallback 5-stage profile when no domain playbook keywords match."""
    return PlaybookSpec(
        id="default_5stage",
        name="Default 5-Stage 3D Pipeline",
        description="Baseline 5-stage workflow enforcing planning, blockout, assembly, lookdev, and export gates.",
        keywords=(),
        stages={
            "PLAN_BUDGET": StageGatePolicy(
                stage="PLAN_BUDGET",
                allowed_sockets=("data_table",),
            ),
            "BLOCKOUT": StageGatePolicy(
                stage="BLOCKOUT",
                allowed_sockets=("mesh", "collection", "armature"),
                spatial_qa=SpatialQAConfig(check_overlap=True, check_grounding=True, check_materials=False),
                inspect_modes=("hero_shot",),
                default_inspect_mode="hero_shot",
            ),
            "ASSEMBLY_DETAILING": StageGatePolicy(
                stage="ASSEMBLY_DETAILING",
                allowed_sockets=("mesh", "collection", "armature"),
                spatial_qa=SpatialQAConfig(check_overlap=True, check_grounding=True, check_materials=False),
                inspect_modes=("orbit_4view",),
                default_inspect_mode="orbit_4view",
            ),
            "LOOKDEV_LIGHTING": StageGatePolicy(
                stage="LOOKDEV_LIGHTING",
                allowed_sockets=("mesh", "collection", "armature"),
                spatial_qa=SpatialQAConfig(check_overlap=True, check_grounding=True, check_materials=True),
                anti_slop={
                    "require_lighting": True,
                    "require_render_inspect": True,
                    "require_vlm_critic": True,
                },
                inspect_modes=("orbit_4view",),
                default_inspect_mode="orbit_4view",
            ),
            "POLISH_EXPORT": StageGatePolicy(
                stage="POLISH_EXPORT",
                allowed_sockets=("export_bundle", "data_table"),
            ),
        },
    )


def load_all_playbooks(playbooks_dir: str | Path | None = None) -> dict[str, PlaybookSpec]:
    """Load all *.json playbooks from playbooks/ directory."""
    pdir = Path(playbooks_dir).resolve() if playbooks_dir is not None else DEFAULT_PLAYBOOKS_DIR
    loaded: dict[str, PlaybookSpec] = {}
    if pdir.is_dir():
        for fp in sorted(pdir.glob("*.json")):
            pb = load_playbook(fp)
            loaded[pb.id] = pb
    return loaded


def _keyword_matches(kw: str, haystack: str, tokens: list[str]) -> bool:
    """Match a keyword against tokenized text using exact match or bounded language-aware inflections."""
    if " " in kw:
        return re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", haystack) is not None
    allowed_suffixes = _EN_KW_ALLOWED_SUFFIXES if kw.isascii() else _RU_KW_ALLOWED_SUFFIXES
    for tok in tokens:
        if tok.startswith(kw) and tok[len(kw) :] in allowed_suffixes:
            return True
    return False


def select_playbook(
    task_description: str,
    explicit_id: str | None = None,
    *,
    playbooks_dir: str | Path | None = None,
) -> PlaybookSpec:
    """Deterministically route a task description (RU/EN) to a JSON playbook or fallback."""
    playbooks = load_all_playbooks(playbooks_dir)

    if explicit_id is not None:
        key = explicit_id.strip()
        if key == "default_5stage":
            return build_default_playbook()
        if key not in playbooks:
            raise KeyError(f"Unknown playbook id {key!r}; available: {sorted(playbooks.keys())}")
        return playbooks[key]

    haystack = task_description.lower()
    tokens = _TOKEN_RE.findall(haystack)
    best_pb: PlaybookSpec | None = None
    best_score = 0

    for pb_id in sorted(playbooks.keys()):
        pb = playbooks[pb_id]
        score = sum(1 for kw in pb.keywords if _keyword_matches(kw, haystack, tokens))
        if score > best_score:
            best_score = score
            best_pb = pb

    return best_pb if best_pb is not None else build_default_playbook()
