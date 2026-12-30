"""Core data contracts: universal sockets, Tier 0/1 cartridge manifest, and StepContext."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

UNIVERSAL_SOCKETS = frozenset({"mesh", "collection", "data_table", "export_bundle", "armature"})
VALID_COMPUTE_CLASSES = frozenset({"interactive_fast", "batch_cpu", "gpu_heavy"})
VALID_EXECUTION_MODES = frozenset({"parallel_dag", "sequential_stateful"})
VALID_FORGE_ROLES = frozenset({"render_primary", "collision_proxy", "helper"})
VALID_QA_PROFILES = frozenset({"default", "existing_asset_mutation", "rig_animation", "rig_static", "simulation_bake"})

DEFAULT_COMPUTE_CLASS = "interactive_fast"
DEFAULT_EXECUTION_MODE = "parallel_dag"
DEFAULT_QA_PROFILE = "default"
OWNED_COLLECTION_PREFIX = "forge::step::"

_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_\-]{0,63}$")
_ENTRYPOINT_RE = re.compile(r"^[a-zA-Z0-9_./\-]+\.py:[a-zA-Z_][a-zA-Z0-9_]*$")


class ContractError(ValueError):
    """Raised when a cartridge manifest or input payload violates Tier 0/1 rules."""


@dataclass(frozen=True)
class InputSpec:
    name: str
    type: str
    default: Any = None
    min: float | int | None = None
    max: float | int | None = None
    choices: tuple[Any, ...] | None = None

    def coerce_and_validate(self, value: Any) -> Any:
        val = self.default if value is None else value
        if val is None:
            raise ContractError(f"Missing required input {self.name!r}")

        if self.type == "int":
            if isinstance(val, bool) or not isinstance(val, int):
                raise ContractError(f"Input {self.name!r} must be int, got {type(val).__name__}")
        elif self.type == "float":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ContractError(f"Input {self.name!r} must be float, got {type(val).__name__}")
            val = float(val)
        elif self.type == "str":
            if not isinstance(val, str):
                raise ContractError(f"Input {self.name!r} must be str, got {type(val).__name__}")
        elif self.type == "bool":
            if not isinstance(val, bool):
                raise ContractError(f"Input {self.name!r} must be bool, got {type(val).__name__}")
        elif self.type in ("list", "dict"):
            expected = list if self.type == "list" else dict
            if not isinstance(val, expected):
                raise ContractError(f"Input {self.name!r} must be {self.type}, got {type(val).__name__}")
        else:
            raise ContractError(f"Unsupported input type {self.type!r} for {self.name!r}")

        if self.min is not None and val < self.min:
            raise ContractError(f"Input {self.name!r}={val} < min {self.min}")
        if self.max is not None and val > self.max:
            raise ContractError(f"Input {self.name!r}={val} > max {self.max}")
        if self.choices is not None and val not in self.choices:
            raise ContractError(f"Input {self.name!r}={val!r} not in choices {self.choices}")
        return val


@dataclass(frozen=True)
class CartridgeContract:
    """Tier 0/1 cartridge contract with automatic kernel defaults."""

    id: str
    entrypoint: str
    inputs: dict[str, InputSpec]
    output_socket: str
    compute_class: str = DEFAULT_COMPUTE_CLASS
    execution_mode: str = DEFAULT_EXECUTION_MODE
    owned_collection: str = ""
    description: str = ""
    printable_cad: bool = False
    target_refs: tuple[str, ...] = ()
    qa_profile: str = DEFAULT_QA_PROFILE
    cartridge_dir: Path | None = None

    @property
    def module_file(self) -> str:
        return self.entrypoint.split(":", 1)[0]

    @property
    def function_name(self) -> str:
        return self.entrypoint.split(":", 1)[1]

    def resolve_inputs(self, raw_params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = dict(raw_params or {})
        unknown = set(params.keys()) - set(self.inputs.keys())
        if unknown:
            raise ContractError(f"Unknown inputs for {self.id!r}: {sorted(unknown)}")
        return {
            name: spec.coerce_and_validate(params.get(name))
            for name, spec in self.inputs.items()
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "entrypoint": self.entrypoint,
            "inputs": {
                k: {
                    "type": s.type,
                    **({"min": s.min} if s.min is not None else {}),
                    **({"max": s.max} if s.max is not None else {}),
                    **({"default": s.default} if s.default is not None else {}),
                    **({"choices": list(s.choices)} if s.choices is not None else {}),
                }
                for k, s in self.inputs.items()
            },
            "output_socket": self.output_socket,
            "compute_class": self.compute_class,
            "execution_mode": self.execution_mode,
            "owned_collection": self.owned_collection,
            "description": self.description,
            "printable_cad": self.printable_cad,
            "target_refs": list(self.target_refs),
            "qa_profile": self.qa_profile,
        }


def parse_cartridge_contract(
    data: dict[str, Any],
    *,
    cartridge_dir: Path | None = None,
) -> CartridgeContract:
    """Validate Tier 0/1 required fields and populate kernel defaults."""
    required = ("id", "entrypoint", "inputs", "output_socket")
    missing = [k for k in required if k not in data]
    if missing:
        raise ContractError(f"Missing required Tier 0 fields: {missing}")

    cid = str(data["id"])
    if not _ID_RE.match(cid):
        raise ContractError(f"Invalid cartridge id: {cid!r}")

    entrypoint = str(data["entrypoint"])
    if not _ENTRYPOINT_RE.match(entrypoint):
        raise ContractError(
            f"Invalid entrypoint {entrypoint!r}; expected '<file>.py:<func>'"
        )

    output_socket = str(data["output_socket"])
    if output_socket not in UNIVERSAL_SOCKETS:
        raise ContractError(
            f"Invalid output_socket {output_socket!r}; expected one of {sorted(UNIVERSAL_SOCKETS)}"
        )

    raw_inputs = data["inputs"]
    if not isinstance(raw_inputs, dict):
        raise ContractError("'inputs' must be an object mapping param names to specs")

    inputs: dict[str, InputSpec] = {}
    for pname, spec in raw_inputs.items():
        if not isinstance(spec, dict) or "type" not in spec:
            raise ContractError(f"Input spec for {pname!r} must be a dict with 'type'")
        choices = tuple(spec["choices"]) if "choices" in spec and spec["choices"] is not None else None
        inputs[pname] = InputSpec(
            name=pname,
            type=str(spec["type"]),
            default=spec.get("default"),
            min=spec.get("min"),
            max=spec.get("max"),
            choices=choices,
        )

    compute_class = str(data.get("compute_class", DEFAULT_COMPUTE_CLASS))
    if compute_class not in VALID_COMPUTE_CLASSES:
        raise ContractError(f"Invalid compute_class: {compute_class!r}")

    execution_mode = str(data.get("execution_mode", DEFAULT_EXECUTION_MODE))
    if execution_mode not in VALID_EXECUTION_MODES:
        raise ContractError(f"Invalid execution_mode: {execution_mode!r}")

    raw_target_refs = data.get("target_refs", [])
    if not isinstance(raw_target_refs, list) or any(not isinstance(r, str) or not r.strip() for r in raw_target_refs):
        raise ContractError("'target_refs' must be a list of non-empty object name strings")
    target_refs = tuple(r.strip() for r in raw_target_refs)

    qa_profile = str(data.get("qa_profile", DEFAULT_QA_PROFILE))
    if qa_profile not in VALID_QA_PROFILES:
        raise ContractError(
            f"Invalid qa_profile {qa_profile!r}; expected one of {sorted(VALID_QA_PROFILES)}"
        )

    owned_collection = str(data.get("owned_collection") or f"{OWNED_COLLECTION_PREFIX}{cid}")

    return CartridgeContract(
        id=cid,
        entrypoint=entrypoint,
        inputs=inputs,
        output_socket=output_socket,
        compute_class=compute_class,
        execution_mode=execution_mode,
        owned_collection=owned_collection,
        description=str(data.get("description", "")),
        printable_cad=bool(data.get("printable_cad", False)),
        target_refs=target_refs,
        qa_profile=qa_profile,
        cartridge_dir=cartridge_dir,
    )


def load_cartridge_contract(path: str | Path) -> CartridgeContract:
    p = Path(path)
    if p.is_dir():
        p = p / "cartridge.json"
    if not p.is_file():
        raise FileNotFoundError(f"Cartridge manifest not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    return parse_cartridge_contract(raw, cartridge_dir=p.parent.resolve())


@dataclass
class StepContext:
    """Execution context injected into every cartridge build(ctx, params) call."""

    step_id: str
    owned_collection_name: str
    export_dir: Path
    seed: int = 0
    scene_metadata: dict[str, Any] = field(default_factory=dict)
    target_refs: tuple[str, ...] = ()
    _collection: Any = None

    def rng(self, seed: int | None = None) -> random.Random:
        """Return a deterministic PRNG scoped to this step."""
        effective_seed = self.seed if seed is None else int(seed)
        return random.Random(f"{self.step_id}:{effective_seed}")

    @property
    def collection(self):
        """Return the isolated Blender collection owned by this step."""
        return self._collection

    def set_forge_role(self, obj, role: str = "render_primary") -> None:
        """Tag a Blender object with a valid forge_role custom property."""
        if role not in VALID_FORGE_ROLES:
            raise ValueError(f"Invalid forge_role {role!r}; expected one of {sorted(VALID_FORGE_ROLES)}")
        obj["forge_role"] = role
        if role in ("collision_proxy", "helper"):
            obj.hide_render = True
        else:
            obj.hide_render = False
