"""Pure-AST & tomllib static introspector, Zip-Slip guard, and Blender 5.3.1 auto-patcher for quarantined extensions."""

from __future__ import annotations

import ast
import re
import shutil
import tempfile
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PROPERTY_TYPES = {
    "BoolProperty",
    "BoolVectorProperty",
    "IntProperty",
    "IntVectorProperty",
    "FloatProperty",
    "FloatVectorProperty",
    "StringProperty",
    "EnumProperty",
    "PointerProperty",
    "CollectionProperty",
}

_PROP_KW_KEYS = {
    "name",
    "description",
    "default",
    "min",
    "max",
    "soft_min",
    "soft_max",
    "step",
    "precision",
    "subtype",
    "unit",
    "size",
    "items",
    "options",
}

_VIEWPORT_ATTRS = {"region_3d", "space_data", "SpaceView3D"}
_VIEWPORT_MODULES = {"blf", "gpu"}
_NETWORK_MODULES = {"subprocess", "urllib", "http", "socket", "requests", "ftplib", "smtplib"}


class ExtensionSecurityError(RuntimeError):
    """Raised when an extension archive violates Zip-Slip or symlink extraction safety rules."""


@dataclass(frozen=True)
class OperatorSchema:
    """Statically extracted schema for a bpy.types.Operator subclass."""

    bl_idname: str
    class_name: str
    bl_label: str
    file_path: str
    properties: dict[str, dict[str, Any]]
    has_modal: bool
    has_invoke: bool
    has_execute: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "bl_idname": self.bl_idname,
            "class_name": self.class_name,
            "bl_label": self.bl_label,
            "file_path": self.file_path,
            "properties": dict(self.properties),
            "has_modal": bool(self.has_modal),
            "has_invoke": bool(self.has_invoke),
            "has_execute": bool(self.has_execute),
        }


@dataclass(frozen=True)
class RedFlag:
    """Static compatibility or security finding discovered during AST inspection."""

    code: str
    severity: str
    file_path: str
    line: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "file_path": self.file_path,
            "line": int(self.line),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ExtensionInspectionReport:
    """Complete pure-AST inspection report for a Blender extension archive."""

    zip_path: str
    ext_id: str
    name: str
    version: str
    blender_version_min: str
    blender_version_max: str | None
    metadata_source: str
    operators: tuple[OperatorSchema, ...]
    red_flags: tuple[RedFlag, ...]
    verdict: str
    python_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "zip_path": self.zip_path,
            "ext_id": self.ext_id,
            "name": self.name,
            "version": self.version,
            "blender_version_min": self.blender_version_min,
            "blender_version_max": self.blender_version_max,
            "metadata_source": self.metadata_source,
            "operators": [op.to_dict() for op in self.operators],
            "red_flags": [rf.to_dict() for rf in self.red_flags],
            "verdict": self.verdict,
            "python_files": list(self.python_files),
        }


def safe_extract_zip(zip_path: str | Path, dest_dir: str | Path) -> Path:
    """Extract a ZIP archive into dest_dir while strictly blocking Zip-Slip traversal and symlinks."""
    src = Path(zip_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Extension ZIP not found: {src}")

    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(src, "r") as zf:
        for info in zf.infolist():
            raw_name = info.filename
            if not raw_name:
                continue

            # Reject symlinks stored in ZIP external attributes (Unix S_IFLNK = 0o120000)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ExtensionSecurityError(
                    f"Zip-Slip / symlink entry blocked in '{src.name}': {raw_name!r}"
                )

            normalized = raw_name.replace("\\", "/")
            if normalized.startswith("/") or re.match(r"^[a-zA-Z]:", normalized):
                raise ExtensionSecurityError(
                    f"Absolute path entry blocked in '{src.name}': {raw_name!r}"
                )

            parts = [p for p in normalized.split("/") if p not in ("", ".")]
            if any(p == ".." for p in parts):
                raise ExtensionSecurityError(
                    f"Zip-Slip traversal entry ('..') blocked in '{src.name}': {raw_name!r}"
                )

            target = (dest_root / Path(*parts)).resolve() if parts else dest_root
            if target != dest_root and not target.is_relative_to(dest_root):
                raise ExtensionSecurityError(
                    f"Zip-Slip escape blocked in '{src.name}': {raw_name!r} -> {target}"
                )

            if info.is_dir() or raw_name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as in_fh, target.open("wb") as out_fh:
                    shutil.copyfileobj(in_fh, out_fh)

    return dest_root


def _safe_literal(node: ast.AST | None) -> Any:
    if node is None:
        return None
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return None


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _is_operator_base(base: ast.AST) -> bool:
    name = _dotted_name(base)
    return name == "Operator" or name.endswith(".Operator")


def _extract_property_call(call: ast.Call) -> dict[str, Any] | None:
    func_name = _dotted_name(call.func)
    short = func_name.rsplit(".", 1)[-1] if func_name else ""
    if short not in _PROPERTY_TYPES:
        return None
    meta: dict[str, Any] = {"type": short}
    for kw in call.keywords:
        if kw.arg and kw.arg in _PROP_KW_KEYS:
            val = _safe_literal(kw.value)
            if val is not None:
                meta[kw.arg] = val
    return meta


def _extract_metadata(unpacked_dir: Path, py_files: list[Path]) -> tuple[dict[str, Any], str]:
    manifests = sorted(unpacked_dir.rglob("blender_manifest.toml"), key=lambda p: (len(p.parts), str(p)))
    if manifests:
        data = tomllib.loads(manifests[0].read_text(encoding="utf-8"))
        return (
            {
                "ext_id": str(data.get("id") or unpacked_dir.name),
                "name": str(data.get("name") or data.get("id") or unpacked_dir.name),
                "version": str(data.get("version") or "0.0.0"),
                "blender_version_min": str(data.get("blender_version_min") or "0.0.0"),
                "blender_version_max": (
                    str(data["blender_version_max"]) if data.get("blender_version_max") else None
                ),
            },
            "blender_manifest.toml",
        )

    # Fallback: parse bl_info dict via ast.literal_eval without importing/executing code
    candidates = sorted(
        py_files,
        key=lambda p: (0 if p.name == "__init__.py" else 1, len(p.parts), str(p)),
    )
    for py_path in candidates:
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8", errors="replace"), filename=str(py_path))
        except SyntaxError:
            continue
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id == "bl_info":
                        val = _safe_literal(stmt.value)
                        if isinstance(val, dict):
                            ver = val.get("version", (0, 0, 0))
                            ver_str = ".".join(str(x) for x in ver) if isinstance(ver, (tuple, list)) else str(ver)
                            bver = val.get("blender", (0, 0, 0))
                            bver_str = (
                                ".".join(str(x) for x in bver)
                                if isinstance(bver, (tuple, list))
                                else str(bver)
                            )
                            name = str(val.get("name") or py_path.parent.name or py_path.stem)
                            ext_id = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_") or "addon"
                            return (
                                {
                                    "ext_id": ext_id,
                                    "name": name,
                                    "version": ver_str,
                                    "blender_version_min": bver_str,
                                    "blender_version_max": None,
                                },
                                "bl_info",
                            )

    return (
        {
            "ext_id": unpacked_dir.name,
            "name": unpacked_dir.name,
            "version": "0.0.0",
            "blender_version_min": "0.0.0",
            "blender_version_max": None,
        },
        "unknown",
    )


def _is_use_nodes_true_assign(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        if (
            isinstance(target, ast.Attribute)
            and target.attr == "use_nodes"
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
        ):
            return True
    if isinstance(node, ast.AnnAssign):
        if (
            isinstance(node.target, ast.Attribute)
            and node.target.attr == "use_nodes"
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
        ):
            return True
    return False


def _inspect_python_file(py_path: Path, rel_path: str) -> tuple[list[OperatorSchema], list[RedFlag]]:
    source = py_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        return [], [
            RedFlag(
                code="SYNTAX_ERROR",
                severity="error",
                file_path=rel_path,
                line=int(exc.lineno or 1),
                detail=f"Python syntax error: {exc.msg}",
            )
        ]

    operators: list[OperatorSchema] = []
    red_flags: list[RedFlag] = []

    # 1. Extract Operator subclasses and their properties/methods
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any(_is_operator_base(b) for b in node.bases):
            bl_idname = ""
            bl_label = node.name
            props: dict[str, dict[str, Any]] = {}
            has_modal = False
            has_invoke = False
            has_execute = False

            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            if target.id == "bl_idname":
                                v = _safe_literal(stmt.value)
                                if isinstance(v, str):
                                    bl_idname = v
                            elif target.id == "bl_label":
                                v = _safe_literal(stmt.value)
                                if isinstance(v, str):
                                    bl_label = v
                            elif isinstance(stmt.value, ast.Call):
                                prop_meta = _extract_property_call(stmt.value)
                                if prop_meta is not None:
                                    props[target.id] = prop_meta
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    if isinstance(stmt.annotation, ast.Call):
                        prop_meta = _extract_property_call(stmt.annotation)
                        if prop_meta is not None:
                            props[stmt.target.id] = prop_meta
                    elif isinstance(stmt.value, ast.Call):
                        prop_meta = _extract_property_call(stmt.value)
                        if prop_meta is not None:
                            props[stmt.target.id] = prop_meta
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if stmt.name == "modal":
                        has_modal = True
                        red_flags.append(
                            RedFlag(
                                code="GUI_MODAL_OPERATOR",
                                severity="critical",
                                file_path=rel_path,
                                line=int(stmt.lineno),
                                detail=f"Operator '{bl_idname or node.name}' defines modal() loop requiring interactive UI events",
                            )
                        )
                    elif stmt.name == "invoke":
                        has_invoke = True
                    elif stmt.name == "execute":
                        has_execute = True

            operators.append(
                OperatorSchema(
                    bl_idname=bl_idname or f"unknown.{node.name.lower()}",
                    class_name=node.name,
                    bl_label=bl_label,
                    file_path=rel_path,
                    properties=props,
                    has_modal=has_modal,
                    has_invoke=has_invoke,
                    has_execute=has_execute,
                )
            )

    # 2. Walk full AST for the 5 red flags
    for node in ast.walk(tree):
        # DEPRECATED_53_USE_NODES
        if _is_use_nodes_true_assign(node):
            red_flags.append(
                RedFlag(
                    code="DEPRECATED_53_USE_NODES",
                    severity="warning",
                    file_path=rel_path,
                    line=int(getattr(node, "lineno", 1)),
                    detail="Deprecated in Blender 5.x: explicit '.use_nodes = True' assignment",
                )
            )

        # GUI_MODAL_OPERATOR via modal_handler_add
        if isinstance(node, ast.Call):
            fname = _dotted_name(node.func)
            if fname.endswith("modal_handler_add"):
                red_flags.append(
                    RedFlag(
                        code="GUI_MODAL_OPERATOR",
                        severity="critical",
                        file_path=rel_path,
                        line=int(node.lineno),
                        detail=f"Calls '{fname}' requiring interactive window manager modal loop",
                    )
                )
            elif fname.startswith("bpy.ops.view3d.") or ".ops.view3d." in fname:
                red_flags.append(
                    RedFlag(
                        code="GUI_VIEWPORT_CONTEXT",
                        severity="warning",
                        file_path=rel_path,
                        line=int(node.lineno),
                        detail=f"Calls viewport-bound operator '{fname}'",
                    )
                )
            elif fname in ("os.system", "os.popen"):
                red_flags.append(
                    RedFlag(
                        code="NETWORK_OR_SUBPROCESS",
                        severity="warning",
                        file_path=rel_path,
                        line=int(node.lineno),
                        detail=f"Calls external process API '{fname}'",
                    )
                )

        # GUI_VIEWPORT_CONTEXT & LEGACY_ACTION_FCURVES on attributes
        if isinstance(node, ast.Attribute):
            attr = node.attr
            dotted = _dotted_name(node)
            if attr in _VIEWPORT_ATTRS or dotted.endswith("area.type") or dotted.endswith("gpu.shader"):
                red_flags.append(
                    RedFlag(
                        code="GUI_VIEWPORT_CONTEXT",
                        severity="warning",
                        file_path=rel_path,
                        line=int(node.lineno),
                        detail=f"Accesses viewport/UI context attribute '{dotted or attr}'",
                    )
                )
            elif attr == "fcurves":
                red_flags.append(
                    RedFlag(
                        code="LEGACY_ACTION_FCURVES",
                        severity="warning",
                        file_path=rel_path,
                        line=int(node.lineno),
                        detail=f"Accesses legacy Action.fcurves API ('{dotted or attr}'); Blender 5.x requires layered Action channelbags",
                    )
                )

        # Imports: GUI_VIEWPORT_CONTEXT (blf/gpu) and NETWORK_OR_SUBPROCESS
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in _VIEWPORT_MODULES:
                    red_flags.append(
                        RedFlag(
                            code="GUI_VIEWPORT_CONTEXT",
                            severity="warning",
                            file_path=rel_path,
                            line=int(node.lineno),
                            detail=f"Imports viewport rendering module '{alias.name}'",
                        )
                    )
                if top in _NETWORK_MODULES:
                    red_flags.append(
                        RedFlag(
                            code="NETWORK_OR_SUBPROCESS",
                            severity="warning",
                            file_path=rel_path,
                            line=int(node.lineno),
                            detail=f"Imports network/subprocess module '{alias.name}'",
                        )
                    )
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in _VIEWPORT_MODULES:
                red_flags.append(
                    RedFlag(
                        code="GUI_VIEWPORT_CONTEXT",
                        severity="warning",
                        file_path=rel_path,
                        line=int(node.lineno),
                        detail=f"Imports viewport rendering module '{node.module}'",
                    )
                )
            if top in _NETWORK_MODULES:
                red_flags.append(
                    RedFlag(
                        code="NETWORK_OR_SUBPROCESS",
                        severity="warning",
                        file_path=rel_path,
                        line=int(node.lineno),
                        detail=f"Imports network/subprocess module '{node.module}'",
                    )
                )

    return operators, red_flags


def _compute_verdict(operators: list[OperatorSchema], red_flags: list[RedFlag]) -> str:
    codes = {rf.code for rf in red_flags}
    if "GUI_MODAL_OPERATOR" in codes:
        return "GUI_BOUND_EXTRACT_MATH_ONLY"
    if operators and all(op.has_modal for op in operators):
        return "GUI_BOUND_EXTRACT_MATH_ONLY"
    if codes & {
        "DEPRECATED_53_USE_NODES",
        "LEGACY_ACTION_FCURVES",
        "GUI_VIEWPORT_CONTEXT",
        "NETWORK_OR_SUBPROCESS",
        "SYNTAX_ERROR",
    }:
        return "NEEDS_PATCH_OR_OVERRIDE"
    return "HEADLESS_READY"


def introspect_extension_zip(
    zip_path: str | Path,
    *,
    unpack_dir: str | Path | None = None,
) -> ExtensionInspectionReport:
    """Safely unpack and statically inspect a Blender extension ZIP using pure AST + tomllib (zero import/exec)."""
    src = Path(zip_path).resolve()
    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if unpack_dir is None:
            temp_ctx = tempfile.TemporaryDirectory(prefix="omniforge_ext_inspect_")
            target_dir = Path(temp_ctx.name)
        else:
            target_dir = Path(unpack_dir).resolve()

        safe_extract_zip(src, target_dir)

        py_files = sorted(
            p for p in target_dir.rglob("*.py") if "__pycache__" not in p.parts
        )
        meta, meta_source = _extract_metadata(target_dir, py_files)

        all_operators: list[OperatorSchema] = []
        all_flags: list[RedFlag] = []
        rel_py_files: list[str] = []

        for py_path in py_files:
            rel = py_path.relative_to(target_dir).as_posix()
            rel_py_files.append(rel)
            ops, flags = _inspect_python_file(py_path, rel)
            all_operators.extend(ops)
            all_flags.extend(flags)

        # Deduplicate identical red flags (code, file, line)
        seen_flags: set[tuple[str, str, int, str]] = set()
        dedup_flags: list[RedFlag] = []
        for rf in all_flags:
            key = (rf.code, rf.file_path, rf.line, rf.detail)
            if key not in seen_flags:
                seen_flags.add(key)
                dedup_flags.append(rf)

        verdict = _compute_verdict(all_operators, dedup_flags)
        return ExtensionInspectionReport(
            zip_path=str(src),
            ext_id=meta["ext_id"],
            name=meta["name"],
            version=meta["version"],
            blender_version_min=meta["blender_version_min"],
            blender_version_max=meta["blender_version_max"],
            metadata_source=meta_source,
            operators=tuple(all_operators),
            red_flags=tuple(dedup_flags),
            verdict=verdict,
            python_files=tuple(rel_py_files),
        )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def _line_byte_starts(source_bytes: bytes) -> list[int]:
    """Return 0-indexed UTF-8 byte start offsets for each 1-indexed line in source_bytes."""
    starts: list[int] = [0]
    for raw_line in source_bytes.splitlines(keepends=True):
        starts.append(starts[-1] + len(raw_line))
    return starts


def patch_quarantined_extension_for_53(unpacked_dir: str | Path) -> dict[str, Any]:
    """Safely patch deprecated `<expr>.use_nodes = True` assignments in an unpacked quarantined extension.

    Replaces the exact UTF-8 byte span `(lineno, col_offset) .. (end_lineno, end_col_offset)` of each
    matched `Assign`/`AnnAssign` AST node with `pass`, preserving surrounding single-line suites
    (`if d.get('a:b'): ...`), semicolon-separated statements (`a = 1; ...`), UTF-8/Cyrillic prefixes,
    indentation, paired `else:` blocks, and multi-line statement spans, then verifies with `ast.parse`.
    """
    root = Path(unpacked_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Unpacked extension directory not found: {root}")

    patched_files: list[str] = []
    patches_applied = 0

    for py_path in sorted(root.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        source = py_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(py_path))
        except SyntaxError:
            continue

        source_bytes = source.encode("utf-8")
        line_starts = _line_byte_starts(source_bytes)
        num_lines = len(line_starts) - 1

        spans: list[tuple[int, int]] = []
        for node in ast.walk(tree):
            if _is_use_nodes_true_assign(node):
                lineno = getattr(node, "lineno", None)
                end_lineno = getattr(node, "end_lineno", None)
                col_offset = getattr(node, "col_offset", None)
                end_col_offset = getattr(node, "end_col_offset", None)
                if (
                    isinstance(lineno, int)
                    and isinstance(end_lineno, int)
                    and isinstance(col_offset, int)
                    and isinstance(end_col_offset, int)
                    and 1 <= lineno <= num_lines
                    and lineno <= end_lineno <= num_lines
                ):
                    start_byte = line_starts[lineno - 1] + col_offset
                    end_byte = line_starts[end_lineno - 1] + end_col_offset
                    if 0 <= start_byte < end_byte <= len(source_bytes):
                        spans.append((start_byte, end_byte))

        if not spans:
            continue

        # Apply from right to left (highest byte offset first) so earlier offsets remain exact
        spans.sort(key=lambda s: (s[0], s[1]), reverse=True)
        buf = bytearray(source_bytes)
        prev_start = len(buf) + 1
        file_patches = 0
        for start_byte, end_byte in spans:
            if end_byte > prev_start:
                continue
            buf[start_byte:end_byte] = b"pass"
            prev_start = start_byte
            file_patches += 1

        if file_patches > 0:
            new_source = buf.decode("utf-8")
            ast.parse(new_source, filename=str(py_path))
            py_path.write_text(new_source, encoding="utf-8")
            patched_files.append(py_path.relative_to(root).as_posix())
            patches_applied += file_patches

    return {
        "unpacked_dir": str(root),
        "patched_files": patched_files,
        "patches_applied": int(patches_applied),
    }
