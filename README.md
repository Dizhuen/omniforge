# OmniForge Core (Lean v1.0 — Phase 1 + Phase 2 + Phase 2.5 Stabilization)

Прагматичная исполняющая среда для ИИ-агентов поверх **Blender 5.3.1** (`bpy==5.3.1`).

## Реализованные компоненты

### Ядро и изоляция
- **`omniforge_core/compat/compat_53.py`** — слой совместимости Blender 5.3.1 (`use_scripts=False`, `compositor_device='CPU'`, `CompositorNodeOutputFile` mute, атомарное сохранение сжатых `.blend`, `orphans_purge`, `exit_pre`).
- **`omniforge_core/kernel/`** — контракт картриджа Tier 0 и 4 сокета (`mesh`, `collection`, `data_table`, `export_bundle`), append-only слияние (`merge.py`), атомарные снапшоты и гарантированный откат при провале шага (`snapshot.py`, `runner.py`), безопасная обрезка контекста Stage 1 / Stage 2 (`context_builder.py`), `vm_strict_mode` для маршрутизации `gpu_host`.
- **`omniforge_core/sandbox/`** — эфемерный headless-воркер (`worker.py`): процессная изоляция (таймаут, PGID-вотчдог `VmRSS`, `use_scripts=False`, `TMPDIR` на Workspace) + опциональный Linux-режим `use_bwrap=True` (`bubblewrap --unshare-net`); `wheel_sandbox.py` с fail-closed проверкой `expected_sha256`; генератор `.forge/job_manifest.json` (`job_manifest.py`).

### QA, визуальный цикл и модульность
- **`omniforge_core/qa/checks.py`** — технические и пространственные QA-проверки (`SpatialQAConfig`: мировые AABB включая Collection Instancing, детектор пересечений `clipping`, проверка опоры `floating`/`sunken`, проверка материалов `missing_material`).
- **`omniforge_core/qa/render_inspect.py`, `vlm_critic.py`, `contact_sheet.py`** — `render_inspect` (`orbit_4view`, `top_down`, `hero_shot`), базовый пиксельный санити-чек `heuristic_visual_critic`, HTTP-провайдер `OpenAICompatibleVLMCritic` (`urllib.request`), `FileBackedVLMCritic`, сборка контакт-шитов и `.forge/approval_gate.json`.
- **`omniforge_core/kernel/geonodes.py` и `asset_library.py`** — Geometry Nodes (`GeometryNodeTree`) и честный Collection Instancing (`EMPTY` с `instance_type='COLLECTION'` без дублирования мешей) + матричный режим `realize=True`.
- **`omniforge_core/ui/panel_host.py`** — панель Blender с mtime-кэшем JSON (`JSONFileCache`), кнопками `Approve`/`Reject` для Approval Gate, снапшотами, откатом и `orphans_purge`.

## Запуск тестов
```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python bpy==5.3.1 pytest
.venv/bin/pytest -vv -rs
```
