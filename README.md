# OmniForge Core (Lean v1.0 — Phase 1 + Phase 2)

Прагматичная исполняющая среда для ИИ-агентов поверх **Blender 5.3.1** (`bpy==5.3.1`).

## Реализованные компоненты

### Phase 1 — Ядро и изоляция
- **`omniforge_core/compat/compat_53.py`** — слой совместимости Blender 5.3.1 (`use_scripts=False`, `compositor_device='CPU'`, `CompositorNodeOutputFile` mute, атомарное сохранение сжатых `.blend`, `orphans_purge`, `exit_pre`).
- **`omniforge_core/kernel/`** — контракт картриджа Tier 0 и 4 универсальных сокета (`mesh`, `collection`, `data_table`, `export_bundle`), append-only слияние коллекций (`merge.py`), атомарные снапшоты и откат (`snapshot.py`), сборщик контекста Stage 1 / Stage 2 (`context_builder.py`), DAG-раннер с `max_concurrent_heavy_workers = 1` и Circuit Breaker до 3 попыток (`runner.py`).
- **`omniforge_core/sandbox/`** — эфемерный headless-воркер с таймаутом и мониторингом `VmRSS` (`worker.py`), `wheel_sandbox.py`, генератор `.forge/job_manifest.json` (`job_manifest.py`).
- **`omniforge_core/qa/`** — технические QA-проверки всех 4 сокетов (`checks.py`) и `render_inspect.py` (`orbit_4view`, `top_down`, `hero_shot`, Workbench / Cycles CPU).

### Phase 2 — Визуальный цикл и модульность
- **`omniforge_core/qa/vlm_critic.py` и `contact_sheet.py`** — протокол VLM-критики по рендерам, авто-ремонт через Circuit Breaker, сборка превью-листов и единый Approval Gate (`.forge/approval_gate.json`).
- **`omniforge_core/kernel/geonodes.py` и `asset_library.py`** — Geometry Nodes (`GeometryNodeTree`, grid-инстансинг и реализация) и Asset Library (`asset_mark`, китбашинг модульных ассетов).
- **`omniforge_core/ui/panel_host.py`** — панель Blender с отображением `job_manifest.json`, статуса Approval Gate, снапшотами, откатом и `orphans_purge`.
- **`library/`** — индекс `index.json` и 6 проверенных картриджей (`wooden_crate_v1`, `street_lamp_v1`, `modular_building_v1`, `bom_manifest_v1`, `glb_export_v1`, `district_layout_v1`).

## Запуск тестов
```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python bpy==5.3.1 pytest
.venv/bin/pytest -v
```
