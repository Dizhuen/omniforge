# OmniForge Core (Lean v1.0 — Phase 1)

Прагматичная исполняющая среда для ИИ-агентов поверх **Blender 5.3.1** (`bpy==5.3.1`).

## Реализованные компоненты (Phase 1)
- **`omniforge_core/compat/compat_53.py`** — слой совместимости Blender 5.3.1 (`use_scripts=False`, `compositor_device='CPU'`, `CompositorNodeOutputFile` mute, атомарное сохранение сжатых `.blend`, `orphans_purge`, `exit_pre`).
- **`omniforge_core/kernel/`** — контракт картриджа Tier 0 и 4 универсальных сокета (`mesh`, `collection`, `data_table`, `export_bundle`), append-only слияние коллекций (`merge.py`), атомарные снапшоты и откат (`snapshot.py`), сборщик контекста Stage 1 / Stage 2 (`context_builder.py`), DAG-раннер с семафором `max_concurrent_heavy_workers = 1` и Circuit Breaker до 3 попыток (`runner.py`).
- **`omniforge_core/sandbox/`** — эфемерный headless-воркер с таймаутом и мониторингом `VmRSS` (`worker.py`), изолированный запуск сторонних пакетов (`wheel_sandbox.py`), генератор `.forge/job_manifest.json` (`job_manifest.py`).
- **`omniforge_core/qa/`** — автоматические геометрические/файловые QA-проверки всех 4 сокетов (`checks.py`) и `render_inspect.py` (Workbench / Cycles CPU, скрытие `collision_proxy`/`helper`, глушение `CompositorNodeOutputFile`).
- **`omniforge_core/ui/panel_host.py`** — базовая UI-панель Blender для снапшотов, отката и просмотра коллекций шагов.
- **`library/`** — индекс `index.json` и 5 проверенных картриджей (`wooden_crate_v1`, `street_lamp_v1`, `modular_building_v1`, `bom_manifest_v1`, `glb_export_v1`).

## Запуск тестов
```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python bpy==5.3.1 pytest
.venv/bin/pytest -v
```
