# Way Agent

Way Agent is a PyQt6 desktop chat agent with configurable LLM providers, local conversation storage, editable persona files, date context injection, and a simple Baidu-backed search action.
Project skills are loaded from Markdown files under `src/skills/`, using a concise catalog plus on-demand detailed instructions.

## Project Layout

- `src/` - runtime code, default config, and agent prompt files
- `src/skills/` - file-defined agent skills
- `tests/` - unit tests
- `WayAgent.spec` - PyInstaller macOS packaging config
- `WayAgent.icns` - macOS app icon
- `requirements.txt` - Python dependencies

Generated packaging outputs (`build/`, `dist/`, DMG files), runtime conversations, caches, and local system files are ignored by Git.

## Run From Source

```bash
pip install -r requirements.txt
python src/gui_main.py
```

Configure API keys from the app settings or by editing the local `src/config.yaml`.

## Test

```bash
python -m unittest discover -s tests -v
```

## Package macOS App

```bash
python -m PyInstaller --noconfirm WayAgent.spec
```

To create a drag-install DMG, copy `dist/WayAgent.app` into a staging folder with an `Applications -> /Applications` symlink, then create a compressed image with `hdiutil create`.
