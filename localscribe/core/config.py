"""Single place that loads config and resolves secrets/paths, branching by run mode.

Two modes, never mixed:
  - "cli": project-root config.yaml + .env / environment for keys. Paths resolve
    relative to the project root. This is exactly how the terminal app has always
    worked — unchanged.
  - "gui": ~/Library/Application Support/LocalScribe/config.yaml (created from a
    template on first run). API keys come from the macOS Keychain. Paths resolve
    relative to that support dir, and the Swift helper is found inside the .app bundle.

The rest of core only ever receives the resolved config dict; it never needs to know
which mode produced it.
"""
import os
import shutil
import sys
from pathlib import Path

import yaml

APP_NAME = "LocalScribe"
KEYRING_SERVICE = "LocalScribe"
HELPER_NAME = "audio_capture"


def is_frozen() -> bool:
    """True when running inside a py2app/PyInstaller bundle."""
    return getattr(sys, "frozen", False) or hasattr(sys, "_MEIPASS")


def default_source() -> str:
    return "gui" if is_frozen() else "cli"


def project_root() -> Path:
    # core/config.py -> core -> localscribe(pkg) -> repo root
    return Path(__file__).resolve().parents[2]


def bundle_resources() -> Path:
    """Directory holding bundled resources (Swift helper, default config)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    # py2app: <App>.app/Contents/MacOS/<exe> -> ../Resources
    return Path(sys.executable).resolve().parent.parent / "Resources"


def app_support_dir() -> Path:
    return Path.home() / "Library" / "Application Support" / APP_NAME


def resource_path(name: str) -> Path:
    """Locate a bundled resource (icons, etc.): in the .app it's under Resources,
    in dev it's at the project root."""
    base = bundle_resources() if is_frozen() else project_root()
    return base / name


def _resolve_helper(config: dict) -> str:
    hp = config["audio"]["helper_path"]
    if os.path.isabs(hp):
        return hp
    if is_frozen():
        return str((bundle_resources() / Path(hp).name).resolve())
    return str((project_root() / hp).resolve())


def _resolve_recordings(config: dict, source: str) -> str:
    rd = os.path.expanduser(config["audio"].get("recordings_dir", "./recordings/"))
    if os.path.isabs(rd):
        return rd
    base = app_support_dir() if source == "gui" else project_root()
    return str((base / rd).resolve())


def _template_config_path() -> Path:
    return (bundle_resources() if is_frozen() else project_root()) / "config.yaml"


def _write_default_config(dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    template = _template_config_path()
    if template.exists():
        shutil.copy(template, dest)
    else:
        dest.write_text("audio: {}\ntranscription: {}\nsummarization: {}\nobsidian: {}\n",
                        encoding="utf-8")


def load_config(source: str | None = None) -> dict:
    """Load and fully resolve config for the given run mode (auto-detected if None)."""
    source = source or default_source()

    if source == "cli":
        root = project_root()
        try:
            from dotenv import load_dotenv
            load_dotenv(root / ".env")
        except Exception:
            pass
        config_path = root / "config.yaml"
    else:
        appdir = app_support_dir()
        appdir.mkdir(parents=True, exist_ok=True)
        config_path = appdir / "config.yaml"
        if not config_path.exists():
            _write_default_config(config_path)

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    config["audio"]["helper_path"] = _resolve_helper(config)
    config["audio"]["recordings_dir"] = _resolve_recordings(config, source)

    rf = (config.get("summarization") or {}).get("rules_file")
    if rf:
        config["summarization"]["rules_file"] = os.path.expanduser(rf)

    config["_source"] = source
    config["_config_path"] = str(config_path)
    return config


def save_config(config: dict):
    """Persist config back to its source file (GUI settings). Drops internal _keys."""
    path = config.get("_config_path")
    if not path:
        raise ValueError("config has no _config_path; load it via load_config() first")
    clean = {k: v for k, v in config.items() if not k.startswith("_")}
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(clean, f, allow_unicode=True, sort_keys=False)


def _secrets_path() -> Path:
    return app_support_dir() / "secrets.json"


def _read_secrets() -> dict:
    import json
    p = _secrets_path()
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def get_api_key(name: str, source: str | None = None) -> str | None:
    """Resolve a secret. GUI mode reads a 0600 secrets file in the app-support dir
    (then env as a fallback); CLI mode reads the environment only.

    We deliberately avoid the macOS Keychain: an unsigned/self-distributed .app has an
    unstable code signature, so the Keychain re-prompts for the login password on every
    access and won't persist "Always Allow". A user-only-readable file avoids that."""
    source = source or default_source()
    if source == "gui":
        v = _read_secrets().get(name)
        if v:
            return v
    return os.environ.get(name)


def set_api_key(name: str, value: str):
    """Store a secret in the GUI app-support secrets file (created mode 0600)."""
    import json
    p = _secrets_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = _read_secrets()
    if value:
        data[name] = value
    else:
        data.pop(name, None)
    # Write user-only (0600); create with restrictive perms from the start.
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.chmod(p, 0o600)
