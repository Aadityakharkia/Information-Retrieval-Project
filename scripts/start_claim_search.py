"""Install and run the official SearXNG source in an isolated project environment.

Usage: python3 scripts/start_claim_search.py [--install-only]
No system Python packages, sudo, or Docker are required.
"""
import argparse
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".searxng"
SOURCE = STATE / "source"
ENV = STATE / "venv"
SETTINGS = STATE / "settings.yml"


def run(args, **kwargs):
    subprocess.run([str(a) for a in args], check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-only", action="store_true")
    args = parser.parse_args()
    if not shutil.which("git"):
        sys.exit("Git is required to download the official SearXNG source.")
    STATE.mkdir(exist_ok=True)
    try:
        if not SOURCE.exists():
            run(["git", "clone", "--depth", "1", "https://github.com/searxng/searxng.git", SOURCE])
        python = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        installed = STATE / "installed"
        if not installed.exists():
            if not python.exists():
                venv.create(ENV, with_pip=True)
            run([python, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
            run([python, "-m", "pip", "install", "-r", SOURCE / "requirements.txt"])
            run([python, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", SOURCE])
            installed.write_text("Installed from official searxng/searxng source.\n")
        if not SETTINGS.exists():
            SETTINGS.write_text(
                'use_default_settings:\n  engines:\n    keep_only: [google, yahoo, mojeek, brave, duckduckgo]\n'
                'search:\n  formats: [html, json]\n  default_lang: en\n'
                'server:\n  bind_address: "127.0.0.1"\n  port: 8080\n'
                f'  secret_key: "{secrets.token_hex(32)}"\n'
                '  limiter: false\n  public_instance: false\n  image_proxy: false\n'
                'engines:\n  - name: mojeek\n    inactive: false\n', encoding="utf-8")
            SETTINGS.chmod(0o600)
    except (subprocess.CalledProcessError, OSError) as exc:
        sys.exit(f"SearXNG setup could not finish: {exc}. Access to github.com and pypi.org is required. Re-run this command after network access is available.")
    if args.install_only:
        print("SearXNG installed. Run without --install-only to start http://127.0.0.1:8080.")
        return
    env = dict(os.environ, SEARXNG_SETTINGS_PATH=str(SETTINGS))
    os.chdir(SOURCE)
    os.execve(str(python), [str(python), "-m", "searx.webapp"], env)


if __name__ == "__main__":
    main()
