set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

python := env_var_or_default("PYTHON", if os() == "windows" { "py -3.12" } else { "python3.12" })
venv_python := if os() == "windows" { "./.venv/Scripts/python.exe" } else { "./.venv/bin/python" }
torch_index := if os() == "macos" { "" } else { "--index-url https://download.pytorch.org/whl/cu128" }

default:
    @just --list

venv:
    {{python}} -c "import pathlib, sys, venv; sys.exit('TCG Framer setup requires Python 3.11–3.13.') if not (3, 11) <= sys.version_info[:2] <= (3, 13) else None; version_file=pathlib.Path('.venv/pyvenv.cfg'); version=next((line.partition('=')[2].strip() for line in version_file.read_text().splitlines() if line.startswith('version =')), '') if version_file.exists() else ''; sys.exit('Existing .venv uses Python %s; remove .venv and rerun just init.' % version) if version and not version.startswith(('3.11.', '3.12.', '3.13.')) else None; venv.EnvBuilder(with_pip=True).create('.venv') if not version_file.exists() else None"

init: venv
    {{venv_python}} -m pip install --upgrade pip
    {{venv_python}} -m pip install torch {{torch_index}}
    {{venv_python}} -m pip install -r requirements.txt

run: init
    {{venv_python}} main.py

test: init
    {{venv_python}} -m unittest discover -s tests -v

check: venv
    {{venv_python}} -m compileall -q main.py tcg_framer tests
