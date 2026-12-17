set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

python := env_var_or_default("PYTHON", if os() == "windows" { "python" } else { "python3" })
venv_python := if os() == "windows" { "./.venv/Scripts/python.exe" } else { "./.venv/bin/python" }
torch_index := if os() == "macos" { "" } else { "--index-url https://download.pytorch.org/whl/cu128" }

default:
    @just --list

venv:
    {{python}} -m venv .venv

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
