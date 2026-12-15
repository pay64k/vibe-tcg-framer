set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

python := env_var_or_default("PYTHON", "python")
torch_index := if os() == "macos" { "" } else { "--index-url https://download.pytorch.org/whl/cpu" }

default:
    @just --list

init:
    {{python}} -m pip install --upgrade pip
    {{python}} -m pip install torch {{torch_index}}
    {{python}} -m pip install -r requirements.txt

run: init
    {{python}} main.py

test:
    {{python}} -m unittest discover -s tests -v

check:
    {{python}} -m compileall -q main.py tcg_framer tests
