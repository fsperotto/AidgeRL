#!/usr/bin/env bash

PROJECT_DIR="$(pwd)"
VENV_DIR="$PROJECT_DIR/.venv"

ask_yes_no() {
    local prompt="$1"
    local reply

    while true; do
        read -r -p "$prompt [y/n] " reply
        case "$reply" in
            [Yy]|[Yy][Ee][Ss]) return 0 ;;
            [Nn]|[Nn][Oo]) return 1 ;;
            *) echo "Please answer yes or no." ;;
        esac
    done
}

UV_OK=false

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is not installed."
    if ask_yes_no "Would you like to install uv?"; then
        if ! command -v curl >/dev/null 2>&1; then

            echo "Cannot install uv automatically because curl is not installed." >&2

        else

            curl -LsSf https://astral.sh/uv/install.sh | sh
            export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

            if ! command -v uv >/dev/null 2>&1; then
                echo "uv was installed, but it is not available on PATH. Restart your shell and run this script again." >&2
            else
                UV_OK=true
            fi
        fi
    else
        echo "uv is required to continue."
    fi
else
    UV_OK=true
fi

if [ "$UV_OK" = false ]; then
    echo "Installation cancelled."
    return 0
fi

PYTHON_ARGS=(--python 3.12)

if ! command -v python3.12 >/dev/null 2>&1; then
    echo "Python 3.12 is not installed."
    if ask_yes_no "Would you like uv to install Python 3.12?"; then
        uv python install 3.12
    else
        CURRENT_PYTHON=""
        if command -v python3 >/dev/null 2>&1; then
            CURRENT_PYTHON="$(python3 --version 2>&1)"
        elif command -v python >/dev/null 2>&1; then
            CURRENT_PYTHON="$(python --version 2>&1)"
        fi

        if [ -n "$CURRENT_PYTHON" ]; then
            echo "Current Python version: $CURRENT_PYTHON"
        else
            echo "No system Python installation was found."
        fi

        if ask_yes_no "Would you like to continue anyway?"; then
            PYTHON_ARGS=()
        else
            echo "Installation cancelled."
            return 0
        fi
    fi
fi

USE_VENV=false

if [ -d "$VENV_DIR" ]; then
    if ask_yes_no "A virtual environment already exists at $VENV_DIR. Would you like to use it?"; then
        USE_VENV=true
    fi
else
    if ask_yes_no "No virtual environment exists at $VENV_DIR. Would you like to create it?"; then
        uv venv "$VENV_DIR" "${PYTHON_ARGS[@]}"
        USE_VENV=true
    fi
fi

if [ "$USE_VENV" = true ]; then
    if [ ! -f "$VENV_DIR/bin/activate" ]; then
        echo "$VENV_DIR does not appear to be a valid virtual environment." >&2
        return 0
    fi
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

uv sync
