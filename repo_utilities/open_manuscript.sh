#!/bin/bash

# Manuscript Viewer - Opens the built manuscript PDF
# Usage: ./open_manuscript.sh [version]
# Versions: pdf (default), list

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT_DIR="$REPO_ROOT/output"

# Default version
VERSION="${1:-pdf}"

# Function to detect available applications
detect_app() {
    local app_type="$1"
    
    case "$app_type" in
        "browser")
            if [[ "${OSTYPE:-}" == darwin* ]] && command -v open >/dev/null 2>&1; then
                echo "open"
            elif command -v xdg-open >/dev/null 2>&1; then
                echo "xdg-open"
            elif command -v firefox >/dev/null 2>&1; then
                echo "firefox"
            elif command -v google-chrome >/dev/null 2>&1; then
                echo "google-chrome"
            else
                echo "xdg-open"
            fi
            ;;
        "pdf")
            if [[ "${OSTYPE:-}" == darwin* ]] && command -v open >/dev/null 2>&1; then
                echo "open"
            elif command -v xdg-open >/dev/null 2>&1; then
                echo "xdg-open"
            elif command -v evince >/dev/null 2>&1; then
                echo "evince"
            elif command -v okular >/dev/null 2>&1; then
                echo "okular"
            else
                echo "xdg-open"
            fi
            ;;
    esac
}

# Function to open file
open_file() {
    local file_path="$1"
    local app_type="$2"
    
    if [ ! -f "$file_path" ]; then
        echo "❌ File not found: $file_path"
        return 1
    fi
    
    local app=$(detect_app "$app_type")
    echo "🚀 Opening $file_path with $app..."
    
    case "$app" in
        "xdg-open")
            xdg-open "$file_path"
            ;;
        "open")
            open "$file_path"
            ;;
        "firefox"|"google-chrome")
            "$app" "$file_path"
            ;;
        "evince"|"okular")
            "$app" "$file_path" &
            ;;
        *)
            xdg-open "$file_path"
            ;;
    esac
}

# Locate the built manuscript PDF: explicit output dir, current run, retained run, legacy renderer.
find_pdf() {
    local candidates=()
    if [ -n "${FEP_OUTPUT_DIR:-}" ]; then
        candidates+=("$FEP_OUTPUT_DIR/manuscript.pdf")
    fi
    candidates+=(
        "$OUTPUT_DIR/revision/manuscript.pdf"
    )
    local candidate
    for candidate in "${candidates[@]}"; do
        if [ -f "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

# Main logic
case "$VERSION" in
    "pdf"|"standard")
        echo "📖 Opening the built manuscript PDF..."
        if ! PDF_PATH="$(find_pdf)"; then
            echo "No manuscript PDF found. Run the reproduction build first: uv run --frozen --no-sync python -m scripts.reproduce" >&2
            exit 1
        fi
        open_file "$PDF_PATH" "pdf"
        echo "✅ Manuscript opened successfully!"
        ;;
    "list"|"ls")
        echo "📚 Available manuscript versions:"
        echo ""
        if PDF_PATH="$(find_pdf)"; then
            echo "📖 Manuscript PDF: $PDF_PATH"
        else
            echo "📖 Manuscript PDF: not built yet"
        fi
        echo ""
        echo "💡 Usage: ./open_manuscript.sh [pdf|list]"
        ;;
    *)
        echo "❌ Unknown version: $VERSION" >&2
        echo "" >&2
        echo "Usage: ./open_manuscript.sh [pdf|list]" >&2
        exit 1
        ;;
esac
