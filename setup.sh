#!/usr/bin/env bash
# LocalScribe first-run setup:
#   0. Create config.yaml from the template if missing
#   1. Verify Xcode Command Line Tools (needed for swiftc)
#   2. Build the Swift system-audio helper if missing
#   3. Verify Screen Recording permission
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
HELPER="$SCRIPT_DIR/audio_helper/audio_capture"

# 0. First-run config from template
if [ ! -f "$SCRIPT_DIR/config.yaml" ]; then
  echo "📝 Creating config.yaml from template (edit it to set your Obsidian vault / name)..."
  cp "$SCRIPT_DIR/config.yaml.example" "$SCRIPT_DIR/config.yaml"
fi

# 1. Xcode Command Line Tools
if ! xcode-select -p > /dev/null 2>&1; then
  echo "❌ Xcode Command Line Tools required:"
  echo "   xcode-select --install"
  exit 1
fi

# 2. Build Swift helper if the binary is missing
if [ ! -f "$HELPER" ]; then
  echo "🔨 Building Swift audio helper..."
  bash "$SCRIPT_DIR/audio_helper/build.sh" || exit 1
fi

# 3. Screen Recording permission (helper --test exits 0 only when granted)
if ! "$HELPER" --test > /dev/null 2>&1; then
  echo "❌ Screen Recording permission required:"
  echo "   System Settings → Privacy & Security → Screen Recording → enable your terminal"
  echo "   Then re-run."
  exit 1
fi
