#!/bin/bash
# audio_helper/build.sh
# Build the ScreenCaptureKit system-audio helper binary.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

echo "Building AudioCapture Swift helper..."

swiftc AudioCapture.swift -o audio_capture \
  -framework ScreenCaptureKit \
  -framework CoreMedia \
  -framework AVFoundation \
  -target arm64-apple-macos13.0

if [ $? -eq 0 ]; then
  echo "✅ Build successful: $SCRIPT_DIR/audio_capture"
else
  echo "❌ Build failed. Make sure Xcode Command Line Tools are installed:"
  echo "   xcode-select --install"
  exit 1
fi
