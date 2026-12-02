#!/usr/bin/env bash
# Download the rendered dual-view benchmark images from Hugging Face and
# unpack them into ./data (the question records reference data/views/...).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

URL="https://huggingface.co/datasets/Dooolan/DSAI4207_Project/resolve/main/scannet_images_170.tar.gz"
ARCHIVE="scannet_images_170.tar.gz"

echo "Downloading benchmark images from Hugging Face..."
wget -c "$URL" -O "$ARCHIVE"

echo "Unpacking into ./data ..."
TMP_DIR="$(mktemp -d)"
tar -xzf "$ARCHIVE" -C "$TMP_DIR"

# The archive may or may not carry a top-level folder; locate the views/ tree.
VIEWS_DIR="$(find "$TMP_DIR" -type d -name views | head -n 1)"
if [ -z "$VIEWS_DIR" ]; then
  echo "ERROR: archive does not contain a views/ directory" >&2
  rm -rf "$TMP_DIR"
  exit 1
fi
mkdir -p data
cp -r "$(dirname "$VIEWS_DIR")"/. data/
rm -rf "$TMP_DIR" "$ARCHIVE"

echo "Done. Images are ready under data/views/."
