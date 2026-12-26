#!/usr/bin/env bash
# Reproducible, project-local Node.js install: downloads the official Linux x64 archive
# from nodejs.org, verifies its SHA-256 against the release's SHASUMS256.txt, and extracts
# it into frontend/.tools/node/. No global PATH, profile or system change.
set -euo pipefail
NODE_VERSION="${NODE_VERSION:-v26.15.1}"   # LTS "Lithium", the version this project was built with
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/.tools/node"
if [ -x "$DEST/bin/node" ] && [ "$("$DEST/bin/node" --version)" = "$NODE_VERSION" ]; then
  echo "Node.js $NODE_VERSION already installed in $DEST"; exit 0
fi
TMP="$(mktemp -d "$HERE/.tools/dl.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
ARCHIVE="node-$NODE_VERSION-linux-x64.tar.xz"
curl -fsSL "https://nodejs.org/dist/$NODE_VERSION/SHASUMS256.txt" -o "$TMP/SHASUMS256.txt"
curl -fsSL "https://nodejs.org/dist/$NODE_VERSION/$ARCHIVE" -o "$TMP/$ARCHIVE"
EXPECTED="$(awk -v f="$ARCHIVE" '$2 == f {print $1}' "$TMP/SHASUMS256.txt")"
ACTUAL="$(sha256sum "$TMP/$ARCHIVE" | awk '{print $1}')"
if [ -z "$EXPECTED" ] || [ "$EXPECTED" != "$ACTUAL" ]; then
  echo "SHA-256 mismatch for $ARCHIVE (expected '$EXPECTED', got '$ACTUAL')" >&2; exit 1
fi
echo "SHA-256 verified: $ACTUAL"
rm -rf "$DEST"; mkdir -p "$DEST"
tar -xJf "$TMP/$ARCHIVE" -C "$DEST" --strip-components=1
echo "installed $("$DEST/bin/node" --version) into $DEST"
