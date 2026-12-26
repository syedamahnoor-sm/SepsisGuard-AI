#!/usr/bin/env bash
# Install Playwright's Chromium into frontend/.tools/playwright and, on Ubuntu/Debian
# hosts that lack them, unpack the three shared libraries Chromium needs into
# frontend/.tools/syslibs WITHOUT root (apt-get download + dpkg-deb -x). Nothing is
# installed system-wide; LD_LIBRARY_PATH is set only for Playwright launches
# (see playwright.config.ts).
set -euo pipefail
FRONTEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=env.sh
source "$FRONTEND_DIR/scripts/env.sh"
cd "$FRONTEND_DIR"

npx playwright install chromium

missing=()
for lib in libnss3.so libnspr4.so libasound.so.2; do
  if ! ldconfig -p 2>/dev/null | grep -q "$lib"; then missing+=("$lib"); fi
done
if [[ ${#missing[@]} -eq 0 ]]; then
  echo "system libraries present; no local copies needed"
  exit 0
fi
echo "missing system libraries: ${missing[*]} -> unpacking project-local copies"

SYSLIBS="$FRONTEND_DIR/.tools/syslibs"
DEBS="$SYSLIBS/debs"
mkdir -p "$DEBS" "$SYSLIBS/root"
cd "$DEBS"
# Package names on Ubuntu 24.04+/26.04. Pin a version with e.g. PKG_ASOUND=libasound2t64=1.2.15.3-1ubuntu1
apt-get download libnss3 libnspr4 "${PKG_ASOUND:-libasound2t64}"
for deb in ./*.deb; do dpkg-deb -x "$deb" "$SYSLIBS/root"; done
rm -f ./*.deb
echo "unpacked into $SYSLIBS/root/usr/lib/x86_64-linux-gnu"
