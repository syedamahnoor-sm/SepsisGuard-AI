# Source this file (do not execute it): `source frontend/scripts/env.sh`
# Puts the project-local Node.js first on PATH for the current shell only, and keeps the
# npm cache and Playwright browsers inside frontend/.tools/. Nothing global is changed.
_SG_FRONTEND="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export SG_FRONTEND="$_SG_FRONTEND"
export PATH="$SG_FRONTEND/.tools/node/bin:$PATH"
export npm_config_cache="$SG_FRONTEND/.tools/npm-cache"
export npm_config_update_notifier=false
export npm_config_fund=false
export PLAYWRIGHT_BROWSERS_PATH="$SG_FRONTEND/.tools/playwright"
case "$(command -v node)" in
  "$SG_FRONTEND"/.tools/node/bin/node) ;;
  *) echo "warning: project-local Node.js not found; run frontend/scripts/setup-node.sh" >&2 ;;
esac
unset _SG_FRONTEND
