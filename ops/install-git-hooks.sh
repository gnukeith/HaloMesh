#!/usr/bin/env bash
# Install local git pre-commit and pre-push privacy/secret guards into the common git hooks dir.
# Works from both the main checkout and linked git worktrees.
set -euo pipefail

FORCE=0
if [ "${1:-}" = "--force" ]; then
  FORCE=1
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
GIT_COMMON="$(git -C "${REPO_ROOT}" rev-parse --path-format=absolute --git-common-dir)"

CUSTOM_HOOKS="$(git config --get core.hooksPath || true)"
if [ -n "${CUSTOM_HOOKS}" ]; then
  echo "ERROR: git core.hooksPath is set to '${CUSTOM_HOOKS}', which overrides ${GIT_COMMON}/hooks." >&2
  echo "Unset core.hooksPath or install the privacy hooks into '${CUSTOM_HOOKS}' directly." >&2
  exit 1
fi

HOOKS_DIR="${GIT_COMMON}/hooks"
mkdir -p "${HOOKS_DIR}" "${GIT_COMMON}/info"

for hook_name in pre-commit pre-push; do
  target="${HOOKS_DIR}/${hook_name}"
  if [ -e "${target}" ] && [ "${FORCE}" -ne 1 ] && ! grep -q "halomesh-privacy-guard" "${target}" 2>/dev/null; then
    echo "ERROR: ${target} already exists and is not managed by halomesh-privacy-guard (pass --force to overwrite)." >&2
    exit 1
  fi
done

# Store a fallback copy in hooks/ so older checkouts or git bisect still run the guard.
cp "${REPO_ROOT}/ops/check_privacy.py" "${HOOKS_DIR}/check_privacy.py"
chmod 0755 "${HOOKS_DIR}/check_privacy.py"

cat > "${HOOKS_DIR}/pre-commit" <<'EOF'
#!/usr/bin/env bash
# halomesh-privacy-guard
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
HOOK_DIR="$(cd "$(dirname "$0")" && pwd)"
if git diff --cached --name-status -- ops/check_privacy.py | grep -q '^D'; then
  echo "PRIVACY GUARD BLOCKED: staged deletion of ops/check_privacy.py" >&2
  exit 1
fi
GUARD="${ROOT}/ops/check_privacy.py"
if [ ! -f "${GUARD}" ]; then
  GUARD="${HOOK_DIR}/check_privacy.py"
fi
exec python3 "${GUARD}" --repo "${ROOT}" --staged
EOF

cat > "${HOOKS_DIR}/pre-push" <<'EOF'
#!/usr/bin/env bash
# halomesh-privacy-guard
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
HOOK_DIR="$(cd "$(dirname "$0")" && pwd)"
REMOTE_NAME="${1:-}"
GUARD="${ROOT}/ops/check_privacy.py"
if [ ! -f "${GUARD}" ]; then
  GUARD="${HOOK_DIR}/check_privacy.py"
fi
exec python3 "${GUARD}" --repo "${ROOT}" --pre-push --remote "${REMOTE_NAME}"
EOF

chmod 0755 "${HOOKS_DIR}/pre-commit" "${HOOKS_DIR}/pre-push"
echo "Installed pre-commit and pre-push privacy guards in ${HOOKS_DIR}"
echo "Optional local untracked blocklist: ${GIT_COMMON}/info/privacy-local-patterns.txt"
