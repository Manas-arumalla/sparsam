#!/usr/bin/env bash
# Formatting gate shared by CI and local dev — one file list, one tool version
# (pinned in .clang-format-version), so the two cannot drift.
#
# Usage:
#   scripts/check_format.sh          check (CI mode, fails on violations)
#   scripts/check_format.sh fix      apply formatting in place
set -euo pipefail

cd "$(dirname "$0")/.."

expected="$(cat .clang-format-version)"
actual="$(clang-format --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
if [[ "${actual}" != "${expected}" ]]; then
  echo "ERROR: clang-format ${actual} found, ${expected} required." >&2
  echo "       pip install clang-format==${expected}" >&2
  exit 2
fi

# --others --exclude-standard includes not-yet-committed files so the local
# gate can't pass on new files that CI (where everything is tracked) rejects.
mapfile -t files < <(git ls-files --cached --others --exclude-standard '*.cpp' '*.hpp')
if [[ ${#files[@]} -eq 0 ]]; then
  echo "ERROR: git ls-files returned no C++ files — refusing to pass vacuously." >&2
  exit 2
fi

case "${1:-check}" in
  check)
    clang-format --dry-run --Werror "${files[@]}"
    echo "OK: ${#files[@]} files formatted correctly."
    ;;
  fix)
    clang-format -i "${files[@]}"
    echo "Formatted ${#files[@]} files."
    ;;
  *)
    echo "usage: $0 [check|fix]" >&2
    exit 2
    ;;
esac
