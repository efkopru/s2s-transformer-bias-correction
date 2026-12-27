#!/usr/bin/env bash
# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
# Create the GitHub repo and push everything, authored under YOUR name only.
# Run from the repo root ON YOUR MACHINE (needs git, and the GitHub CLI `gh` for auto-create).
#
#   ./scripts/setup_github.sh <github-username> [repo-name] ["Your Name"] [you@email]
#
# Defaults: repo-name = s2s-transformer-bias-correction
#           you@email = the address set in Git (git config user.email)
set -euo pipefail

GH_USER="${1:?usage: ./scripts/setup_github.sh <github-username> [repo-name] [\"Your Name\"] [email]}"
REPO="${2:-s2s-transformer-bias-correction}"
NAME="${3:-Esad Kopru}"
EMAIL="${4:-$(git config user.email || true)}"
: "${EMAIL:?give your e-mail as the fourth argument, or set it with: git config --global user.email}"
USER_REPO="${GH_USER}/${REPO}"

# personalize placeholder links in the README and results page
grep -rl 'USER/REPO' README.md docs/index.html 2>/dev/null | xargs -r sed -i.bak "s|USER/REPO|${USER_REPO}|g"
find . -name '*.bak' -delete

# initialise + commit, authored as you only
git init -b main
git add -A
git -c user.name="$NAME" -c user.email="$EMAIL" \
    commit --author="$NAME <$EMAIL>" \
    -m "S2S bias correction: Space-Time Transformer + baselines, metrics, notebook, CI/Pages"

# create the GitHub repo and push
if command -v gh >/dev/null 2>&1; then
  gh repo create "$USER_REPO" --public --source=. --remote=origin --push
else
  echo ">> GitHub CLI not found. Create an empty repo named '$REPO' on github.com, then:"
  echo "   git remote add origin https://github.com/${USER_REPO}.git && git push -u origin main"
fi

cat <<MSG

Pushed as: $NAME <$EMAIL>
Enable the site:  Settings -> Pages -> Build and deployment -> Source: "GitHub Actions"
Live URL:         https://${GH_USER}.github.io/${REPO}/
MSG
