#!/usr/bin/env bash
# Update the release-as clearing branch to HEAD, only if the remote branch is still what was just read (a branch that does
# not exist yet must still not exist). The remote URL carries no credential; git asks its credential helper.
# Usage: push_release_as_clear.sh REMOTE BRANCH [EXPECTED_SHA]
set -euo pipefail
remote=$1 branch=$2
expected=${3-$(git ls-remote "$remote" "refs/heads/$branch" | cut -f1)}
git push -q --force-with-lease="refs/heads/$branch:$expected" "$remote" "HEAD:refs/heads/$branch"
