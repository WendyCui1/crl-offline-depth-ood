#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
revision=a2c9039d4f925963fab987b0602222709a6a6462
target="$root/.lac"

if [[ ! -d "$target/.git" ]]; then
    git init "$target"
    git -C "$target" remote add origin https://github.com/9hyeon1225/LAC.git
fi
if ! git -C "$target" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$target" fetch --depth=1 origin "$revision"
    git -C "$target" checkout --detach "$revision"
fi
if [[ $(git -C "$target" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected LAC revision $revision in $target." >&2
    exit 1
fi
for patch in "$root/patches/lac-network-factory.patch" "$root/patches/lac-flax-scan.patch"; do
    if ! git -C "$target" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$target" apply --check "$patch"
        git -C "$target" apply "$patch"
    fi
done
bash "$root/scripts/prepare.sh" --ogbench
