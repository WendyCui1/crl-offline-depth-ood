#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
upstream="$root/.ogbench"
revision=6eda27402c69681cfe584cc9f3a3fe2a24ec9163
patch_file="$root/patches/ogbench-depth-crl.patch"

if [[ ! -d "$upstream/.git" ]]; then
    git init "$upstream"
    git -C "$upstream" remote add origin https://github.com/seohongpark/ogbench.git
fi
if ! git -C "$upstream" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$upstream" fetch --depth=1 origin "$revision"
    git -C "$upstream" checkout --detach "$revision"
fi
if [[ $(git -C "$upstream" rev-parse HEAD) != "$revision" ]]; then
    echo "Unexpected OGBench revision in $upstream. Expected $revision." >&2
    exit 1
fi

if git -C "$upstream" apply --reverse --check "$patch_file" 2>/dev/null; then
    echo 'OGBench depth CRL patch is already applied.'
else
    git -C "$upstream" apply --check "$patch_file"
    git -C "$upstream" apply "$patch_file"
    echo 'Applied depth CRL patch to OGBench.'
fi
