#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
upstream="$root/.ogbench"
revision=6eda27402c69681cfe584cc9f3a3fe2a24ec9163
patch_file="$root/patches/ogbench-depth-crl.patch"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != '--ogbench' ) ]]; then
    echo 'Usage: bash scripts/prepare.sh [--ogbench]' >&2
    exit 2
fi

apply_patch_if_missing() {
    local destination=$1
    local patch=$2
    if ! git -C "$root" apply --reverse --check --directory="$destination" "$patch" 2>/dev/null; then
        git -C "$root" apply --check --directory="$destination" "$patch"
        git -C "$root" apply --directory="$destination" "$patch"
    fi
}

target="$root/.ogbench-200k"
ogbench_patch="$root/patches/ogbench-200k.patch"
critic_patch="$root/patches/ogbench-critic-count.patch"
parallel_patch="$root/patches/ogbench-data-parallel.patch"
if [[ ${1:-} == '--ogbench' && -d "$target" ]]; then
    # The critic patch builds on the residual-network patch and changes some of its context lines.
    if ! git -C "$root" apply --reverse --check --directory=.ogbench-200k "$critic_patch" 2>/dev/null; then
        git -C "$root" apply --reverse --check --directory=.ogbench-200k "$ogbench_patch"
        apply_patch_if_missing .ogbench-200k "$critic_patch"
    fi
    apply_patch_if_missing .ogbench-200k "$parallel_patch"
    echo 'OGBench 200k source is ready.'
    exit 0
fi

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

if [[ ${1:-} == '--ogbench' ]]; then
    staging=$(mktemp -d "$root/.ogbench-export.XXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    git -C "$upstream" archive "$revision" | tar -xf - -C "$staging"
    git -C "$root" apply --check --directory="${staging##*/}" "$ogbench_patch"
    git -C "$root" apply --directory="${staging##*/}" "$ogbench_patch"
    apply_patch_if_missing "${staging##*/}" "$critic_patch"
    apply_patch_if_missing "${staging##*/}" "$parallel_patch"
    mv "$staging" "$target"
    echo 'Prepared OGBench 200k source from the pinned upstream commit.'
    exit 0
fi

if git -C "$upstream" apply --reverse --check "$patch_file" 2>/dev/null; then
    echo 'OGBench depth CRL patch is already applied.'
else
    git -C "$upstream" apply --check "$patch_file"
    git -C "$upstream" apply "$patch_file"
    echo 'Applied depth CRL patch to OGBench.'
fi
