#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Build a portable vLLM ROCm tarball: a relocatable CPython holding the vLLM ROCm wheel
# and everything it installs, the pip ROCm SDK included. Unpack it anywhere and run
# bin/vllm. The host provides the amdgpu driver and gcc (Triton compiles at model load).
#
# Usage: build_portable.sh <out-dir> <uv pip install arguments>
#   build_portable.sh dist --pre vllm --index-strategy unsafe-best-match \
#       --extra-index-url https://wheels.vllm.ai/rocm/nightly/rocm101
set -euo pipefail

out=$(mkdir -p "$1" && cd "$1" && pwd)
shift
dockerfile=$(dirname "$0")/../../docker/Dockerfile.rocm_base
py=$(sed -n 's/^ARG PYTHON_VERSION=//p' "$dockerfile")
work=$(mktemp -d "$out/build.XXXXXX")
trap 'rm -rf "$work"' EXIT
# On the output's filesystem, so packages are hard-linked from the cache, not copied.
export UV_CACHE_DIR=${UV_CACHE_DIR:-$work/cache}

uv python install "$py" --install-dir "$work" --no-bin
root=$(echo "$work"/cpython-"$py".*)
uv pip install --no-config --python "$root/bin/python3" --break-system-packages "$@"
sdk=$(echo "$root"/lib/python*/site-packages/_rocm_sdk_core)

# torch 2.14 loads $ROCM_HOME/lib/libamd_smi.so before the copy it already preloaded.
# Name that copy, so bin/vllm's ROCM_HOME cannot bring in a second one, which would
# leave torch with no GPUs.
ln -s "$(basename "$sdk"/lib/libamd_smi.so.*)" "$sdk/lib/libamd_smi.so"

# Console scripts run the python next to them, wherever the tarball is unpacked. uv
# writes the build path into their shebang, or into an sh trampoline when it is long.
run="'''exec' \"\$(dirname \"\$(readlink -f \"\$0\")\")/python3\" \"\$0\" \"\$@\""
grep -IlZ -e "^#!/.*/bin/python[0-9.]*\$" -e "^'''exec' " "$root"/bin/* \
  | xargs -0 sed -i -e "1s|^#!/.*/bin/python[0-9.]*\$|#!/bin/sh\n$run\n' '''|" \
    -e "2,3s|^'''exec' .*|$run|"

cat > "$root/bin/vllm" <<'EOF'
#!/bin/sh
# Every process uses the bundled packages and ROCm, never the host's or the user's.
here=$(dirname "$(readlink -f "$0")")
ROCM_PATH=$(echo "${here%/bin}"/lib/python*/site-packages/_rocm_sdk_core)
export ROCM_PATH ROCM_HOME="$ROCM_PATH" PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
exec "$here/python3" -P -m vllm.entrypoints.cli.main "$@"
EOF

version=$("$root/bin/python3" -P -c 'from importlib import metadata as m
print(m.version("vllm"))')
name=vllm-portable-$version-x86_64
mv "$root" "$work/$name"
tar -czf "$out/$name.tar.gz" --owner=0 --group=0 --numeric-owner -C "$work" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "Built $out/$name.tar.gz"
