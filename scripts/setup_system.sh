#!/usr/bin/env bash
# Install what the benchmark needs outside Python (Debian/Ubuntu): gcc, OpenBLAS, an OpenMP runtime, and a clang
# for DOCC. Ends by writing .docc_env; run `source .docc_env` before anything that calls DOCC.
#
#   bash scripts/setup_system.sh                 clang 21 from apt or apt.llvm.org, else the newest packaged clang
#   LLVM_TARBALL=1 bash scripts/setup_system.sh  clang 21 from the official release archive (2 GB download)
#
# DOCC 0.9.0 asks for clang++-21. An older clang also works, and is a deviation worth reporting with the results.
set -euo pipefail
cd "$(dirname "$0")/.."

LLVM_RELEASE=21.1.8
SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO=sudo
apt_install() { $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"; }

$SUDO apt-get update
apt_install gcc libopenblas-dev curl ca-certificates xz-utils

add_llvm_repository() {
  local codename key=/usr/share/keyrings/apt.llvm.org.asc
  codename=$(. /etc/os-release && echo "$VERSION_CODENAME")
  curl -fsSL -m 30 https://apt.llvm.org/llvm-snapshot.gpg.key | $SUDO tee "$key" >/dev/null || return 1
  echo "deb [signed-by=$key] https://apt.llvm.org/$codename/ llvm-toolchain-$codename-21 main" |
    $SUDO tee /etc/apt/sources.list.d/llvm-21.list >/dev/null
  $SUDO apt-get update
}

unpack_release() {      # only the compiler: the full archive is over 10 GB unpacked
  local url=https://github.com/llvm/llvm-project/releases/download/llvmorg-$LLVM_RELEASE/LLVM-$LLVM_RELEASE-Linux-X64.tar.xz
  $SUDO mkdir -p /opt/llvm-21
  curl -fL --retry 3 "$url" | $SUDO tar -xJ -C /opt/llvm-21 --strip-components=1 --wildcards \
    '*/bin/clang' '*/bin/clang++' '*/bin/clang-21' '*/lib/clang/21/*'
  $SUDO ln -sf clang-21 /opt/llvm-21/bin/clang++-21
}

CXX_FOR_DOCC="" EXTRA_PATH=""
if command -v clang++-21 >/dev/null || apt_install clang-21 2>/dev/null; then
  CXX_FOR_DOCC=clang++-21
elif [ -x /opt/llvm-21/bin/clang++-21 ] || { [ "${LLVM_TARBALL:-0}" = 1 ] && unpack_release; }; then
  CXX_FOR_DOCC=clang++-21 EXTRA_PATH=/opt/llvm-21/bin
elif add_llvm_repository && apt_install clang-21; then
  CXX_FOR_DOCC=clang++-21
else
  $SUDO rm -f /etc/apt/sources.list.d/llvm-21.list
  for v in 20 19 18; do
    if command -v clang++-$v >/dev/null || apt_install clang-$v 2>/dev/null; then CXX_FOR_DOCC=clang++-$v; break; fi
  done
fi
[ -n "$CXX_FOR_DOCC" ] || { echo "No clang could be installed. Everything except DOCC will still run."; : > .docc_env; exit 0; }

# DOCC links target="openmp" with -lomp. Take the runtime that matches the compiler, or the newest one there is.
major=${CXX_FOR_DOCC##*-}
apt_install "libomp-$major-dev" 2>/dev/null || apt_install libomp-20-dev 2>/dev/null || apt_install libomp-dev
omp_dir=$(dirname "$(ls -d /usr/lib/llvm-*/lib/libomp.so | sort -V | tail -1)")

{
  echo "export DOCC_BACKEND_COMPILER=$CXX_FOR_DOCC"
  [ -z "$EXTRA_PATH" ] || echo "export PATH=$EXTRA_PATH:\$PATH"
  echo "export LIBRARY_PATH=$omp_dir\${LIBRARY_PATH:+:\$LIBRARY_PATH}"
} > .docc_env

# Link the way DOCC does before declaring victory: with a bad toolchain it aborts the Python process.
. ./.docc_env
echo 'int main() { return 0; }' > /tmp/docc_check.cpp
"$DOCC_BACKEND_COMPILER" -fopenmp /tmp/docc_check.cpp -lopenblas -lomp -o /tmp/docc_check
"$DOCC_BACKEND_COMPILER" --version | head -1
echo "Ready. Now run: source .docc_env"
