#!/usr/bin/env bash
# macOS Apple Silicon builder for ngspice-47 + Apple Accelerate SparseFactorizationLU.
# Reuses patches/ngspice-47-cuda-cudss.patch UNMODIFIED and swaps cudss_klu_hook.h
# with src/accelerate_klu_hook.h inside the build tree (zero impact on Linux/CUDA files).
#
# Usage:
#   ./scripts/build_ngspice_macos.sh
# Optional env vars:
#   BUILD_ROOT=...    (default: $REPO_ROOT/build/macos)
#   PREFIX=...        (default: $REPO_ROOT/install_macos)
#   TARBALL=...       (default: $REPO_ROOT/build/ngspice-47.tar.gz)
#   BUILD_SHARED=0|1  (default: 0 for Phase 1 CLI prototype)
#   JOBS=...          (default: sysctl -n hw.ncpu)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

NGSPICE_VER="47"
PATCH_FILE="$REPO_ROOT/patches/ngspice-47-cuda-cudss.patch"
TARBALL="${TARBALL:-$REPO_ROOT/build/ngspice-47.tar.gz}"
BUILD_ROOT="${BUILD_ROOT:-$REPO_ROOT/build/macos}"
PREFIX="${PREFIX:-$REPO_ROOT/install_macos}"
BUILD_CLI="${BUILD_CLI:-1}"
BUILD_SHARED="${BUILD_SHARED:-0}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"

if [ "$(uname -s)" != "Darwin" ]; then
  echo "ERROR: scripts/build_ngspice_macos.sh is for macOS only." >&2
  exit 1
fi

if [ ! -f "$TARBALL" ]; then
  echo "Downloading ngspice-${NGSPICE_VER}..."
  mkdir -p "$(dirname "$TARBALL")"
  curl -fSL --retry 5 --retry-delay 3 --retry-all-errors -o "$TARBALL" \
    "https://sourceforge.net/projects/ngspice/files/ng-spice-rework/${NGSPICE_VER}/ngspice-${NGSPICE_VER}.tar.gz/download"
fi

# Homebrew tools (macOS /usr/bin/bison 2.3 is too old for ngspice-47)
BISON_PREFIX="$(brew --prefix bison 2>/dev/null || true)"
FLEX_PREFIX="$(brew --prefix flex 2>/dev/null || true)"
LIBOMP_PREFIX="$(brew --prefix libomp 2>/dev/null || true)"
SS_PREFIX="$(brew --prefix suite-sparse 2>/dev/null || brew --prefix suitesparse 2>/dev/null || true)"

if [ -z "$BISON_PREFIX" ] || [ ! -x "$BISON_PREFIX/bin/bison" ]; then
  echo "ERROR: Homebrew bison is required (brew install bison)." >&2
  exit 1
fi
export PATH="$BISON_PREFIX/bin:${FLEX_PREFIX:+$FLEX_PREFIX/bin:}$PATH"

OMP_CPPFLAGS=""
OMP_LDFLAGS=""
OMP_LIBS=""
ENABLE_OMP="--disable-openmp"
if [ -n "$LIBOMP_PREFIX" ] && [ -f "$LIBOMP_PREFIX/include/omp.h" ]; then
  OMP_CPPFLAGS="-Xpreprocessor -fopenmp -I$LIBOMP_PREFIX/include"
  OMP_LDFLAGS="-L$LIBOMP_PREFIX/lib -Wl,-rpath,$LIBOMP_PREFIX/lib"
  OMP_LIBS="-lomp"
  ENABLE_OMP="--enable-openmp"
else
  echo "Note: libomp not found; building without OpenMP (brew install libomp to enable)."
fi

SS_CPPFLAGS=""
SS_LDFLAGS=""
if [ -n "$SS_PREFIX" ] && [ -d "$SS_PREFIX/include" ]; then
  SS_CPPFLAGS="-I$SS_PREFIX/include -I$SS_PREFIX/include/suitesparse"
  SS_LDFLAGS="-L$SS_PREFIX/lib -Wl,-rpath,$SS_PREFIX/lib"
fi

echo "=== ngspice-macos (Apple Accelerate FP64 LU) build ==="
echo "  bison   : $(command -v bison) ($(bison --version | head -n 1))"
echo "  OpenMP  : $ENABLE_OMP ${LIBOMP_PREFIX:+($LIBOMP_PREFIX)}"
echo "  Prefix  : $PREFIX"
echo "  Build   : $BUILD_ROOT"
echo "  Jobs    : $JOBS"

rm -rf "$BUILD_ROOT/ngspice-${NGSPICE_VER}" "$BUILD_ROOT/build_cli" "$BUILD_ROOT/build_shared"
mkdir -p "$BUILD_ROOT"
tar -xzf "$TARBALL" -C "$BUILD_ROOT"
cd "$BUILD_ROOT/ngspice-${NGSPICE_VER}"

echo "Applying patches/ngspice-47-cuda-cudss.patch..."
patch -p1 < "$PATCH_FILE"

if [ -f "$REPO_ROOT/patches/ngspice-47-bsim4-par-stamp.patch" ]; then
  echo "Applying patches/ngspice-47-bsim4-par-stamp.patch..."
  patch -p1 < "$REPO_ROOT/patches/ngspice-47-bsim4-par-stamp.patch"
fi

echo "Installing src/accelerate_klu_hook.h -> src/maths/KLU/cudss_klu_hook.h (build tree only)..."
cp -f "$REPO_ROOT/src/accelerate_klu_hook.h" src/maths/KLU/cudss_klu_hook.h

# Disable Tier-1 GPU template default in the unpacked build tree copy so Accelerate
# uses direct zero-copy UMA stamping into KLUmatrixAx without touching the repo patch.
python3 - << 'PY'
p = "src/maths/KLU/klusmp.c"
s = open(p, "r").read()
old = """        } else if (!v || !*v) {
            cached = 1 ;"""
new = """        } else if (!v || !*v) {
            cached = 0 ;"""
assert s.count(old) == 1, f"Expected 1 occurrence of Tier-1 default, found {s.count(old)}"
s = s.replace(old, new, 1)
# Replace cudaGetDeviceCount() inside cudss_klu_has_gpu() with our Accelerate runtime check
old_gpu = """int
cudss_klu_has_gpu (void)
{
    static int cached = -1 ;
    if (cached < 0) {
        int cnt = 0 ;
        cudaError_t ce = cudaGetDeviceCount (&cnt) ;
        cached = (ce == cudaSuccess && cnt > 0) ? 1 : 0 ;
    }
    return cached ;
}"""
new_gpu = """int
cudss_klu_has_gpu (void)
{
    return cudss_klu_has_gpu_impl () ;
}"""
assert old_gpu in s, "Expected cudss_klu_has_gpu block not found in klusmp.c"
s = s.replace(old_gpu, new_gpu, 1)
open(p, "w").write(s)

# Remove <cuda_runtime_api.h> from build-tree restemp.c (use Accelerate runtime check instead)
rp = "src/spicelib/devices/res/restemp.c"
rs = open(rp, "r").read()
rs = rs.replace("#include <cuda_runtime_api.h>\n", "")
old_r = """static int
cudss_has_cuda_gpu(void)
{
    static int cached = -1;
    if (cached < 0) {
        int dev_cnt = 0;
        cudaError_t ce = cudaGetDeviceCount(&dev_cnt);
        cached = (ce == cudaSuccess && dev_cnt > 0) ? 1 : 0;
    }
    return cached;
}"""
new_r = """static int
cudss_has_cuda_gpu(void)
{
    if (__builtin_available(macOS 15.5, *)) return 1;
    return 0;
}"""
assert old_r in rs, "Expected cudss_has_cuda_gpu block not found in restemp.c"
rs = rs.replace(old_r, new_r, 1)
open(rp, "w").write(rs)
print("Patched build-tree klusmp.c & restemp.c for Accelerate defaults (T1=0, has_gpu=Accelerate).")
PY

# Provide minimal stub for b4v5_simd8 symbols if any caller expects them (AVX-512 is x86 only)
COMMON_CONFIGURE_FLAGS=(
  --prefix="$PREFIX"
  --enable-klu
  "$ENABLE_OMP"
  --enable-osdi
  --enable-xspice
  --enable-cider
  --disable-debug
  --without-x
  --without-readline
)

COMMON_CPPFLAGS="-DNGSPICE_CUDSS $OMP_CPPFLAGS $SS_CPPFLAGS"
COMMON_LDFLAGS="$OMP_LDFLAGS $SS_LDFLAGS -framework Accelerate"
COMMON_LIBS="$OMP_LIBS"

# Fix Apple clang OpenMP detection: pass -Xpreprocessor -fopenmp only during compilation,
# never bare -fopenmp into libtool link steps (libomp is linked explicitly via -lomp).
export ac_cv_prog_c_openmp="-Xpreprocessor -fopenmp"

strip_libtool_fopenmp() {
  local dir="$1"
  python3 - "$dir" << 'PY'
import glob, os, sys
root = sys.argv[1]
lt = os.path.join(root, "libtool")
if os.path.exists(lt):
    s = open(lt).read()
    s = s.replace('new_inherited_linker_flags="$new_inherited_linker_flags -fopenmp"', '')
    open(lt, "w").write(s)
for la in glob.glob(os.path.join(root, "src", "**", "*.la"), recursive=True):
    s = open(la).read()
    if "-fopenmp" in s:
        open(la, "w").write(s.replace(" -fopenmp", ""))
PY
}

compile_b4v5_neon() {
  local cfg_inc_dir="$1"
  local out_obj="$2"
  if [ "$ENABLE_OMP" = "--enable-openmp" ] && [ -f "$REPO_ROOT/src/b4v5_simd8.cpp" ]; then
    echo "Compiling ARM64 NEON BSIM4v5 8-lane SoA engine ($(basename "$out_obj"))..."
    clang++ -O3 -std=c++14 -mcpu=native -fPIC \
      -DHAVE_CONFIG_H -DUSE_OMP -DNGSPICE_CUDSS \
      -Xpreprocessor -fopenmp -I"$LIBOMP_PREFIX/include" \
      -I"$REPO_ROOT/src" \
      -I"$cfg_inc_dir" \
      -I"$BUILD_ROOT/ngspice-${NGSPICE_VER}/src/include" \
      -I"$BUILD_ROOT/ngspice-${NGSPICE_VER}/src/spicelib/devices/bsim4v5" \
      -c "$REPO_ROOT/src/b4v5_simd8.cpp" -o "$out_obj"
  fi
}

if [ "$BUILD_CLI" != "0" ]; then
  echo "=== Configuring & building CLI ($PREFIX/bin/ngspice) ==="
  mkdir -p "$BUILD_ROOT/build_cli"
  cd "$BUILD_ROOT/build_cli"
  "$BUILD_ROOT/ngspice-${NGSPICE_VER}/configure" \
    "${COMMON_CONFIGURE_FLAGS[@]}" \
    CC=clang CXX=clang++ \
    CFLAGS="-O3 -mcpu=native" \
    CXXFLAGS="-O3 -mcpu=native" \
    CPPFLAGS="$COMMON_CPPFLAGS" \
    LDFLAGS="$COMMON_LDFLAGS" \
    LIBS="$COMMON_LIBS"
  strip_libtool_fopenmp "$BUILD_ROOT/build_cli"
  compile_b4v5_neon "$BUILD_ROOT/build_cli/src/include" "$BUILD_ROOT/b4v5_simd8_cli.o"
  if [ -f "$BUILD_ROOT/b4v5_simd8_cli.o" ]; then
    printf '\nngspice_LDADD += %s\n' "$BUILD_ROOT/b4v5_simd8_cli.o" >> "$BUILD_ROOT/build_cli/src/Makefile"
  fi
  make -j"$JOBS" CFLAGS="-O3 -mcpu=native -std=gnu11" OPENMP_CFLAGS=""
  strip_libtool_fopenmp "$BUILD_ROOT/build_cli"
  make -C src CFLAGS="-O3 -mcpu=native -std=gnu11" CPPFLAGS="-DNGSPICE_CUDSS" OPENMP_CFLAGS="" ngspice
  make install
fi

if [ "$BUILD_SHARED" != "0" ]; then
  echo "=== Configuring & building shared lib ($PREFIX/lib/libngspice.dylib) ==="
  mkdir -p "$BUILD_ROOT/build_shared"
  cd "$BUILD_ROOT/build_shared"
  "$BUILD_ROOT/ngspice-${NGSPICE_VER}/configure" \
    "${COMMON_CONFIGURE_FLAGS[@]}" \
    --with-ngshared \
    CC=clang CXX=clang++ \
    CFLAGS="-O3 -mcpu=native -fPIC" \
    CXXFLAGS="-O3 -mcpu=native -fPIC" \
    CPPFLAGS="$COMMON_CPPFLAGS" \
    LDFLAGS="$COMMON_LDFLAGS" \
    LIBS="$COMMON_LIBS"
  strip_libtool_fopenmp "$BUILD_ROOT/build_shared"
  compile_b4v5_neon "$BUILD_ROOT/build_shared/src/include" "$BUILD_ROOT/b4v5_simd8_shared.o"
  if [ -f "$BUILD_ROOT/b4v5_simd8_shared.o" ]; then
    printf '\nlibngspice_la_LDFLAGS += -Wl,%s\n' "$BUILD_ROOT/b4v5_simd8_shared.o" >> "$BUILD_ROOT/build_shared/src/Makefile"
  fi
  make -j"$JOBS" CFLAGS="-O3 -mcpu=native -std=gnu11 -fPIC" OPENMP_CFLAGS=""
  strip_libtool_fopenmp "$BUILD_ROOT/build_shared"
  make -C src CFLAGS="-O3 -mcpu=native -std=gnu11 -fPIC" CPPFLAGS="-DNGSPICE_CUDSS" OPENMP_CFLAGS="" libngspice.la
  make install
fi

echo ""
echo "=== macOS Accelerate build complete! ==="
[ "$BUILD_CLI" != "0" ] && echo "CLI Binary : $PREFIX/bin/ngspice"
[ "$BUILD_SHARED" != "0" ] && echo "Shared Lib : $PREFIX/lib/libngspice.dylib"
echo "Test run   : NGSPICE_ACCEL=1 NGSPICE_ACCEL_VERBOSE=1 $PREFIX/bin/ngspice --version"
