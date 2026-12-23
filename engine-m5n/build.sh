#!/bin/bash
# build.sh [OUT] : build engine-m5n (Mistral 5 Nano on two P100) with nvcc for sm_60.
#   ARCH=sm_61 bash engine-m5n/build.sh     # Titan Xp and other GP102 / GP104 cards (README.md, "Other cards")
# The engine knows what it was built for: only an sm_60 build reads prompts in FP16 by default (serve/run_server.sh).
# Guarded like q4e's gradi.sh: no build under 30 GiB free RAM, and nvcc stops when MemAvailable falls under 20 GiB.
set -u
D=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$D/m5n}
avail() { awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo; }
[ "$(avail)" -lt 30 ] && { echo "build: only $(avail) GiB free, no build"; exit 1; }
CXX=${CXX:-g++-13}
ARCH=${ARCH:-sm_60}
[[ "$ARCH" =~ ^sm_[0-9]+$ ]] || { echo "build: ARCH=$ARCH: sm_60 (the default) or sm_61"; exit 1; }
(nice -n 5 nvcc -O3 -std=c++17 -arch="$ARCH" -DM5N_ARCH="${ARCH#sm_}" -ccbin "$CXX" -diag-suppress 177 -lineinfo -o "$OUT.new" "$D/src/m5n.cu" "$D/src/gguf_min.cpp" "$D/src/q4e_serve.cpp" -lcublas > "$OUT.log" 2>&1) &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ "$(avail)" -lt 20 ]; then echo "build: RAM low ($(avail) GiB), stopped"; pkill -P $P; kill $P; exit 1; fi
  sleep 2
done
wait $P
grep -iE "error|warning" "$OUT.log" | head -30
[ -x "$OUT.new" ] && mv "$OUT.new" "$OUT" && echo "build: $OUT ($ARCH)"
