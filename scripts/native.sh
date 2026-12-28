#!/usr/bin/env bash
# Build in the private work tree, never write binaries into the checkout.
set -euo pipefail
cd "$1"
if [[ -z ${CXX:-} ]]; then
  for c in g++-13 g++-12 g++-14 g++; do
    if command -v "$c" >/dev/null; then CXX=$c; break; fi
  done
fi
printf '_Float16 x;\n' | "$CXX" -std=c++17 -x c++ -fsyntax-only - || {
  echo 'Need g++ 12 or later with _Float16. Set CXX=g++-13.' >&2; exit 1;
}
cxx=("$CXX" -std=c++17 -O3 -fPIC -shared)
"${cxx[@]}" pack.cpp -o libscale.so
"${cxx[@]}" -fopenmp pack10.cpp -o pack10.so
"${cxx[@]}" scale09.cpp -o scale09.so
"${cxx[@]}" vmm12.cpp -I"$CUDA_HOME/include" -l:libcuda.so.1 -o libvmm12.so
nv=(nvcc -ccbin "$CXX" -std=c++17 -O3 -arch=sm_89 --cubin)
"${nv[@]}" lookup10.cu -o lookup10.cubin
"${nv[@]}" -DNW=8 -DDU=4 -Xptxas=-v draft19.cu -o d1984.cubin
base=(-DGW=8 -DDW=8 -DBYTECODE=2)
"${nv[@]}" "${base[@]}" -DUNROLL_COUNT=4 -DSTREAM=2 opts09.cu -o sF4-8-8-2.z09.cubin
"${nv[@]}" "${base[@]}" -DROWS=8 -DUNROLL_COUNT=4 dualm09.cu -o grouppair8u4w8.z09.cubin
"${nv[@]}" "${base[@]}" -DROWS=8 mma09.cu -o groupmma8.z09.cubin
"${nv[@]}" "${base[@]}" -DROWS=4 -DUNROLL_COUNT=4 -DSTREAM=2 -Xptxas=-v quaddec.cu -o groupduoq4.z09.cubin
"${nv[@]}" "${base[@]}" -DROWS=16 -DUNROLL_COUNT=4 -DFAST14=1 -Xptxas=-v dualm15.cu -o group15r16u4.z09.cubin
fast=(-DSCOLD=0 -DFAST14=1 -DLOOK17=0 -DSC17=2 -DPRESCALE=0 -DLUT18=0)
"${nv[@]}" "${fast[@]}" -DSHORT17=24 -DGW=2 -DDW=1 -DBYTECODE=2 -DROWS=56 -DUNROLL_COUNT=1 -Xptxas=-v fp18.cu -o group17a21q56.z09.cubin
verify=(-DGW=8 -DDW=2 -DLANE=1 -DUNROLL_COUNT=2 -DPF19=0 -DROWS=8 -DSWZ=0 -DFASTEND=0 -DSTYLE=1 -DNEWMID=1 -DFASTS=0 -DPOST=3 -DPACK=0 -DXTRA=1)
"${nv[@]}" "${fast[@]}" "${verify[@]}" -DORDER=2 -DFIX24=0 -Xptxas=-v v26.cu -o v1982230112a24.z09.cubin
"${nv[@]}" "${fast[@]}" "${verify[@]}" -DORDER=0 -DFIX24=2 -Xptxas=-v v26.cu -o v1982k020a24.z09.cubin
