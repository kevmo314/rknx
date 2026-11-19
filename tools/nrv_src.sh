#!/bin/bash
# Work with the RKNRV firmware sources the rknn3 toolkit generates (per layer C, encrypted .nrvsrc/.nrvhdr/.nrvS).
# Run inside the toolkit container. The toolkit builds in /tmp/tmp*/compiler_dumps and deletes it afterwards, so
# `capture` copies it while a build runs; `decrypt` turns one shape/core into self-contained preprocessed C using the
# toolchain's own -fdecrypt-source; `build` rebuilds a shape/core firmware from the plain sources (edit them first).
#
#   nrv_src.sh capture <dest>                  # run in the background during a toolkit build; final copy wins
#   nrv_src.sh decrypt <dumps> <shape> <core>  # -> <dumps>/plain/src/dyn_shape<S>/core_<C>/*.c (+ boot .S)
#   nrv_src.sh build   <dumps> <shape> <core>  # -> <dumps>/plain/build/dyn_shape<S>/core_<C>/generate_model.bin
# Then: python3 tools/rknx_tool.py patch-fw in.rknn out.rknn <dumps>/plain   (shape<S>_core<C>.bin layout:
#   copy generate_model.bin to <dumps>/plain/shape<S>_core<C>.bin).
set -euo pipefail
cmd=${1:-}
if [ "$#" -gt 0 ]; then shift; fi
if [ "$cmd" = decrypt ] || [ "$cmd" = build ]; then
  TC=${RKNRV_TOOLCHAIN_ROOT_PATH:?Set RKNRV_TOOLCHAIN_ROOT_PATH to the RKNRV toolchain directory}
fi
mkvars() {  # make variables the toolkit passes (decode/prefill LLM graphs: 9 inputs, KV cache params on)
  echo "BUILD_TYPE=release RKNRV_TOOLCHAIN_ROOT_PATH=$TC SRC_DIR=src/dyn_shape$1/core_$2 BUILD_DIR=build/dyn_shape$1/core_$2" \
       "RKNRV_EXEC_TYPE=1 RKNRV_MODEL_INPUT_NUM=${NRV_INPUTS:-9} RKNRV_MODEL_OUTPUT_NUM=${NRV_OUTPUTS:-1} RKNRV_PLATFORM=P1" \
       "ENABLE_DTCM=${NRV_DTCM:-1} ENABLE_LORA_PARAMS=0 ENABLE_CACHE_PARAMS=1 ENABLE_PROFILE_PARAMS=0 FPGA_PLATFORM=0"
}
case $cmd in
capture)
  # Pin to the first compiler_dumps directory that appears after start, so concurrent builds never mix.
  dest=$1; mkdir -p "$dest"; old=$(ls -d /tmp/tmp*/compiler_dumps 2>/dev/null || true); d=""
  while [ -z "$d" ]; do d=$(ls -dt /tmp/tmp*/compiler_dumps 2>/dev/null | grep -vxF "$old" | head -1 || true); sleep 1; done
  echo "capturing $d" >&2
  while [ -d "$d" ]; do rsync -a "$d/" "$dest/" 2>/dev/null || true; sleep 2; done ;;
decrypt)
  D=$1; S=$2; C=$3; cd "$D"
  # Turn every compile in a dry run into a preprocess (-E -P) of the same file with the same flags.
  make -n -B $(mkvars $S $C) NRV_USE_ENCRYPTION=1 NRV_SRC_EXT=nrvsrc NRV_HEADER_EXT=nrvhdr NRV_ASM_EXT=nrvS 2>/dev/null |
  grep -E " -c [^ ]+\.nrv(src|S) -o " | while read -r line; do
    src=$(sed -E 's/.* -c ([^ ]+) -o .*/\1/' <<<"$line")
    out=plain/${src%.nrv*}; [ "${src##*.}" = nrvS ] && out=$out.S || out=$out.c
    mkdir -p "$(dirname "$out")"
    pp=$(sed -E 's/ -c ([^ ]+) -o [^ ]+/ -E -P \1 -o '"${out//\//\\/}"'/; s/ -MD( |$)/ /; s/ -M[TF] [^ ]+//g' <<<"$line")
    eval "$pp"
  done
  echo "plain sources: $(find plain -name '*.c' -path "*dyn_shape$S/core_$C*" | wc -l) for shape $S core $C" ;;
build)
  D=$1; S=$2; C=$3; cd "$D"
  # Plain mode: no includes needed (sources are preprocessed); reuse the Makefile with encryption off.
  cp -rn Makefile common kernel rccl stub plain/ 2>/dev/null || true
  sed -i 's/ -Werror//' plain/Makefile   # macro-expanded sources trip -Wunused-value; codegen is unaffected
  mkdir -p plain/boot; cp -n boot/*.lds boot/*.nrvhdr plain/boot/ 2>/dev/null || true
  cd plain && make $(mkvars $S $C) NRV_USE_ENCRYPTION=0 -j8 >/dev/null
  ls -la build/dyn_shape$S/core_$C/generate_model.bin ;;
*) echo "usage: $0 capture|decrypt|build ..." >&2; exit 1 ;;
esac
