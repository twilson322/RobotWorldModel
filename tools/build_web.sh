#!/bin/sh
# Builds the player for the browser. usage: tools/build_web.sh <folder>. It needs Emscripten.
set -e
exports=_malloc,_free
for name in open get_table set_table step reward draw reach; do exports=$exports,_world_$name; done
for name in begin see dream paint dots act reward; do exports=$exports,_mind_$name; done
em++ -std=c++20 -O3 -ffast-math -msimd128 --no-entry -sSTANDALONE_WASM -sALLOW_MEMORY_GROWTH=1 \
    -sEXPORTED_FUNCTIONS="$exports" src/api.cpp -o "$1/play.wasm"
