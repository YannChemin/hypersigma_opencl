# Turn one .cl file into a C string header, so the library carries its
# kernels and never reads them from disk at run time.
# Adapted from yolo_opencl/cmake/embed_kernels.cmake: the symbol name is
# <basename>_cl instead of a fixed kernels_cl, so a project can embed
# several kernel files. Set IN (the .cl file) and OUT (the header) and
# include() this file once per kernel.
# SPDX-License-Identifier: Unlicense
get_filename_component(_name "${IN}" NAME_WE)
file(READ "${IN}" content)
string(REPLACE "\\" "\\\\" content "${content}")
string(REPLACE "\"" "\\\"" content "${content}")
string(REPLACE "\n" "\\n\"\n\"" content "${content}")
file(WRITE "${OUT}"
     "/* Generated from ${_name}.cl. Do not edit. */\nstatic const char ${_name}_cl[] =\n\"${content}\";\n")