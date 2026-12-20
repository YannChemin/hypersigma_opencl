# hypersigma_opencl: HyperSIGMA inference with OpenCL.
# The work plan is in TODO.md; targets are added phase by phase (P2 kernels,
# P4/P5 encoders, P9 the library, CLI and Python module). P1 adds the
# torch-zip weight reader and its error channel as a static library plus a
# unit-test binary.
# SPDX-License-Identifier: Unlicense
cmake_minimum_required(VERSION 3.16)
project(hscl VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Dependencies are found when the first target needs them:
#   GDAL + GRASS raster3d for the P3 cube readers, cblas for the CPU
#   profile.
find_package(OpenCL REQUIRED)  # P2 kernels.
find_package(CURL REQUIRED)    # P1.4 weight fetch.
find_package(PkgConfig REQUIRED)
pkg_check_modules(GDAL REQUIRED gdal) # P3 GeoTIFF/ENVI reader.

# P3: GRASS raster3d reader backend. Links the bundled raster3d library
# of a GRASS 8.x installation (the standalone libras3d cannot open
# GRASS 8.6 grid3 maps - TODO.md risk 9). Disabled with a warning when
# the prefix is missing; reading GRASS maps then fails loudly at
# runtime with HSCL_E_UNSUPPORTED.
option(HSCL_WITH_GRASS "Build the GRASS raster3d reader backend" ON)
set(HSCL_GRASS_PREFIX "/usr/local/grass86" CACHE PATH
    "GRASS installation prefix (bundled libgrass_g3d)")
set(HSCL_GRASS_FOUND OFF)

if(HSCL_WITH_GRASS)
  find_path(HSCL_GRASS_INCLUDE_DIR grass/raster3d.h
            PATHS ${HSCL_GRASS_PREFIX}/include NO_DEFAULT_PATH)
  find_library(HSCL_GRASS_G3D_LIBRARY NAMES grass_g3d
               PATHS ${HSCL_GRASS_PREFIX}/lib NO_DEFAULT_PATH)
  find_library(HSCL_GRASS_GIS_LIBRARY NAMES grass_gis
               PATHS ${HSCL_GRASS_PREFIX}/lib NO_DEFAULT_PATH)
  if(HSCL_GRASS_INCLUDE_DIR AND HSCL_GRASS_G3D_LIBRARY AND
     HSCL_GRASS_GIS_LIBRARY)
    set(HSCL_GRASS_FOUND ON)
    # The bundled GRASS libraries live outside the system linker path;
    # bake their directory into build-tree binaries (and, at P9, into
    # libhscl.so.0).
    set(CMAKE_BUILD_RPATH "${HSCL_GRASS_PREFIX}/lib")
    set(CMAKE_INSTALL_RPATH "${HSCL_GRASS_PREFIX}/lib")
  else()
    message(WARNING
            "GRASS not found under ${HSCL_GRASS_PREFIX} (need "
            "include/grass/raster3d.h and lib/libgrass_g3d); the "
            "raster3d reader backend is disabled. Set "
            "-DHSCL_GRASS_PREFIX=... or -DHSCL_WITH_GRASS=OFF.")
  endif()
endif()

# P1-P8: error channel + torch-zip reader + .hscl converter + weight
# fetch + OpenCL backend + the encoders, denoising, features, heads
# and labels. P9: one compilation unit set, linked twice - the static
# archive hscl_core keeps every internal symbol (the unit tests link
# it) and libhscl.so.0 exports only the HSCL_EXPORT public API of
# include/hscl.h (-fvisibility=hidden).
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
  COMMAND ${CMAKE_COMMAND}
          -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.cl
          -DOUT=${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernels.cmake
  DEPENDS src/kernels.cl cmake/embed_kernels.cmake
  COMMENT "Embedding OpenCL kernels")

add_library(hscl_objs OBJECT
  src/api.c
  src/err.c
  src/pth.c
  src/convert.c
  src/download.c
  src/prog.c
  src/ocl.c
  src/spectral.c
  src/reader.c
  src/prep.c
  src/vit.c
  src/denoise.c
  src/spat.c
  src/spec.c
  src/pca.c
  src/features.c
  src/heads.c
  src/labels.c
  ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
)
target_include_directories(hscl_objs PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_BINARY_DIR}
)
target_include_directories(hscl_objs PRIVATE ${GDAL_INCLUDE_DIRS})
target_link_libraries(hscl_objs PUBLIC CURL::libcurl OpenCL::OpenCL)
target_link_libraries(hscl_objs PRIVATE ${GDAL_LIBRARIES})
if(HSCL_GRASS_FOUND)
  target_include_directories(hscl_objs PRIVATE ${HSCL_GRASS_INCLUDE_DIR})
  target_link_libraries(hscl_objs PRIVATE
    ${HSCL_GRASS_G3D_LIBRARY} ${HSCL_GRASS_GIS_LIBRARY})
  target_compile_definitions(hscl_objs PRIVATE
    HSCL_HAVE_GRASS=1
    HSCL_GRASS_GISBASE="${HSCL_GRASS_PREFIX}")
endif()
target_compile_options(hscl_objs PRIVATE -Wall -Wextra -fvisibility=hidden)
# The shared library links the same objects: compile them position
# independent (also required for the thread-local error buffer).
set_target_properties(hscl_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The static archive: internal symbols stay visible for the tests.
add_library(hscl_core STATIC $<TARGET_OBJECTS:hscl_objs>)
target_include_directories(hscl_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(hscl_core PUBLIC CURL::libcurl OpenCL::OpenCL)
target_link_libraries(hscl_core PRIVATE ${GDAL_LIBRARIES})
if(HSCL_GRASS_FOUND)
  target_link_libraries(hscl_core PRIVATE
    ${HSCL_GRASS_G3D_LIBRARY} ${HSCL_GRASS_GIS_LIBRARY})
endif()

# P9: the shared library - only HSCL_EXPORT symbols leave it. The
# GRASS prefix is baked into the RPATH (set above), like the tests.
add_library(hscl SHARED $<TARGET_OBJECTS:hscl_objs>)
set_target_properties(hscl PROPERTIES
  OUTPUT_NAME hscl
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
  C_VISIBILITY_PRESET hidden
)
target_include_directories(hscl PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(hscl PRIVATE
  CURL::libcurl OpenCL::OpenCL ${GDAL_LIBRARIES})
if(HSCL_GRASS_FOUND)
  target_link_libraries(hscl PRIVATE
    ${HSCL_GRASS_G3D_LIBRARY} ${HSCL_GRASS_GIS_LIBRARY})
endif()

# P9: packaging - pkg-config and a CMake package config (find_package
# (hscl) gives the imported target hscl::hscl).
configure_file(hscl.pc.in hscl.pc @ONLY)
configure_package_config_file(
  cmake/hsclConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/hsclConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/hscl
)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/hsclConfigVersion.cmake
  COMPATIBILITY SameMajorVersion
)

install(TARGETS hscl
  EXPORT hsclTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(EXPORT hsclTargets
  NAMESPACE hscl::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/hscl
)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/hsclConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/hsclConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/hscl
)
install(FILES include/hscl.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/hscl.pc
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
install(FILES doc/hscl.1 DESTINATION ${CMAKE_INSTALL_MANDIR}/man1 OPTIONAL)
install(FILES doc/libhscl.3 DESTINATION ${CMAKE_INSTALL_MANDIR}/man3)

# P9: the hscl command - a thin layer over the public API only: it
# links libhscl and touches no internal symbol.
add_executable(hscl-cli cli/hscl.c)
set_target_properties(hscl-cli PROPERTIES OUTPUT_NAME hscl)
target_link_libraries(hscl-cli PRIVATE hscl m)
target_compile_options(hscl-cli PRIVATE -Wall -Wextra)
install(TARGETS hscl-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# P10: the performance harness - likewise public API only; not
# installed (a development tool, like the test binaries below).
add_executable(hscl-bench tools/bench.c)
target_link_libraries(hscl-bench PRIVATE hscl m)
target_compile_options(hscl-bench PRIVATE -Wall -Wextra)

# P1.2/P1.3: unit-test binaries; tests/test_pth.py and
# tests/test_convert.py drive them against tools/pthshapes.py and
# PyTorch on the real checkpoints.
add_executable(test_pth tests/test_pth.c)
target_link_libraries(test_pth PRIVATE hscl_core)
target_compile_options(test_pth PRIVATE -Wall -Wextra)

add_executable(test_convert tests/test_convert.c)
target_link_libraries(test_convert PRIVATE hscl_core)
target_compile_options(test_convert PRIVATE -Wall -Wextra)

add_executable(test_download tests/test_download.c)
target_link_libraries(test_download PRIVATE hscl_core)
target_compile_options(test_download PRIVATE -Wall -Wextra)

# P2: OpenCL kernels, unit-tested against host references computed in
# double precision; tests/test_kernels.py drives the binary on the
# available devices.
add_executable(test_kernels tests/test_kernels.c)
target_link_libraries(test_kernels PRIVATE hscl_core m)
target_compile_options(test_kernels PRIVATE -Wall -Wextra)

# P3: spectral resampling, cube readers and preprocessing; the Python
# drivers (tests/test_spectral.py, tests/test_reader.py) cross-check
# against numpy and the P0.4 golden windows.
add_executable(test_spectral tests/test_spectral.c)
target_link_libraries(test_spectral PRIVATE hscl_core m)
target_compile_options(test_spectral PRIVATE -Wall -Wextra)

add_executable(test_reader tests/test_reader.c)
target_link_libraries(test_reader PRIVATE hscl_core m)
target_include_directories(test_reader PRIVATE ${GDAL_INCLUDE_DIRS})
target_link_libraries(test_reader PRIVATE ${GDAL_LIBRARIES})
target_compile_options(test_reader PRIVATE -Wall -Wextra)

add_executable(test_prep tests/test_prep.c)
target_link_libraries(test_prep PRIVATE hscl_core m)
target_compile_options(test_prep PRIVATE -Wall -Wextra)

# P4: the spatial encoder, validated against the P0.4 golden dumps;
# tests/test_spat.py drives the binary (fp32/fp16, auto/cpu profiles).
add_executable(test_spat tests/test_spat.c)
target_link_libraries(test_spat PRIVATE hscl_core m)
target_compile_options(test_spat PRIVATE -Wall -Wextra)

# P5: the spectral encoder, same pattern (tests/test_spec.py).
add_executable(test_spec tests/test_spec.c)
target_link_libraries(test_spec PRIVATE hscl_core m)
target_compile_options(test_spec PRIVATE -Wall -Wextra)

# P8: the denoising graph and the full-cube pipeline; tests/test_denoise.py
# drives the binary (stage goldens + synthetic-noise PSNR/SAM).
add_executable(test_denoise tests/test_denoise.c)
target_link_libraries(test_denoise PRIVATE hscl_core m)
target_compile_options(test_denoise PRIVATE -Wall -Wextra)

# P6: the feature products (pipeline + PCA + writers); tests/
# test_features.py drives the binary and cross-checks against numpy.
# The GeoTIFF read-back goes through GDAL (the test venv has no GDAL
# bindings), so the binary links it directly.
add_executable(test_features tests/test_features.c)
target_link_libraries(test_features PRIVATE hscl_core m)
target_include_directories(test_features PRIVATE ${GDAL_INCLUDE_DIRS})
target_link_libraries(test_features PRIVATE ${GDAL_LIBRARIES})
target_compile_options(test_features PRIVATE -Wall -Wextra)

# P7: the host heads (k-means, the probes, change / search) and the
# label inputs; tests/test_heads.py drives the binary and cross-checks
# against numpy / scipy. The label raster round-trip goes through GDAL
# (the test venv has no GDAL bindings), so the binary links it directly.
add_executable(test_heads tests/test_heads.c)
target_link_libraries(test_heads PRIVATE hscl_core m)
target_include_directories(test_heads PRIVATE ${GDAL_INCLUDE_DIRS})
target_link_libraries(test_heads PRIVATE ${GDAL_LIBRARIES})
target_compile_options(test_heads PRIVATE -Wall -Wextra)
