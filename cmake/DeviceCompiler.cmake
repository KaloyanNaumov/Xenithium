# The device compiler check at configure time. Every SYCL link hands the kernels to ocloc (the one on PATH), which
# compiles them with IGC (libigc.so.2, found the way the loader finds it). The engine is tested with one IGC, the
# libigc2 version docker/deps.lock names; other versions have built kernels into wrong results or refused to build
# them. Distributions ship their own IGC, so another version is not refused: the warning names it, the tested one and
# the GPU gates that catch a bad build of the kernels.

# The tested IGC version: the libigc2 line of docker/deps.lock (the same file scripts/install-deps.sh installs from).
function(xenithium_tested_igc_version out)
  file(STRINGS ${PROJECT_SOURCE_DIR}/docker/deps.lock lock_line REGEX "^libigc2 ")
  string(REGEX MATCH "^libigc2 ([0-9]+\\.[0-9]+\\.[0-9]+)" matched "${lock_line}")
  if(NOT matched)
    message(FATAL_ERROR "docker/deps.lock has no 'libigc2 <version>' line; the device compiler check reads the tested "
                        "IGC version from it")
  endif()
  set(${out} ${CMAKE_MATCH_1} PARENT_SCOPE)
endfunction()

function(xenithium_check_device_compiler)
  xenithium_tested_igc_version(tested)
  set(gates "ctest --test-dir <build dir> -L gpu -R '^(moe|wire|gqa)$' --output-on-failure")
  find_program(ocloc ocloc NO_CACHE)
  if(NOT ocloc)
    message(WARNING "No ocloc on PATH: the SYCL link compiles the kernels with it. scripts/install-deps.sh installs "
                    "intel-ocloc with IGC ${tested}.")
    return()
  endif()
  # LD_LIBRARY_PATH first, as the loader searches it before the system directories
  string(REPLACE ":" ";" loader_dirs "$ENV{LD_LIBRARY_PATH}")
  find_library(libigc NAMES libigc.so.2 HINTS ${loader_dirs} NO_CACHE)
  if(NOT libigc)
    message(WARNING "${ocloc} found, but no libigc.so.2 (IGC, the compiler ocloc runs). scripts/install-deps.sh "
                    "installs libigc2 ${tested}.")
    return()
  endif()
  # the version is in the library's file name (libigc.so.2.41.15+0); some packages put only major.minor there
  file(REAL_PATH ${libigc} igc_file)
  string(REGEX MATCH "libigc\\.so\\.([0-9]+\\.[0-9]+\\.[0-9]+)" matched "${igc_file}")
  set(found ${CMAKE_MATCH_1})
  if(matched AND found VERSION_EQUAL tested)
    message(STATUS "Device compiler: IGC ${found} (${igc_file}), the tested version")
    return()
  endif()
  if(NOT matched)
    set(found "of unknown version")
  endif()
  message(WARNING "Device compiler: IGC ${found} (${igc_file}) is not the tested IGC ${tested} (docker/deps.lock). "
                  "The kernels are compiled by it; other IGC versions have built some into wrong results or failed to "
                  "build them (README.md, \"Device compiler versions\"). After the build, check them on the cards: "
                  "${gates}")
endfunction()
