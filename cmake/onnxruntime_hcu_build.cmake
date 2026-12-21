# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Verbose commands and failed recipes are printed by Make/Ninja, not by the
# compiler. Filter the generator's output, leaving the recipes intact.
set(_hcu_launcher "${CMAKE_BINARY_DIR}/CMakeFiles/ort-hcu-build")
if(CMAKE_MAKE_PROGRAM STREQUAL _hcu_launcher)
  # Reconfiguring an existing tree, possibly with HCU switched off.
  set(CMAKE_MAKE_PROGRAM "${ORT_HCU_NATIVE_BUILD_TOOL}" CACHE FILEPATH "Native build tool" FORCE)
endif()
if(NOT onnxruntime_USE_HCU OR NOT CMAKE_HOST_UNIX)
  return()
endif()

if(CMAKE_GENERATOR STREQUAL "Unix Makefiles")
  include(CMakeUnixFindMake)
elseif(CMAKE_GENERATOR MATCHES "^Ninja")
  include(CMakeNinjaFindMake)
else()
  return()
endif()
if(CMAKE_MAKE_PROGRAM)
  set(ORT_HCU_NATIVE_BUILD_TOOL "${CMAKE_MAKE_PROGRAM}" CACHE INTERNAL "Native HCU build tool")
  configure_file("${CMAKE_CURRENT_LIST_DIR}/hcu_build_launcher.sh.in" "${_hcu_launcher}"
                 @ONLY FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  set(CMAKE_MAKE_PROGRAM "${_hcu_launcher}" CACHE FILEPATH "HCU build launcher" FORCE)
endif()
