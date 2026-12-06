# Stub: torch_hip's exported link interface names roc::hipsparselt, but the host
# ROCm 10.2 SDK has no hipSPARSELt. torch ships its own libhipsparselt.so (loaded
# via libtorch_hip.so), and vLLM never calls hipSPARSELt directly, so an empty
# INTERFACE target is enough to satisfy CMake.
set(hipsparselt_FOUND TRUE)
set(hipsparselt_VERSION "0.0.0-stub")
if(NOT TARGET roc::hipsparselt)
  add_library(roc::hipsparselt INTERFACE IMPORTED)
endif()
