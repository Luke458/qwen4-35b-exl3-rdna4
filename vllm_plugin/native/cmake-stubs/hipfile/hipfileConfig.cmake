# Stub: torch 2.14 LoadHIP.cmake REQUIREs hipfile when ROCm >= 7.14, but the host
# ROCm 10.2 SDK does not ship hipFile. Neither torch's exported targets nor vLLM
# use it, so satisfy find_package with an empty package.
set(hipfile_FOUND TRUE)
set(hipfile_VERSION "0.0.0-stub")
