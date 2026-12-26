include(FetchContent)

FetchContent_Declare(
  json
  URL https://github.com/nlohmann/json/releases/download/v3.10.1/json.tar.xz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(json)

target_include_directories(TorchMLIRTorchPasses
  PRIVATE
    ${json_SOURCE_DIR}/single_include
)