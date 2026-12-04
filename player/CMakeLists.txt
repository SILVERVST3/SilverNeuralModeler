cmake_minimum_required(VERSION 3.22)
project(SilverNeuralPlayer VERSION 1.0.1 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()
add_executable(neural_level_match tests/level_match.cpp)
target_include_directories(neural_level_match PRIVATE .)
add_test(NAME engine_level_match COMMAND neural_level_match)
add_subdirectory(engine)
add_executable(neural_rate tests/rate_adapter.cpp)
target_link_libraries(neural_rate PRIVATE Silver::NeuralEngine)
add_test(NAME engine_rate_adapter COMMAND neural_rate)
add_executable(neural_simd tests/simd.cpp)
target_link_libraries(neural_simd PRIVATE Silver::NeuralEngine)
add_test(NAME engine_simd COMMAND neural_simd)
add_executable(neural_performance tests/performance.cpp)
target_link_libraries(neural_performance PRIVATE Silver::NeuralEngine)
add_executable(neural_parity tests/parity.cpp)
target_link_libraries(neural_parity PRIVATE Silver::NeuralEngine)
add_test(NAME engine_selftest COMMAND neural_parity)
option(SILVER_BUILD_PLUGIN "Build JUCE VST3" ON)
if(SILVER_BUILD_PLUGIN)
  include(FetchContent)
  FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.6 GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(JUCE)
  juce_add_plugin(SilverNeuralPlayer
    COMPANY_NAME "SilverVST3"
    BUNDLE_ID com.silvervst3.neuralplayer
    PLUGIN_MANUFACTURER_CODE Slvr
    PLUGIN_CODE Snpl
    FORMATS VST3
    PRODUCT_NAME "Silver Neural Player"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE)
  target_sources(SilverNeuralPlayer PRIVATE Plugin.cpp)
  target_compile_definitions(SilverNeuralPlayer PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
  target_link_libraries(SilverNeuralPlayer PRIVATE Silver::NeuralEngine juce::juce_audio_utils juce::juce_dsp
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
endif()

option(SILVER_BUILD_CAPTURE_HOST "Build experimental offline VST3 host" OFF)
if(SILVER_BUILD_CAPTURE_HOST)
  if(NOT SILVER_BUILD_PLUGIN)
    message(FATAL_ERROR "Enable SILVER_BUILD_PLUGIN for the combined integration build")
  endif()
  add_subdirectory(../host silver_capture_host)
endif()
