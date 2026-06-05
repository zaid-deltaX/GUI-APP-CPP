cmake_minimum_required(VERSION 3.16)

project(edgeai-app)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

find_package(Qt5 REQUIRED COMPONENTS Widgets)
find_package(OpenCV REQUIRED)

set(ONNXRUNTIME_ROOT ${CMAKE_SOURCE_DIR}/onnxruntime-linux-x64-1.20.1)

add_executable(
    edgeai-app
    src/main.cpp
    src/gui/MainWindow.cpp
    src/detector/DetectorWrapper.cpp
)

target_include_directories(
    edgeai-app
    PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_ROOT}/include
    src/gui
    src/detector
)

target_compile_definitions(
    edgeai-app
    PRIVATE
    APP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_link_libraries(
    edgeai-app
    Qt5::Widgets
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so
)
