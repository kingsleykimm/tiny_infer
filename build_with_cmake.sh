#!/bin/bash
# Script to build the project using CMake and generate compile_commands.json

set -e

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}=== Building qwen2.c with CMake ===${NC}"

# Create build directory
BUILD_DIR="build_cmake"
if [ ! -d "$BUILD_DIR" ]; then
    echo -e "${GREEN}Creating build directory: $BUILD_DIR${NC}"
    mkdir -p "$BUILD_DIR"
fi

cd "$BUILD_DIR"

# Configure CMake with compile_commands.json generation
echo -e "${GREEN}Configuring CMake...${NC}"
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_CUDA_COMPILER=$(which nvcc) \
    -DPRECISION=${PRECISION:-BF16}

# Build
echo -e "${GREEN}Building...${NC}"
cmake --build . -j$(nproc)

# # Copy compile_commands.json to root
# if [ -f "compile_commands.json" ]; then
#     echo -e "${GREEN}Copying compile_commands.json to project root...${NC}"
#     cp compile_commands.json ..
#     echo -e "${GREEN}✓ compile_commands.json generated successfully${NC}"
# else
#     echo -e "${YELLOW}⚠ Warning: compile_commands.json not found${NC}"
#     exit 1
# fi

echo -e "${BLUE}=== Build complete ===${NC}"
echo -e "${YELLOW}Note: Restart your IDE or clangd to pick up the new compile_commands.json${NC}"
