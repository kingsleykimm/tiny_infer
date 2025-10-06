#!/bin/bash
# Universal script to generate compile_commands.json for CUDA-aware IntelliSense
# This script supports multiple methods: CMake (preferred), Bear (Makefile wrapper), or manual generation

set -e

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}=== Generating compile_commands.json for CUDA IntelliSense ===${NC}"

# Method 1: Try CMake (preferred method)
if command -v cmake &> /dev/null; then
    echo -e "${GREEN}Method 1: Using CMake (recommended)${NC}"
    
    BUILD_DIR="build_cmake"
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    
    echo -e "${GREEN}Configuring CMake...${NC}"
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DCMAKE_CUDA_COMPILER=$(which nvcc 2>/dev/null || echo "nvcc") \
        -DPRECISION=${PRECISION:-BF16}
    
    if [ -f "compile_commands.json" ]; then
        echo -e "${GREEN}Copying compile_commands.json to project root...${NC}"
        cp compile_commands.json ..
        cd ..
        echo -e "${GREEN}✓ Successfully generated compile_commands.json using CMake${NC}"
        exit 0
    else
        echo -e "${RED}✗ CMake did not generate compile_commands.json${NC}"
        cd ..
    fi
fi

# Method 2: Try Bear (Makefile interceptor)
if command -v bear &> /dev/null; then
    echo -e "${GREEN}Method 2: Using Bear to intercept Makefile commands${NC}"
    
    # Clean first
    make clean 2>/dev/null || true
    
    # Use Bear to capture build commands
    echo -e "${GREEN}Running: bear -- make tests${NC}"
    bear -- make tests
    
    if [ -f "compile_commands.json" ]; then
        echo -e "${GREEN}✓ Successfully generated compile_commands.json using Bear${NC}"
        exit 0
    else
        echo -e "${RED}✗ Bear did not generate compile_commands.json${NC}"
    fi
fi

# Method 3: Manual generation (fallback)
echo -e "${YELLOW}Method 3: Generating compile_commands.json manually${NC}"
echo -e "${YELLOW}Note: Installing 'bear' (apt install bear) or using CMake is recommended for better accuracy${NC}"

# Get CUDA path
CUDA_PATH=$(which nvcc 2>/dev/null | xargs dirname | xargs dirname)
if [ -z "$CUDA_PATH" ]; then
    CUDA_PATH="/usr/local/cuda"
fi

# Get GPU compute capability
GPU_COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.')
if [ -z "$GPU_COMPUTE_CAP" ]; then
    GPU_COMPUTE_CAP="89"  # Default to sm_89
fi

# Generate compile_commands.json manually
cat > compile_commands.json << EOF
[
EOF

# Add entries for all source files
FIRST=true
for file in test/*.cpp qwen2c/*.cpp run_qwen2.cpp; do
    if [ -f "$file" ]; then
        if [ "$FIRST" = true ]; then
            FIRST=false
        else
            echo "," >> compile_commands.json
        fi
        
        cat >> compile_commands.json << ENTRY
  {
    "directory": "$(pwd)",
    "command": "nvcc -std=c++17 -O3 --threads=0 --use_fast_math --generate-code arch=compute_${GPU_COMPUTE_CAP},code=[compute_${GPU_COMPUTE_CAP},sm_${GPU_COMPUTE_CAP}] -I$(pwd) -I$(pwd)/qwen2c -I${CUDA_PATH}/include --cuda-path=${CUDA_PATH} --cuda-gpu-arch=sm_${GPU_COMPUTE_CAP} -DENABLE_BF16 -x cu $file -o ${file%.cpp}.o",
    "file": "$(pwd)/$file"
  }
ENTRY
    fi
done

echo "" >> compile_commands.json
echo "]" >> compile_commands.json

echo -e "${GREEN}✓ Generated compile_commands.json manually${NC}"
echo -e "${YELLOW}⚠ Manual generation may be less accurate than CMake or Bear methods${NC}"
echo -e "${YELLOW}⚠ Consider installing bear: sudo apt install bear${NC}"

echo -e ""
echo -e "${BLUE}=== Generation complete ===${NC}"
echo -e "${YELLOW}Next steps:${NC}"
echo -e "  1. Restart Cursor/VS Code or reload the window"
echo -e "  2. Install clangd extension if not already installed"
echo -e "  3. Check that clangd is using the compile_commands.json (look for status in bottom bar)"
echo -e ""
echo -e "${YELLOW}To keep IntelliSense fresh:${NC}"
echo -e "  - Re-run this script whenever you change build flags or add new files"
echo -e "  - Use: ./generate_compile_commands.sh"
