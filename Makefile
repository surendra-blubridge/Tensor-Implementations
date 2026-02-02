# =============================================================================
# Configuration
# =============================================================================
CXX = g++
NVCC = nvcc
SRCDIR := src
OBJDIR := lib/objects
LIBDIR := lib
TARGET_A := $(LIBDIR)/libtensor.a
TARGET_SO := $(LIBDIR)/libtensor.so

# =============================================================================
# CUDA auto-detection (Ubuntu + Arch portable)
# =============================================================================
CUDA_NVCC := $(shell which nvcc 2>/dev/null)

ifeq ($(CUDA_NVCC),)
$(error nvcc not found. CUDA toolkit is not installed or not in PATH)
endif

CUDA_ROOT := $(shell dirname $(shell dirname $(CUDA_NVCC)))
CUDA_INC  := $(CUDA_ROOT)/include
CUDA_LIB  := $(CUDA_ROOT)/lib64


CPPFLAGS = -Iinclude -I$(CUDA_INC) -DWITH_CUDA 
CXXFLAGS = -std=c++20 -fPIC -Wall -Wextra -g -O3 -fopenmp
NVCCFLAGS = -std=c++20 -Xcompiler="-fPIC" -arch=sm_86 -g -O3 --expt-relaxed-constexpr
# MLIR/LLVM Configuration (Adjust paths as needed)
MLIR_DIR ?= /home/blubridge-037/Desktop/llvm-project/mlir
LLVM_DIR ?= /home/blubridge-037/Desktop/llvm-project/llvm
LLVM_BUILD_DIR ?= /home/blubridge-037/Desktop/llvm-project/build
NOVA_DIR = $(CURDIR)/Nova-Compiler

# =============================================================================
# CUDA auto-detection (Ubuntu + Arch portable)
# =============================================================================
CUDA_NVCC := $(shell which nvcc 2>/dev/null)

ifeq ($(CUDA_NVCC),)
$(error nvcc not found. CUDA toolkit is not installed or not in PATH)
endif

CUDA_ROOT := $(shell dirname $(shell dirname $(CUDA_NVCC)))
CUDA_INC  := $(CUDA_ROOT)/include
CUDA_LIB  := $(CUDA_ROOT)/lib64


CPPFLAGS = -Iinclude -I$(MLIR_DIR)/include -I$(LLVM_DIR)/include -I$(LLVM_BUILD_DIR)/include -I$(LLVM_BUILD_DIR)/tools/mlir/include -I$(NOVA_DIR)/include -I$(NOVA_DIR)/build/include -I$(CUDA_INC) -DWITH_CUDA 
CXXFLAGS = -std=c++20 -fPIC -Wall -Wextra -Wno-unused-parameter -g -O3 -fopenmp
NVCCFLAGS = -std=c++20 -Xcompiler="-fPIC" -arch=sm_86 -g -O3 --expt-relaxed-constexpr

LLVM_BIN = $(LLVM_BUILD_DIR)/bin
LLVM_CONFIG = $(LLVM_BIN)/llvm-config

RPATH = -Xlinker -rpath -Xlinker '$$ORIGIN/lib'
LDFLAGS = -L$(CUDA_LIB) -L$(LIBDIR) $(RPATH)
LDLIBS = -lcudart -ltbb -lcurand -lcublas
LDFLAGS = -L/usr/local/cuda/lib64 -L$(LIBDIR) -L$(LLVM_BUILD_DIR)/lib -L$(NOVA_DIR)/build/lib -L$(NOVA_DIR)/build/lib/API -L$(NOVA_DIR)/build/lib/Dialect/nova -L$(NOVA_DIR)/build/lib/Pipeline -L$(NOVA_DIR)/build/lib/Transforms -L$(NOVA_DIR)/build/lib/Transforms/Affine -L$(NOVA_DIR)/build/lib/Runtime/Core -L$(NOVA_DIR)/build/lib/Runtime/Executor $(RPATH)

# MLIR Libraries (Commonly needed ones)
# Link all MLIR libraries found in the build directory
MLIR_LIBS := $(patsubst $(LLVM_BUILD_DIR)/lib/lib%.a, -l%, $(wildcard $(LLVM_BUILD_DIR)/lib/libMLIR*.a))

# Nova Libraries
NOVA_LIBS = -lNovaCompilerAPI -lMLIRNova -lNovaPipelines -lCompilerTransforms -lAffineTransforms -lNovaRuntimeCore -lNovaRuntimeExecutor \
            -lMLIRNovaToTosaTransforms -lMLIRNovaToArithTransforms -lMLIRNovaToLinalgTransforms -lMLIRNovaToGpu

# Additional Library Paths for Translation Libraries
LDFLAGS += -L$(NOVA_DIR)/build/include/Compiler/Translation/NovaToTosa \
           -L$(NOVA_DIR)/build/include/Compiler/Translation/NovaToArith \
           -L$(NOVA_DIR)/build/include/Compiler/Translation/NovaToLinalg \
           -L$(NOVA_DIR)/build/include/Compiler/Translation/NovaToGpu

LDLIBS = -lcudart -lcuda -lcublas -ltbb -lcurand -Xlinker --start-group $(NOVA_LIBS) -lMLIRTosaDialect -lMLIRTosaTransforms -lMLIRTosaToLinalg -lMLIRTosaToArith -lMLIRTosaToTensor $(MLIR_LIBS) $(shell $(LLVM_CONFIG) --libs --system-libs) -Xlinker --end-group

# =============================================================================
# File Discovery (Automatic)
# =============================================================================
CPP_SOURCES := $(shell find $(SRCDIR) -name '*.cpp')
CU_SOURCES := $(shell find $(SRCDIR) -name '*.cu')

CU_SOURCES_FOR_DLINK := \
	src/Views/ContiguousKernel.cu \
	src/UnaryOps/cuda/ReductionImplGPU.cu

CU_SOURCES_REGULAR := $(filter-out $(CU_SOURCES_FOR_DLINK), $(CU_SOURCES))
OBJECTS_FROM_CPP := $(patsubst %.cpp,$(OBJDIR)/%.o,$(CPP_SOURCES))
OBJECTS_FROM_CU_REGULAR := $(patsubst %.cu,$(OBJDIR)/%.o,$(CU_SOURCES_REGULAR))
OBJECTS_FOR_DLINK := $(patsubst %.cu,$(OBJDIR)/%.o,$(CU_SOURCES_FOR_DLINK))
DEVICE_LINK_OBJ := $(OBJDIR)/device_link.o
ALL_OBJECTS := $(OBJECTS_FROM_CPP) $(OBJECTS_FROM_CU_REGULAR) $(OBJECTS_FOR_DLINK)

# =============================================================================
# Main Build Rules
# =============================================================================
.PHONY: all
all: $(TARGET_SO) $(TARGET_A)
	@echo "\n\n✅ Library build is up-to-date."

$(TARGET_SO): $(ALL_OBJECTS) $(DEVICE_LINK_OBJ)
	@echo "\n\n--- Creating shared library: $@"
	$(NVCC) -shared $(NVCCFLAGS) $(ALL_OBJECTS) $(DEVICE_LINK_OBJ) $(LDFLAGS) $(LDLIBS) -o $@

$(TARGET_A): $(ALL_OBJECTS)
	@echo "\n\n--- Creating static library: $@"
	ar rcs $@ $(ALL_OBJECTS)

# --- Compilation Pattern Rules ---
$(DEVICE_LINK_OBJ): $(OBJECTS_FOR_DLINK)
	@echo "\n\n--- Linking CUDA device code..."
	$(NVCC) $(NVCCFLAGS) -dlink $^ -o $@

$(OBJDIR)/%.o: %.cpp
	@mkdir -p $(@D)
	@echo "Compiling [CXX]: $<"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(OBJECTS_FOR_DLINK): NVCC_DEVICE_FLAGS = -dc
$(OBJECTS_FOR_DLINK): $(OBJDIR)/%.o: %.cu
	@mkdir -p $(@D)
	@echo "Compiling [CUDA -dc]: $<"
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) $(NVCC_DEVICE_FLAGS) -c $< -o $@

$(OBJECTS_FROM_CU_REGULAR): $(OBJDIR)/%.o: %.cu
	@mkdir -p $(@D)
	@echo "Compiling [CUDA]: $<"
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -c $< -o $@

# =============================================================================
# Custom Action Rules
# =============================================================================
.PHONY: run-snippet
run-snippet: $(TARGET_SO)
	@if [ -z "$(FILE)" ]; then \
		echo "ERROR: Please specify a file to run."; \
		echo "Usage: make run-snippet FILE=path/to/your/file.cpp"; \
		exit 1; \
	fi
	@echo "--- Compiling snippet: $(FILE) ---"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o snippet_runner $(FILE) $(LDFLAGS) -ltensor -lMLIRTosaDialect -lMLIRTosaTransforms -lMLIRTosaToLinalg -lMLIRTosaToArith -lMLIRTosaToTensor $(LDLIBS)
	@echo "\n--- Running snippet_runner ---"
	./snippet_runner
	@echo "\n"
# 	@echo "\n--- Cleaning up snippet ---"
# 	rm -f snippet_runner

.PHONY: rebuild
rebuild:
	@$(MAKE) clean && $(MAKE) all

.PHONY: clean
clean:
	@echo "--- Cleaning up build files ---"
	rm -rf $(OBJDIR) $(TARGET_A) $(TARGET_SO) 

.PHONY: run-folder
run-folder: $(TARGET_SO)
	@if [ -z "$(FOLDER)" ]; then \
		echo "ERROR: Please specify a folder to run."; \
		echo "Usage: make run-folder FOLDER=Tests/path/to/folder"; \
		exit 1; \
	fi
	@echo "--- Running all tests in: $(FOLDER) ---"
	@for file in $(FOLDER)/*.cpp; do \
		if [ ! -f "$$file" ]; then continue; fi; \
		echo "\n---------------------------------------------------------"; \
		echo "Running: $$file"; \
		echo "---------------------------------------------------------"; \
		$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o snippet_runner "$$file" $(LDFLAGS) -ltensor -lMLIRTosaDialect -lMLIRTosaTransforms -lMLIRTosaToLinalg -lMLIRTosaToArith -lMLIRTosaToTensor $(LDLIBS) || exit 1; \
		./snippet_runner || exit 1; \
	done
	@rm -f snippet_runner
	@echo "\n✅ All tests in $(FOLDER) passed!" 