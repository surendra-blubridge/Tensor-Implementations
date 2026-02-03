#pragma once

#include "compiler/mlir/MLIREmitter.h"
#include "core/Tensor.h"
#include <vector>
#include <memory>

namespace OwnTensor {
namespace compiler {

struct ResultMetadata {
    std::vector<int64_t> shape;
    Dtype dtype;
    DeviceIndex device;
};

struct JITContext {
    void* ciface_func = nullptr;
    void* dl_handle = nullptr;
    Plan plan;
    std::string mlir_source;
    std::vector<ResultMetadata> result_meta;
    
    void* cached_packed_output = nullptr;
    bool is_gpu = false;
    
    ~JITContext();
};

// Helper functions
size_t getElementSize(Dtype dtype);
std::vector<char> buildMemRefDescriptor(Tensor* tensor, const TensorMetadata& meta);
bool initializeJIT();
void* compileAndLoad(const std::string& mlir_source, void** out_dl_handle, const std::string& device, bool is_optimized = false);
void storeJITContext(void* func_ptr, void* dl_handle, const Plan& plan, 
                     const std::string& mlir_source, std::shared_ptr<void>& out_context);

bool executeJIT(JITContext* context,
                const std::vector<Tensor>& inputs,
                const std::vector<Tensor>& params,
                std::vector<Tensor>& outputs);

// ABI adapter for executing compiled functions
extern "C" void* ABIAdapter(void** args, void* context_ptr, const std::vector<Tensor*>* destinations = nullptr);

} // namespace compiler
} // namespace OwnTensor
