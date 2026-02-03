#include "compiler/mlir/JitRuntime.h"
#include "Compiler/API/NovaCompilerAPI.h"

// LLVM includes for LLJIT
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/Error.h"

// CUDA includes
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <random>
#include <cstring>
#include <unordered_set>
#include <mutex>

namespace OwnTensor {
namespace compiler {

// Global mutex for serializing JIT compilation
static std::mutex jit_compilation_mutex;

// Static compiler instance (thread-safe after initialization)
static mlir::nova::NovaCompilerAPI* g_nova_compiler = nullptr;

size_t getElementSize(Dtype dtype) {
    switch (dtype) {
        case Dtype::Float32: return 4;
        case Dtype::Float16: return 2;
        case Dtype::Bfloat16: return 2;
        case Dtype::Int32: return 4;
        case Dtype::Int64: return 8;
        case Dtype::Bool: return 1;
        case Dtype::Float64: return 8;
        default: return 4;
    }
}

static size_t alignTo(size_t size, size_t alignment) {
    return (size + alignment - 1) & ~(alignment - 1);
}

bool initializeJIT() {
    static bool initialized = []() {
        std::lock_guard<std::mutex> lock(jit_compilation_mutex);
        // Initialize LLVM targets
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        llvm::InitializeNativeTargetAsmParser();

        // Initialize CUDA Runtime API early
        cudaFree(0);

        // Initialize CUDA Driver API and ensure primary context
        if (cuInit(0) == CUDA_SUCCESS) {
            CUdevice device;
            CUcontext ctx;
            if (cuDeviceGet(&device, 0) == CUDA_SUCCESS) {
                if (cuDevicePrimaryCtxRetain(&ctx, device) == CUDA_SUCCESS) {
                    cuCtxSetCurrent(ctx);
                }
            }
        }

        // Pre-load MLIR runner libraries with RTLD_GLOBAL
        std::vector<std::string> libs = {
            "/home/blubridge-038/New_approach/Tensor-Implementations/Nova-Compiler/build/lib/libmlir_cuda_runtime.so",
            "/home/blubridge-038/New_approach/Tensor-Implementations/Nova-Compiler/build/lib/libmlir_runner_utils.so",
            "/home/blubridge-038/New_approach/Tensor-Implementations/Nova-Compiler/build/lib/libmlir_c_runner_utils.so"
        };
        
        for (const auto& lib : libs) {
            void* handle = dlopen(lib.c_str(), RTLD_NOW | RTLD_GLOBAL);
            if (!handle) {
                // Try fallback directory
                std::string fallback = "/home/blubridge-037/llvm-projects/llvm-project/build/lib/" + 
                                       lib.substr(lib.rfind('/') + 1);
                dlopen(fallback.c_str(), RTLD_NOW | RTLD_GLOBAL);
            }
        }

        // Create global Nova compiler instance
        g_nova_compiler = new mlir::nova::NovaCompilerAPI();

        return true;
    }();
    return initialized;
}

std::vector<char> buildMemRefDescriptor(Tensor* tensor, const TensorMetadata& meta) {
    size_t rank = meta.shape.size();
    size_t descriptor_size = sizeof(void*) * 2 + sizeof(int64_t) * (1 + 2 * rank);
    std::vector<char> descriptor(descriptor_size, 0);
    char* ptr = descriptor.data();
    
    void* raw_ptr = tensor->data();
    
    *reinterpret_cast<void**>(ptr) = raw_ptr;
    ptr += sizeof(void*);
    *reinterpret_cast<void**>(ptr) = raw_ptr;
    ptr += sizeof(void*);
    *reinterpret_cast<int64_t*>(ptr) = 0; // offset
    ptr += sizeof(int64_t);
    for (size_t i = 0; i < rank; ++i) {
        *reinterpret_cast<int64_t*>(ptr) = tensor->shape().dims[i];
        ptr += sizeof(int64_t);
    }
    for (size_t i = 0; i < rank; ++i) {
        *reinterpret_cast<int64_t*>(ptr) = tensor->stride().strides[i];
        ptr += sizeof(int64_t);
    }
    return descriptor;
}

JITContext::~JITContext() {
    if (dl_handle) {
        dlclose(dl_handle);
    }
    if (cached_packed_output) {
        std::free(cached_packed_output);
    }
}

// Internal version that uses LLVM ORC JIT
void* compileAndLoadInternal(mlir::ModuleOp module, const std::string& device, void** out_dl_handle) {
    initializeJIT();

    if (!g_nova_compiler) return nullptr;

    auto llvmContext = std::make_unique<llvm::LLVMContext>();

    mlir::nova::CompilerOptions options;
    options.runFullPipeline = true;
    options.device = device;
    options.verbose = false;

    auto llvmModule = g_nova_compiler->compileToLLVMModule(module, *llvmContext, options);
    if (!llvmModule) return nullptr;

    auto jitOrErr = llvm::orc::LLJITBuilder()
        .setNumCompileThreads(0)
        .setJITTargetMachineBuilder(llvm::cantFail(llvm::orc::JITTargetMachineBuilder::detectHost()))
        .create();

    if (!jitOrErr) return nullptr;
    
    auto jit = std::move(*jitOrErr);

    // Add process symbols
    auto& MainJD = jit->getMainJITDylib();
    auto& DL = jit->getDataLayout();
    MainJD.addGenerator(llvm::cantFail(
        llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(DL.getGlobalPrefix())));

    auto tsm = llvm::orc::ThreadSafeModule(std::move(llvmModule), std::move(llvmContext));
    if (auto err = jit->addIRModule(std::move(tsm))) return nullptr;

    if (auto Err = jit->initialize(jit->getMainJITDylib())) return nullptr;

    auto sym = jit->lookup("_mlir_ciface_main");
    if (!sym) return nullptr;

    // We don't have a DL handle here, but we can store the JIT object somehow if needed.
    // However, for compatibility with the existing storeJITContext, we'll return the raw ptr.
    return reinterpret_cast<void*>(sym->getValue());
}

// Fallback shell-based version for when we have MLIR source string
void* compileAndLoad(const std::string& mlir_source, void** out_dl_handle, const std::string& device, bool is_optimized) {
    thread_local std::random_device rd;
    thread_local std::mt19937 gen(rd());
    std::uniform_int_distribution<uint64_t> dist;
    
    std::lock_guard<std::mutex> lock(jit_compilation_mutex);
    
    std::stringstream ss;
    ss << "/tmp/nova_jit_" << std::hex << dist(gen);
    std::string base_path = ss.str();
    
    std::string mlir_file = base_path + ".mlir";
    std::string obj_file = base_path + ".o";
    std::string so_file = base_path + ".so";
    
    {
        std::ofstream out(mlir_file);
        out << mlir_source;
        out.close();
    }
    
    std::string llvm_bin = "/home/blubridge-037/llvm-projects/llvm-project/build/bin";
    std::string nova_bin = "/home/blubridge-037/Desktop/Tensor-Implementations/Nova-Compiler/build/tools/nova-opt/nova-opt";
    std::string mlir_translate = llvm_bin + "/mlir-translate";
    std::string llc = llvm_bin + "/llc";

    std::string temp_ll = obj_file + ".ll";
    std::string cmd;
    int res = 0;
    
    bool is_llvm_ir = (!mlir_source.empty() && (mlir_source[0] == ';' || mlir_source.find("target datalayout") != std::string::npos));

    if (is_llvm_ir) {
        std::ofstream out(temp_ll);
        out << mlir_source;
        out.close();
    } else if (is_optimized) {
        cmd = "cat " + mlir_file + " | sed 's/, #nova.device<\"[01]\">//g' | " + mlir_translate + " --mlir-to-llvmir > " + temp_ll;
        res = std::system(cmd.c_str());
    } else {
        std::string pipeline = (device == "cuda") ? "--nova-gpu-pipeline" : "--nova-opt-pipeline";
        cmd = nova_bin + " " + mlir_file + " " + pipeline + " | sed 's/, #nova.device<\"[01]\">//g' | " + mlir_translate + " --mlir-to-llvmir > " + temp_ll;
        res = std::system(cmd.c_str());
    }
    
    if (res != 0) { std::remove(mlir_file.c_str()); return nullptr; }

    std::string llc_cmd = llc + " " + temp_ll + " -relocation-model=pic -filetype=obj -o " + obj_file;
    res = std::system(llc_cmd.c_str());
    std::remove(temp_ll.c_str());

    if (res != 0) { std::remove(mlir_file.c_str()); return nullptr; }
    
    std::string link_flags;
    if (device == "cuda") {
        std::string llvm_lib = "/home/blubridge-037/llvm-projects/llvm-project/build/lib";
        link_flags = " -L" + llvm_lib + " -lmlir_runner_utils -lmlir_c_runner_utils -L/usr/local/cuda/lib64 -lcudart -lcuda";
    }
    std::string link_cmd = "g++ -shared -fPIC -o " + so_file + " " + obj_file + link_flags + " -ldl -lm";
    
    if (system(link_cmd.c_str()) != 0) {
        std::remove(mlir_file.c_str()); std::remove(obj_file.c_str()); return nullptr;
    }
    
    void* handle = dlopen(so_file.c_str(), RTLD_NOW | RTLD_GLOBAL);
    std::remove(mlir_file.c_str()); std::remove(obj_file.c_str()); std::remove(so_file.c_str());
    
    if (!handle) return nullptr;
    if (out_dl_handle) *out_dl_handle = handle;
    
    const char* symbols[] = {"_mlir_ciface_main", "_mlir_ciface_main1", "main1"};
    for (const char* sym : symbols) {
        void* ptr = dlsym(handle, sym);
        if (ptr) return ptr;
    }
    return nullptr;
}

void storeJITContext(void* func_ptr, void* dl_handle, const Plan& plan, 
                      const std::string& mlir_source, std::shared_ptr<void>& out_context) {
    auto* ctx = new JITContext();
    ctx->ciface_func = func_ptr;
    ctx->dl_handle = dl_handle;
    ctx->plan = plan;
    ctx->mlir_source = mlir_source;
    ctx->is_gpu = plan.steps.empty() ? false : (plan.steps[0].out_meta.device == 1);
    
    for (int slot : plan.out_slots) {
        bool found = false;
        for (const auto& step : plan.steps) {
            if (step.out_slot == slot) {
                ctx->result_meta.push_back({step.out_meta.shape, step.out_meta.dtype, DeviceIndex(static_cast<Device>(step.out_meta.device))});
                found = true;
                break;
            }
        }
        if (!found) ctx->result_meta.push_back({{}, Dtype::Float32, DeviceIndex(Device::CPU)});
    }
    out_context = std::shared_ptr<JITContext>(ctx);
}

extern "C" void* ABIAdapter(void** args, void* context_ptr, const std::vector<Tensor*>* destinations) {
    auto* context = static_cast<JITContext*>(context_ptr);
    if (!context || !context->ciface_func) return nullptr;

    const Plan& plan = context->plan;
    size_t num_inputs = plan.in_meta.size();
    size_t num_params = plan.param_meta.size();
    size_t num_results = context->result_meta.size();

    std::vector<std::vector<char>> input_descriptors;
    for (size_t i = 0; i < num_inputs; ++i) {
        input_descriptors.push_back(buildMemRefDescriptor(static_cast<Tensor*>(args[i]), plan.in_meta[i]));
    }
    for (size_t i = 0; i < num_params; ++i) {
        input_descriptors.push_back(buildMemRefDescriptor(static_cast<Tensor*>(args[num_inputs + i]), plan.param_meta[i]));
    }

    bool use_zero_copy = (destinations != nullptr);
    if (use_zero_copy && destinations->size() != num_results) return nullptr;

    size_t packed_struct_size = 0;
    std::vector<size_t> result_desc_offsets;
    for (size_t r = 0; r < num_results; ++r) {
        packed_struct_size = alignTo(packed_struct_size, 8);
        result_desc_offsets.push_back(packed_struct_size);
        packed_struct_size += sizeof(void*) * 2 + sizeof(int64_t) * (1 + 2 * context->result_meta[r].shape.size());
    }
    packed_struct_size = alignTo(packed_struct_size, 64);

    if (!context->cached_packed_output) {
        posix_memalign(&context->cached_packed_output, 64, packed_struct_size);
    }
    void* packed_output_raw = context->cached_packed_output;
    std::memset(packed_output_raw, 0, packed_struct_size);

    std::vector<void*> desc_ptrs;
    for (auto& d : input_descriptors) desc_ptrs.push_back(d.data());

    // MLIR _mlir_ciface_ convention: void func(ResultStruct*, Arg0*, Arg1*, ...)
    size_t total_args = desc_ptrs.size();
    
    if (total_args == 0) {
        using Func = void (*)(void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw);
    } else if (total_args == 1) {
        using Func = void (*)(void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0]);
    } else if (total_args == 2) {
        using Func = void (*)(void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1]);
    } else if (total_args == 3) {
        using Func = void (*)(void*, void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2]);
    } else if (total_args == 4) {
        using Func = void (*)(void*, void*, void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3]);
    } else if (total_args == 5) {
        using Func = void (*)(void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4]);
    } else if (total_args == 6) {
        using Func = void (*)(void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5]);
    } else if (total_args == 7) {
        using Func = void (*)(void*, void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5], desc_ptrs[6]);
    } else if (total_args == 8) {
        using Func = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5], desc_ptrs[6], desc_ptrs[7]);
    } else if (total_args == 9) {
        using Func = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5], desc_ptrs[6], desc_ptrs[7], desc_ptrs[8]);
    } else if (total_args == 10) {
        using Func = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5], desc_ptrs[6], desc_ptrs[7], desc_ptrs[8], desc_ptrs[9]);
    } else if (total_args == 11) {
        using Func = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5], desc_ptrs[6], desc_ptrs[7], desc_ptrs[8], desc_ptrs[9], desc_ptrs[10]);
    } else if (total_args == 12) {
        using Func = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5], desc_ptrs[6], desc_ptrs[7], desc_ptrs[8], desc_ptrs[9], desc_ptrs[10], desc_ptrs[11]);
    } else {
        std::cerr << "JIT Error: Too many arguments (" << total_args << ")" << std::endl;
        return nullptr;
    }

    if (context->is_gpu) cudaDeviceSynchronize();

    auto* output_tensors = new std::vector<Tensor>();
    for (size_t r = 0; r < num_results; ++r) {
        auto& meta = context->result_meta[r];
        char* desc_ptr = static_cast<char*>(packed_output_raw) + result_desc_offsets[r];
        void* allocated_ptr = *reinterpret_cast<void**>(desc_ptr);
        void* aligned_ptr = *reinterpret_cast<void**>(desc_ptr + sizeof(void*));
        int64_t offset = *reinterpret_cast<int64_t*>(desc_ptr + sizeof(void*) * 2);
        void* src_ptr = static_cast<char*>(aligned_ptr) + offset * getElementSize(meta.dtype);

        Tensor out;
        if (use_zero_copy && destinations) {
            out = *(*destinations)[r];
        } else {
            out = Tensor(Shape{meta.shape.empty() ? std::vector<int64_t>{1} : meta.shape}, meta.dtype, meta.device, false);
        }

        size_t total_elements = 1;
        for (auto dim : meta.shape) total_elements *= dim;
        size_t elem_size = getElementSize(meta.dtype);

        if (meta.device.device == Device::CUDA) {
            cudaMemcpy(out.data(), src_ptr, total_elements * elem_size, cudaMemcpyDefault);
        } else {
            std::memcpy(out.data(), src_ptr, total_elements * elem_size);
        }

        if (!use_zero_copy) output_tensors->push_back(std::move(out));
        if (allocated_ptr) {
            if (meta.device.device == Device::CUDA) cudaFree(allocated_ptr);
            else std::free(allocated_ptr);
        }
    }

    if (use_zero_copy) { delete output_tensors; return nullptr; }
    return output_tensors;
}

bool executeJIT(JITContext* context,
                const std::vector<Tensor>& inputs,
                const std::vector<Tensor>& params,
                std::vector<Tensor>& outputs) {
    if (!context || !context->ciface_func) return false;

    std::vector<Tensor> contig_inputs;
    std::vector<Tensor*> final_inputs;
    for (const auto& t : inputs) {
        if (!t.is_contiguous()) { contig_inputs.push_back(t.contiguous()); final_inputs.push_back(&contig_inputs.back()); }
        else final_inputs.push_back(const_cast<Tensor*>(&t));
    }

    std::vector<Tensor> contig_params;
    std::vector<Tensor*> final_params;
    for (const auto& t : params) {
        if (!t.is_contiguous()) { contig_params.push_back(t.contiguous()); final_params.push_back(&contig_params.back()); }
        else final_params.push_back(const_cast<Tensor*>(&t));
    }

    std::vector<void*> exec_args;
    for (auto* t : final_inputs) exec_args.push_back(t);
    for (auto* t : final_params) exec_args.push_back(t);

    std::vector<Tensor*> dest_ptrs;
    bool use_zero_copy = false;
    if (!outputs.empty() && outputs.size() == context->result_meta.size()) {
        use_zero_copy = true;
        for (auto& t : outputs) dest_ptrs.push_back(&t);
    }

    if (use_zero_copy) {
        ABIAdapter(exec_args.data(), context, &dest_ptrs);
    } else {
        auto* results = static_cast<std::vector<Tensor>*>(ABIAdapter(exec_args.data(), context, nullptr));
        if (!results) return false;
        outputs.clear();
        for (auto& t : *results) outputs.push_back(std::move(t));
        delete results;
    }
    return true;
}

} // namespace compiler
} // namespace OwnTensor
