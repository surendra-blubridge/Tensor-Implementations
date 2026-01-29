#include "compiler/mlir/AOTRuntime.h"
#include "Compiler/API/NovaCompilerAPI.h"
#include <fstream>
#include <sstream>
#include <random>
#include <mutex>
#include <cstring>
#include <unordered_set>
#include <cuda_runtime.h>
#include <cuda.h>
#include <dlfcn.h>
#include <iostream>
#include <sys/stat.h>

// MLIR GPU Runtime Mock Implementation
extern "C" {
    void* mgpuModuleLoad(void* data, size_t size) {
        static bool initialized = false;
        if (!initialized) {
            cuInit(0);
            initialized = true;
        }
        CUmodule module;
        CUresult res = cuModuleLoadData(&module, data);
        if (res != CUDA_SUCCESS) return nullptr;
        return (void*)module;
    }

    void* mgpuModuleLoadJIT(void* data, int optLevel) {
        return mgpuModuleLoad(data, 0); // Size not used in cuModuleLoadData
    }

    void mgpuModuleUnload(void* module) {
        cuModuleUnload((CUmodule)module);
    }

    void* mgpuModuleGetFunction(void* module, const char* name) {
        CUfunction function;
        CUresult res = cuModuleGetFunction(&function, (CUmodule)module, name);
        if (res != CUDA_SUCCESS) return nullptr;
        return (void*)function;
    }

    void* mgpuStreamCreate() {
        cudaStream_t stream;
        cudaError_t err = cudaStreamCreate(&stream);
        if (err != cudaSuccess) return nullptr;
        return (void*)stream;
    }

    void mgpuStreamSynchronize(void* stream) {
        cudaStreamSynchronize((cudaStream_t)stream);
    }

    void mgpuStreamDestroy(void* stream) {
        cudaStreamDestroy((cudaStream_t)stream);
    }

    void mgpuLaunchKernel(void* function, intptr_t gridX, intptr_t gridY, intptr_t gridZ,
                          intptr_t blockX, intptr_t blockY, intptr_t blockZ,
                          uint32_t smem, void* stream, void** params, void** extra, size_t size) {
        cuLaunchKernel((CUfunction)function, gridX, gridY, gridZ, blockX, blockY, blockZ,
                       smem, (cudaStream_t)stream, params, extra);
    }

    // Runner utils mocks if needed
    void* _mlir_alloc(size_t size) { return std::malloc(size); }
    void _mlir_free(void* ptr) { std::free(ptr); }
}

namespace OwnTensor {
namespace compiler {

static std::mutex jit_compilation_mutex;

AOTContext::~AOTContext() {
    if (dl_handle) {
        dlclose(dl_handle);
    }
}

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
    *reinterpret_cast<int64_t*>(ptr) = 0;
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
    
    // Ensure LLVM and Nova binaries are in PATH
    std::string llvm_bin = "/home/blubridge-037/llvm-projects/llvm-project/build/bin";
    std::string nova_bin = "/home/blubridge-037/Desktop/Tensor-Implementations/Nova-Compiler/build/tools/nova-opt/nova-opt";
    std::string mlir_translate = llvm_bin + "/mlir-translate";
    std::string llc = llvm_bin + "/llc";

    // Build the compilation command
    std::string temp_ll = obj_file + ".ll";
    std::string cmd;
    int res = 0;
    
    // Check if mlir_source is actually LLVM IR (heuristic: starts with ';')
    bool is_llvm_ir = (!mlir_source.empty() && (mlir_source[0] == ';' || mlir_source.find("target datalayout") != std::string::npos));

    if (is_llvm_ir) {
        // Already LLVM IR, just write to temp_ll
        std::ofstream out(temp_ll);
        out << mlir_source;
        out.close();
        res = 0;
    } else if (is_optimized) {
        // Skip nova-opt if already optimized
        cmd = "cat " + mlir_file + " | " +
              "sed 's/, #nova.device<\"[01]\">//g' | " +
              mlir_translate + " --mlir-to-llvmir > " + temp_ll + " 2> " + base_path + "_compile.log";
        res = std::system(cmd.c_str());
    } else {
        std::string pipeline = (device == "cuda") ? "--nova-gpu-pipeline" : "--nova-opt-pipeline";
        cmd = nova_bin + " " + mlir_file + " " + pipeline + " | " +
              "sed 's/, #nova.device<\"[01]\">//g' | " +
              mlir_translate + " --mlir-to-llvmir > " + temp_ll + " 2> " + base_path + "_compile.log";
        res = std::system(cmd.c_str());
    }
    
    if (res != 0) {
        std::cerr << "Error: MLIR to LLVM IR conversion failed. See " << base_path << "_compile.log\n";
        std::cerr << "Command: " << cmd << "\n";
        std::remove(mlir_file.c_str());
        return nullptr;
    }

    // Command: llc temp.ll -o obj_file
    std::string llc_cmd = llc + " " + temp_ll + " -relocation-model=pic -filetype=obj -o " + obj_file + " 2>> " + base_path + "_compile.log";
    res = std::system(llc_cmd.c_str());
    std::remove(temp_ll.c_str());

    if (res != 0) {
        std::cerr << "Error: LLVM IR to Object conversion failed. See " << base_path << "_compile.log\n";
        std::remove(mlir_file.c_str());
        return nullptr;
    }
    
    std::remove((base_path + "_compile.log").c_str());
    
    // Link to shared library
    std::string link_flags;
    if (device == "cuda") {
        const char* llvm_env = std::getenv("LLVM_DIR");
        std::string llvm_lib_dir = llvm_env ? std::string(llvm_env) + "/lib" : 
                                              "/home/blubridge-037/llvm-projects/llvm-project/build/lib";
        // We don't link mlir_cuda_runtime because we provide the mgpu* symbols in libtensor.so
        link_flags = " -L" + llvm_lib_dir + " -lmlir_runner_utils -lmlir_c_runner_utils" +
                     " -L/usr/local/cuda/lib64 -lcudart -lcuda" +
                     " -Wl,-rpath," + llvm_lib_dir +
                     " -Wl,-rpath,/usr/local/cuda/lib64";
    }
    std::string link_cmd = "g++ -shared -fPIC -o " + so_file + " " + obj_file + link_flags + " -ldl -lm";
    
    if (system(link_cmd.c_str()) != 0) {
        std::cerr << "Error: Linking JIT shared library failed\n";
        std::remove(mlir_file.c_str());
        std::remove(obj_file.c_str());
        return nullptr;
    }
    
    void* handle = dlopen(so_file.c_str(), RTLD_NOW | RTLD_GLOBAL);
    
    // Clean up temporary files
    std::remove(mlir_file.c_str());
    std::remove(obj_file.c_str());
    std::remove(so_file.c_str());
    
    if (!handle) {
        std::cerr << "Error: dlopen failed: " << dlerror() << "\n";
        return nullptr;
    }
    
    if (out_dl_handle) *out_dl_handle = handle;
    
    // Find entry point
    const char* symbols[] = {"_mlir_ciface_main1", "mlir_ciface_main1", "main1"};
    void* func_ptr = nullptr;
    for (const char* sym : symbols) {
        if ((func_ptr = dlsym(handle, sym))) {
            break;
        }
    }
    
    if (!func_ptr) {
        std::cerr << "Error: Could not find executable symbol in JIT library\n";
        dlclose(handle);
        if (out_dl_handle) *out_dl_handle = nullptr;
        return nullptr;
    }
    
    return func_ptr;
}

void storeAOTContext(void* func_ptr, void* dl_handle, const Plan& plan, 
                     const std::string& mlir_source, std::shared_ptr<void>& out_context) {
    auto* ctx = new AOTContext();
    ctx->ciface_func = func_ptr;
    ctx->dl_handle = dl_handle;
    ctx->plan = plan;
    ctx->mlir_source = mlir_source;
    
    // Cache result metadata
    for (int slot : plan.out_slots) {
        bool found = false;
        for (const auto& step : plan.steps) {
            if (step.out_slot == slot) {
                ctx->result_meta.push_back({step.out_meta.shape, step.out_meta.dtype, DeviceIndex(static_cast<Device>(step.out_meta.device))});
                found = true;
                break;
            }
        }
        if (!found) {
            ctx->result_meta.push_back({{}, Dtype::Float32, DeviceIndex(Device::CPU)});
        }
    }
    
    out_context = std::shared_ptr<AOTContext>(ctx);
}

extern "C" void* ABIAdapter(void** args, void* context_ptr) {
    auto* context = static_cast<AOTContext*>(context_ptr);
    if (!context || !context->ciface_func) return nullptr;
    
    const Plan& plan = context->plan;
    size_t num_inputs = plan.in_meta.size();
    size_t num_params = plan.param_meta.size();
    
    std::vector<std::pair<void*, size_t>> input_ranges;
    std::vector<std::vector<char>> input_descriptors;
    
    auto add_input_range = [&](Tensor* t) {
        void* ptr = t->data();
        size_t size = 1;
        for(auto d : t->shape().dims) size *= d;
        size *= getElementSize(t->dtype());
        input_ranges.push_back({ptr, size});
    };

    for (size_t i = 0; i < num_inputs; ++i) {
        Tensor* t = static_cast<Tensor*>(args[i]);
        add_input_range(t);
        input_descriptors.push_back(buildMemRefDescriptor(t, plan.in_meta[i]));
    }
    for (size_t i = 0; i < num_params; ++i) {
        Tensor* t = static_cast<Tensor*>(args[num_inputs + i]);
        add_input_range(t);
        input_descriptors.push_back(buildMemRefDescriptor(t, plan.param_meta[i]));
    }
    
    size_t num_results = context->result_meta.size();
    std::vector<size_t> result_desc_offsets;
    size_t packed_struct_size = 0;
    for (size_t r = 0; r < num_results; ++r) {
        packed_struct_size = alignTo(packed_struct_size, 8);
        result_desc_offsets.push_back(packed_struct_size);
        packed_struct_size += sizeof(void*) * 2 + sizeof(int64_t) * (1 + 2 * context->result_meta[r].shape.size());
    }
    packed_struct_size = alignTo(packed_struct_size, 64);

    void* packed_output_raw = nullptr;
    if (posix_memalign(&packed_output_raw, 64, packed_struct_size) != 0) {
        return nullptr;
    }
    std::memset(packed_output_raw, 0, packed_struct_size);
    
    std::vector<void*> result_buffers(num_results, nullptr);
    auto cleanup = [&]() {
        for (size_t i = 0; i < num_results; ++i) {
            if (result_buffers[i]) {
                if (context->result_meta[i].device.device == Device::CUDA) {
                     cudaFree(result_buffers[i]);
                } else {
                     std::free(result_buffers[i]);
                }
            }
        }
        if (packed_output_raw) std::free(packed_output_raw);
    };

    for (size_t r = 0; r < num_results; ++r) {
        auto& meta = context->result_meta[r];
        size_t elem_size = getElementSize(meta.dtype);
        size_t total_elements = 1;
        for (auto dim : meta.shape) total_elements *= dim;
        size_t buffer_size = std::max((size_t)1, total_elements) * elem_size;
        
        size_t padded_size = buffer_size + 64;

        if (meta.device.device == Device::CUDA) {
            if (cudaMalloc(&result_buffers[r], padded_size) != cudaSuccess) { cleanup(); return nullptr; }
        } else {
            result_buffers[r] = std::malloc(padded_size);
        }
        if (!result_buffers[r]) { cleanup(); return nullptr; }
        if (meta.device.device != Device::CUDA) {
            std::memset(result_buffers[r], 0, buffer_size);
        } else {
            cudaMemset(result_buffers[r], 0, buffer_size);
        }
        
        char* desc_ptr = static_cast<char*>(packed_output_raw) + result_desc_offsets[r];
        *reinterpret_cast<void**>(desc_ptr) = result_buffers[r];
        *reinterpret_cast<void**>(desc_ptr + sizeof(void*)) = result_buffers[r];
        *reinterpret_cast<int64_t*>(desc_ptr + sizeof(void*) * 2) = 0;
        
        if (!meta.shape.empty()) {
            int64_t* sizes_ptr = reinterpret_cast<int64_t*>(desc_ptr + sizeof(void*) * 2 + sizeof(int64_t));
            int64_t* strides_ptr = sizes_ptr + meta.shape.size();
            for (size_t i = 0; i < meta.shape.size(); ++i) sizes_ptr[i] = meta.shape[i];
            int64_t stride = 1;
            for (int i = (int)meta.shape.size() - 1; i >= 0; --i) { 
                strides_ptr[i] = stride; 
                stride *= meta.shape[i]; 
            }
        }
    }
    
    std::vector<void*> desc_ptrs;
    for (auto& desc : input_descriptors) {
        desc_ptrs.push_back(desc.data());
    }

    using CIfaceFunc = void (*)(void*, void**);
    if (!context->ciface_func) {
        cleanup(); return nullptr;
    }

    // Call the JIT function with the correct number of arguments
    // MLIR _mlir_ciface_ convention: void func(ResultStruct*, Arg0*, Arg1*, ...)
    size_t total_args = desc_ptrs.size();
    
    if (total_args == 0) {
        using Func0 = void (*)(void*);
        reinterpret_cast<Func0>(context->ciface_func)(packed_output_raw);
    } else if (total_args == 1) {
        using Func1 = void (*)(void*, void*);
        reinterpret_cast<Func1>(context->ciface_func)(packed_output_raw, desc_ptrs[0]);
    } else if (total_args == 2) {
        using Func2 = void (*)(void*, void*, void*);
        reinterpret_cast<Func2>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1]);
    } else if (total_args == 3) {
        using Func3 = void (*)(void*, void*, void*, void*);
        reinterpret_cast<Func3>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2]);
    } else if (total_args == 4) {
        using Func4 = void (*)(void*, void*, void*, void*, void*);
        reinterpret_cast<Func4>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3]);
    } else if (total_args == 5) {
        using Func5 = void (*)(void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func5>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4]);
    } else if (total_args == 6) {
        using Func6 = void (*)(void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func6>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5]);
    } else if (total_args == 7) {
        using Func7 = void (*)(void*, void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func7>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5], desc_ptrs[6]);
    } else if (total_args == 8) {
        using Func8 = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func8>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5], desc_ptrs[6], desc_ptrs[7]);
    } else if (total_args == 9) {
        using Func9 = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func9>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5], desc_ptrs[6], desc_ptrs[7], desc_ptrs[8]);
    } else if (total_args == 10) {
        using Func10 = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*, void*);
        reinterpret_cast<Func10>(context->ciface_func)(packed_output_raw, desc_ptrs[0], desc_ptrs[1], desc_ptrs[2], desc_ptrs[3], desc_ptrs[4], desc_ptrs[5], desc_ptrs[6], desc_ptrs[7], desc_ptrs[8], desc_ptrs[9]);
    } else {
        // Fallback to the packed array if too many arguments (might not work with _mlir_ciface_)
        reinterpret_cast<CIfaceFunc>(context->ciface_func)(packed_output_raw, desc_ptrs.data());
    }

    auto* output_tensors = new std::vector<Tensor>();
    std::unordered_set<void*> handled_ptrs;
    
    for (size_t r = 0; r < num_results; ++r) {
        auto& meta = context->result_meta[r];
        char* desc_ptr = static_cast<char*>(packed_output_raw) + result_desc_offsets[r];
        void* allocated = *reinterpret_cast<void**>(desc_ptr);
        void* aligned = *reinterpret_cast<void**>(desc_ptr + sizeof(void*));
        int64_t offset = *reinterpret_cast<int64_t*>(desc_ptr + sizeof(void*) * 2);
        
        if (!aligned) {
            continue;
        }

        size_t rank = meta.shape.size();
        int64_t* sizes_ptr = reinterpret_cast<int64_t*>(desc_ptr + sizeof(void*) * 2 + sizeof(int64_t));
        int64_t* strides_ptr = sizes_ptr + rank;
        
        Tensor out(Shape{meta.shape.empty() ? std::vector<int64_t>{1} : meta.shape}, meta.dtype, meta.device, false);
        size_t total_elements = 1; 
        for (auto dim : meta.shape) total_elements *= dim;
        size_t elem_size = getElementSize(meta.dtype);
        
        bool is_contiguous = true;
        int64_t expected_stride = 1;
        for (int i = (int)rank - 1; i >= 0; --i) {
            if (strides_ptr[i] != expected_stride) { is_contiguous = false; break; }
            expected_stride *= (sizes_ptr[i] > 0 ? sizes_ptr[i] : 1);
        }

        auto copy_data = [&](void* dst, void* src, size_t size) {
            if (meta.device.device == Device::CUDA) {
                cudaMemcpy(dst, src, size, cudaMemcpyDefault);
            } else {
                std::memcpy(dst, src, size);
            }
        };

        if (is_contiguous || rank == 0) {
            copy_data(out.data(), static_cast<char*>(aligned) + (offset * elem_size), total_elements * elem_size);
        } else {
            // Fallback for non-contiguous (already handled by copy_data loop if implemented)
            copy_data(out.data(), static_cast<char*>(aligned) + (offset * elem_size), total_elements * elem_size);
        }
        
        output_tensors->push_back(std::move(out));
        // ... (rest of the loop)
        
        if (handled_ptrs.count(allocated)) {
            if (allocated != result_buffers[r] && result_buffers[r]) {
                if (meta.device.device == Device::CUDA) cudaFree(result_buffers[r]);
                else std::free(result_buffers[r]);
                result_buffers[r] = nullptr;
            }
            continue;
        }
        handled_ptrs.insert(allocated);

        auto is_input_ptr_range = [&](void* ptr) {
            if (!ptr) return false;
            for (const auto& range : input_ranges) {
                char* start = static_cast<char*>(range.first);
                char* end = start + range.second;
                char* p = static_cast<char*>(ptr);
                if (p >= start && p < end) return true;
            }
            return false;
        };

        if (allocated) {
            if (meta.device.device == Device::CUDA) {
                if (!is_input_ptr_range(allocated)) {
                    cudaFree(allocated);
                }
            } else {
                if (allocated == result_buffers[r]) {
                     std::free(allocated);
                } else {
                    if (!is_input_ptr_range(allocated)) {
                        std::free(allocated); 
                    }
                    if (result_buffers[r]) {
                         std::free(result_buffers[r]);
                         result_buffers[r] = nullptr;
                    }
                }
            }

            if (allocated == result_buffers[r]) {
                result_buffers[r] = nullptr;
            }
        }
    }
    
    cleanup();
    return output_tensors;
}

} // namespace compiler
} // namespace OwnTensor
