#pragma once

#include "compiler/mlir/MLIREmitter.h"
#include "compiler/mlir/BackwardEmitter.h"
#include <string>
#include <memory>

namespace OwnTensor {
namespace compiler {

struct Compiled {
    std::string mlir_source;
    std::shared_ptr<mlir::MLIRContext> context; // Destroyed last
    mlir::OwningOpRef<mlir::ModuleOp> mlir_module; // Destroyed first
    Plan plan; // Execution plan
    
    // Execution state
    void* compiled_func = nullptr;
    std::shared_ptr<void> jit_context;
    bool is_compiled = false;
    bool is_optimized = false;
    std::string target_device = "cpu";
    
    // Compile MLIR to executable shared library
    bool compileToExecutable(const std::string& device = "cpu");
    
    // Execute the compiled function
    bool run(const std::vector<Tensor>& inputs,
             const std::vector<Tensor>& params,
             std::vector<Tensor>& outputs);
    
    Compiled() = default;
    Compiled(Compiled&&) = default;
    Compiled& operator=(Compiled&&) = default;
    Compiled(const Compiled&) = delete;
    Compiled& operator=(const Compiled&) = delete;

    ~Compiled();
};

struct CompileOptions {
    bool include_backward = false;
    bool compile_to_executable = false;
    std::string target_device = "cpu"; // "cpu" or "cuda"
};


class GraphCompiler {
public:
    GraphCompiler();
    ~GraphCompiler();

    Compiled compile(const Tensor& output,
                    const std::vector<Tensor>& inputs,
                    const std::vector<Tensor>& params,
                    const CompileOptions& opts = {});

private:
    std::pair<Plan, std::vector<OwnTensor::Node*>> captureGraph(const Tensor& output,
                     const std::vector<Tensor>& inputs,
                     const std::vector<Tensor>& params,
                     std::unordered_map<TensorImpl*, int>& tensorToArg);
};

} // namespace compiler
} // namespace OwnTensor
