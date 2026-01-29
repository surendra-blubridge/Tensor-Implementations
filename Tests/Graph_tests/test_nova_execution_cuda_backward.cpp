#include "compiler/mlir/GraphCompiler.h"
#include "autograd/operations/BinaryOps.h"
#include "autograd/operations/MatrixOps.h"
#include <iostream>

using namespace OwnTensor;
using namespace OwnTensor::compiler;

int main() {
    std::cout << "Testing Nova Compiler Integration - CUDA Forward + Backward\n";
    std::cout << "==========================================================\n\n";
    
    // Create simple graph: z = x * w + b
    auto x = Tensor::ones(Shape{{2, 3}}, TensorOptions().with_device(DeviceIndex(Device::CUDA)).with_req_grad(true));
    auto w = Tensor::ones(Shape{{3, 4}}, TensorOptions().with_device(DeviceIndex(Device::CUDA)).with_req_grad(true));
    auto b = Tensor::ones(Shape{{2, 4}}, TensorOptions().with_device(DeviceIndex(Device::CUDA)).with_req_grad(true));
    
    auto y = autograd::matmul(x, w);
    auto z = autograd::add(y, b);

    std::cout << "Graph created: z = matmul(x, w) + b (on CUDA)\n";
    
    // Compile with execution enabled AND backward pass
    GraphCompiler compiler;
    CompileOptions opts;
    opts.include_backward = true; 
    opts.compile_to_executable = true;
    opts.target_device = "cuda";

    std::cout << "Compiling graph (Forward + Backward) to executable for CUDA...\n";
    auto compiled = compiler.compile(z, {x}, {w, b}, opts);

    if (!compiled.is_compiled) {
        std::cerr << "ERROR: Compilation failed!\n";
        return 1;
    }
    
    std::cout << "✓ Compilation successful\n\n";
    
    // Execute the compiled function
    std::cout << "Executing compiled function on CUDA...\n";
    std::vector<Tensor> outputs;
    if (!compiled.run({x}, {w, b}, outputs)) {
        std::cerr << "ERROR: Execution failed!\n";
        return 1;
    }
    
    std::cout << "✓ Execution successful\n\n";
    
    // Verify outputs
    std::cout << "Results:\n";
    std::cout << "--------\n";
    std::cout << "Number of outputs: " << outputs.size() << "\n";
    
    const char* names[] = {"z (Forward)", "dz/dz", "dz/dw", "dz/db", "dz/dx"};
    for (size_t i = 0; i < outputs.size(); ++i) {
        std::cout << "Output[" << i << "] (" << (i < 5 ? names[i] : "unknown") << ") data: ";
        auto out_cpu = outputs[i].to_cpu();
        auto* data = out_cpu.data<float>();
        for (int j = 0; j < std::min(5, (int)out_cpu.numel()); ++j) {
            std::cout << data[j] << " ";
        }
        std::cout << "\n";
    }
    
    std::cout << "\n✓ Test completed successfully!\n";
    return 0;
}
