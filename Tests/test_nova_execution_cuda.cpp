#include "compiler/mlir/GraphCompiler.h"
#include "autograd/operations/BinaryOps.h"
#include "autograd/operations/MatrixOps.h"
#include <iostream>

using namespace OwnTensor;
using namespace OwnTensor::compiler;

int main() {
    std::cout << "Testing Nova Compiler Integration - CUDA Forward Pass\n";
    std::cout << "=====================================================\n\n";
    
    // Create simple graph: z = x * w + b
    // Use CUDA device
    auto x = Tensor::ones(Shape{{2, 3}}, TensorOptions().with_device(DeviceIndex(Device::CUDA)).with_req_grad(true));
    auto w = Tensor::ones(Shape{{3, 4}}, TensorOptions().with_device(DeviceIndex(Device::CUDA)).with_req_grad(true));
    auto b = Tensor::ones(Shape{{2, 4}}, TensorOptions().with_device(DeviceIndex(Device::CUDA)).with_req_grad(true));
    
    auto y = autograd::matmul(x, w);
    auto z = autograd::add(y, b);

    std::cout << "Graph created: z = matmul(x, w) + b (on CUDA)\n";
    
    // Compile with execution enabled
    GraphCompiler compiler;
    CompileOptions opts;
    opts.compile_to_executable = true;
    opts.target_device = "cuda";

    std::cout << "Compiling graph to executable for CUDA...\n";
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
    
    if (!outputs.empty()) {
        // Copy to CPU for printing
        auto out_cpu = outputs[0].to_cpu();
        std::cout << "Output[0] shape: [";
        for (auto d : out_cpu.shape().dims) std::cout << d << " ";
        std::cout << "]\n";
        
        std::cout << "Output[0] data (first 5 elements): ";
        auto* data = out_cpu.data<float>();
        for (int i = 0; i < std::min(5, (int)out_cpu.numel()); ++i) {
            std::cout << data[i] << " ";
        }
        std::cout << "\n";
        std::cout << "Expected value: 4.0 (all elements)\n";
    }
    
    std::cout << "\n✓ Test completed successfully!\n";
    return 0;
}
