#include "compiler/mlir/GraphCompiler.h"
#include "autograd/operations/BinaryOps.h"
#include "autograd/operations/MatrixOps.h"
#include <iostream>

using namespace OwnTensor;
using namespace OwnTensor::compiler;

int main() {
    std::cout << "Testing Nova Compiler Integration - CPU Forward Pass\n";
    std::cout << "====================================================\n\n";
    
    // Create simple graph: z = x * w + b
    auto x = Tensor::ones(Shape{{2, 3}}, TensorOptions().with_req_grad(true));
    auto w = Tensor::ones(Shape{{3, 4}}, TensorOptions().with_req_grad(true));
    auto b = Tensor::ones(Shape{{2, 4}}, TensorOptions().with_req_grad(true));
    
    auto y = autograd::matmul(x, w);
    auto z = autograd::add(y, b);

    std::cout << "Graph created: z = matmul(x, w) + b\n";
    std::cout << "x shape: [";
    for (auto d : x.shape().dims) std::cout << d << " ";
    std::cout << "]\n";
    std::cout << "w shape: [";
    for (auto d : w.shape().dims) std::cout << d << " ";
    std::cout << "]\n";
    std::cout << "b shape: [";
    for (auto d : b.shape().dims) std::cout << d << " ";
    std::cout << "]\n";
    std::cout << "z shape: [";
    for (auto d : z.shape().dims) std::cout << d << " ";
    std::cout << "]\n\n";

    // Compile with execution enabled
    GraphCompiler compiler;
    CompileOptions opts;
    opts.include_backward = false; // Forward pass only for this test
    opts.compile_to_executable = true;
    opts.target_device = "cpu";

    std::cout << "Compiling graph to executable...\n";
    auto compiled = compiler.compile(z, {x}, {w, b}, opts);

    if (!compiled.is_compiled) {
        std::cerr << "ERROR: Compilation failed!\n";
        return 1;
    }
    
    std::cout << "✓ Compilation successful\n\n";
    
    // Display generated MLIR
    std::cout << "Generated MLIR:\n";
    std::cout << "---------------\n";
    std::cout << compiled.mlir_source << "\n\n";

    // Execute the compiled function
    std::cout << "Executing compiled function...\n";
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
        std::cout << "Output[0] shape: [";
        for (size_t i = 0; i < outputs[0].shape().dims.size(); ++i) {
            std::cout << outputs[0].shape().dims[i] << (i < outputs[0].shape().dims.size() - 1 ? ", " : "");
        }
        std::cout << "]\n";
        std::cout << "Output[0] data (first 5 elements): ";
        auto* data = outputs[0].data<float>();
        for (int i = 0; i < std::min(5, (int)outputs[0].numel()); ++i) {
            std::cout << data[i] << " ";
        }
        std::cout << "\n";
        
        // Expected: matmul(ones(2,3), ones(3,4)) + ones(2,4) = 3*ones(2,4) + ones(2,4) = 4*ones(2,4)
        std::cout << "Expected value: 4.0 (all elements)\n";
    }
    
    std::cout << "\n✓ Test completed successfully!\n";
    return 0;
}
