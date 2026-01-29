#include "core/Tensor.h"
#include "autograd/AutogradOps.h"
#include "ops/ScalarOps.h"
#include "compiler/mlir/GraphCompiler.h"
#include <iostream>
#include <iomanip>
#include <vector>

using namespace OwnTensor;
using namespace OwnTensor::compiler;

int main() {
    std::cout << "\n=== Testing MLP Graph Mode (Deterministic) ===\n\n";
    
    TensorOptions req_grad = TensorOptions().with_req_grad(true);
    
    // Layer 1: 4 -> 8
    Tensor W1 = Tensor::ones(Shape{{4, 8}}, req_grad) * 0.1f;
    Tensor b1 = Tensor::ones(Shape{{8}}, req_grad) * 0.05f;
    
    // Layer 2: 8 -> 4
    Tensor W2 = Tensor::ones(Shape{{8, 4}}, req_grad) * 0.1f;
    Tensor b2 = Tensor::ones(Shape{{4}}, req_grad) * 0.05f;
    
    // Layer 3: 4 -> 2
    Tensor W3 = Tensor::ones(Shape{{4, 2}}, req_grad) * 0.1f;
    Tensor b3 = Tensor::ones(Shape{{2}}, req_grad) * 0.05f;
    
    std::cout << "✓ Parameters initialized deterministically (all 0.1 or 0.05)\n";
    
    // Input: 1x4
    Tensor x = Tensor::ones(Shape{{1, 4}}, TensorOptions().with_req_grad(false)) * 0.5f;
    Tensor target = Tensor::ones(Shape{{1}}, TensorOptions().with_dtype(Dtype::Int32)); // Target class 1
    
    std::cout << "✓ Input x and target initialized\n\n";
    
    // Build the graph in eager mode first to capture it
    auto z1 = autograd::add(autograd::matmul(x, W1), b1);
    auto h1 = autograd::gelu(z1);
    auto z2 = autograd::add(autograd::matmul(h1, W2), b2);
    auto h2 = autograd::relu(z2);
    auto z3 = autograd::add(autograd::matmul(h2, W3), b3);
    auto logits = autograd::sigmoid(z3);
    auto loss = autograd::sparse_cross_entropy_loss(logits, target);
    
    std::cout << "Compiling graph (Forward + Backward) to executable...\n";
    
    GraphCompiler compiler;
    CompileOptions opts;
    opts.include_backward = true;
    opts.compile_to_executable = true;
    opts.target_device = "cpu";
    
    // Compile
    auto compiled = compiler.compile(loss, {x, target}, {W1, b1, W2, b2, W3, b3}, opts);
    
    if (!compiled.is_compiled) {
        std::cerr << "Error: Compilation failed\n";
        return 1;
    }
    std::cout << "✓ Compilation successful\n\n";
    
    // Execute
    std::cout << "Executing compiled function...\n";
    std::vector<Tensor> outputs;
    compiled.run({x, target}, {W1, b1, W2, b2, W3, b3}, outputs);
    
    std::cout << "✓ Execution successful\n\n";
    
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Results:\n";
    std::cout << "--------\n";
    
    // Output[0] is the loss
    std::cout << "Loss value: " << outputs[0].data<float>()[0] << "\n\n";
    
    // Gradients are in the subsequent outputs
    // Order of gradients in outputs:
    // 1. grad_loss (usually 1.0)
    // 2. grad_W1
    // 3. grad_b1
    // 4. grad_W2
    // 5. grad_b2
    // 6. grad_W3
    // 7. grad_b3
    
    auto print_grad_stats = [](const std::string& name, const Tensor& t) {
        const float* g = t.data<float>();
        float sum = 0.0f;
        for (size_t i = 0; i < t.numel(); ++i) sum += g[i];
        std::cout << name << " gradient sum: " << sum << "\n";
    };
    
    if (outputs.size() >= 8) {
        print_grad_stats("W1", outputs[2]);
        print_grad_stats("b1", outputs[3]);
        print_grad_stats("W2", outputs[4]);
        print_grad_stats("b2", outputs[5]);
        print_grad_stats("W3", outputs[6]);
        print_grad_stats("b3", outputs[7]);
    } else {
        std::cout << "Warning: Expected at least 8 outputs (loss + 7 gradients), but got " << outputs.size() << "\n";
    }
    
    std::cout << "\n=== Graph Mode Test COMPLETE! ===\n";
    
    return 0;
}
