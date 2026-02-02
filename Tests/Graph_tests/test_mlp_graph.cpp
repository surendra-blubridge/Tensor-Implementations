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
    Tensor W1 = Tensor::full(Shape{{4, 8}}, req_grad, 0.1f);
    Tensor b1 = Tensor::full(Shape{{8}}, req_grad, 0.05f);
    
    // Layer 2: 8 -> 4
    Tensor W2 = Tensor::full(Shape{{8, 4}}, req_grad, 0.2f);
    Tensor b2 = Tensor::full(Shape{{4}}, req_grad, 0.1f);
    
    // Layer 3: 4 -> 2
    // Use different values for the two output classes to break symmetry
    Tensor W3 = Tensor::ones(Shape{{4, 2}}, req_grad);
    W3.data<float>()[0] = 0.5f; // First class weights
    W3.data<float>()[1] = -0.5f; // Second class weights
    
    Tensor b3 = Tensor::ones(Shape{{2}}, req_grad);
    b3.data<float>()[0] = 0.1f;
    b3.data<float>()[1] = -0.1f;
    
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
    // Verify compilation
    if (!compiled.is_compiled) {
        std::cerr << "Error: Graph compilation failed.\n";
        return 1; // Changed from `return;` to `return 1;` to maintain `main`'s return type.
    }
    std::cout << "✓ Compilation successful\n" << std::endl;

    // DEBUG: Print MLIR source
    // std::cout << "--- MLIR Source ---" << std::endl;
    // std::cout << compiled.mlir_source << std::endl;
    // std::cout << "-------------------" << std::endl;
    
    // Execute
    std::cout << "Executing compiled function...\n";
    std::vector<Tensor> outputs;
    compiled.run({x, target}, {W1, b1, W2, b2, W3, b3}, outputs);
    
    std::cout << "✓ Execution successful\n\n";
    
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\nResults:\n--------\n";
    std::cout << "Loss value: " << outputs[0].data<float>()[0] << "\n";
    
    for (size_t i = 0; i < outputs.size(); ++i) {
        float sum = 0;
        int64_t numel = outputs[i].numel();
        const float* d = outputs[i].data<float>();
        for (int64_t j = 0; j < numel; ++j) sum += d[j];
        std::cout << "Output [" << i << "] sum: " << sum << " (numel=" << numel << ")" << std::endl;
    }

    std::cout << "\nVerifying against Eager Mode...\n";
    loss.backward();
    
    auto verify = [](const std::string& name, const Tensor& eager_grad, const Tensor& jit_grad) {
        float eager_sum = 0;
        for (int64_t i = 0; i < eager_grad.numel(); ++i) eager_sum += eager_grad.data<float>()[i];
        
        float jit_sum = 0;
        for (int64_t i = 0; i < jit_grad.numel(); ++i) jit_sum += jit_grad.data<float>()[i];
        
        std::cout << name << ": Eager Sum=" << eager_sum << ", JIT Sum=" << jit_sum;
        
        if (std::abs(eager_sum - jit_sum) < 1e-5) {
            std::cout << " [PASS]\n";
        } else {
            std::cout << " [FAIL] diff=" << std::abs(eager_sum - jit_sum) << "\n";
        }
    };
    
    if (outputs.size() >= 8) {
        verify("W1 grad", W1.grad_view(), outputs[2]);
        verify("b1 grad", b1.grad_view(), outputs[3]);
        verify("W2 grad", W2.grad_view(), outputs[4]);
        verify("b2 grad", b2.grad_view(), outputs[5]);
        verify("W3 grad", W3.grad_view(), outputs[6]);
        verify("b3 grad", b3.grad_view(), outputs[7]);
    }

    std::cout << "\n=== Graph Mode Test COMPLETE! ===\n";
    return 0;
}
