#include "core/Tensor.h"
#include "autograd/AutogradOps.h"
#include "ops/ScalarOps.h"
#include <iostream>
#include <iomanip>
#include <cmath>

using namespace OwnTensor;

int main() {
    std::cout << "\n=== Testing MLP Eager Mode (Deterministic) ===\n\n";
    
    TensorOptions req_grad = TensorOptions().with_req_grad(true);
    
    // Layer 1: 4 -> 8
    Tensor W1(Shape{{4, 8}}, req_grad);
    W1.fill(0.1f);
    for (size_t i = 0; i < W1.numel(); ++i) W1.data<float>()[i] += 0.01f * i;
    
    Tensor b1(Shape{{8}}, req_grad);
    b1.fill(0.05f);
    
    // Layer 2: 8 -> 4
    Tensor W2(Shape{{8, 4}}, req_grad);
    W2.fill(0.1f);
    for (size_t i = 0; i < W2.numel(); ++i) W2.data<float>()[i] += 0.01f * i;
    
    Tensor b2(Shape{{4}}, req_grad);
    b2.fill(0.05f);
    
    // Layer 3: 4 -> 2
    Tensor W3(Shape{{4, 2}}, req_grad);
    W3.fill(0.1f);
    for (size_t i = 0; i < W3.numel(); ++i) W3.data<float>()[i] += 0.01f * i;
    
    Tensor b3(Shape{{2}}, req_grad);
    b3.fill(0.05f);
    
    std::cout << "✓ Parameters initialized deterministically with symmetry breaking\n";
    
    // Input: 1x4
    Tensor x = Tensor::ones(Shape{{1, 4}}, TensorOptions().with_req_grad(false)) * 0.5f;
    x.data<float>()[0] = 1.0f; // Break symmetry
    Tensor target = Tensor::ones(Shape{{1}}, TensorOptions().with_dtype(Dtype::Int64)); // Target class 1
    
    std::cout << "✓ Input x (non-symmetric) and target initialized\n\n";
    
    // Forward pass
    std::cout << "Forward pass...\n";
    
    // Layer 1: h1 = gelu(x @ W1 + b1)
    Tensor z1 = autograd::add(autograd::matmul(x, W1), b1);
    Tensor h1 = autograd::gelu(z1);
    
    // Layer 2: h2 = relu(h1 @ W2 + b2)
    Tensor z2 = autograd::add(autograd::matmul(h1, W2), b2);
    Tensor h2 = autograd::relu(z2);
    
    // Layer 3: logits = sigmoid(h2 @ W3 + b3)
    Tensor z3 = autograd::add(autograd::matmul(h2, W3), b3);
    Tensor logits = autograd::sigmoid(z3);
    
    // Loss
    Tensor loss = autograd::sparse_cross_entropy_loss(logits, target);
    
    std::cout << "✓ Forward pass complete!\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Loss value: " << loss.data<float>()[0] << "\n\n";
    
    // Backward pass
    std::cout << "Backward pass...\n";
    loss.backward();
    std::cout << "✓ loss.backward() executed!\n\n";
    
    // Check gradients
    auto print_grad_stats = [](const std::string& name, const Tensor& t) {
        if (t.owns_grad()) {
            const float* g = t.grad<float>();
            float sum = 0.0f;
            for (size_t i = 0; i < t.numel(); ++i) sum += g[i];
            std::cout << name << " gradient sum: " << sum << "\n";
            std::cout << name << " first 5 values: ";
            for (size_t i = 0; i < std::min(t.numel(), (size_t)5); ++i) {
                std::cout << g[i] << " ";
            }
            std::cout << "\n";
        } else {
            std::cout << name << " has NO gradient\n";
        }
    };
    
    print_grad_stats("W1", W1);
    print_grad_stats("b1", b1);
    print_grad_stats("W2", W2);
    print_grad_stats("b2", b2);
    print_grad_stats("W3", W3);
    print_grad_stats("b3", b3);
    
    std::cout << "\n=== Eager Mode Test COMPLETE! ===\n";
    
    return 0;
}
