#include "core/Tensor.h"
#include "autograd/ops_template.h"
#include "autograd/operations/MatrixOps.h"
#include "autograd/operations/BinaryOps.h"
#include "autograd/operations/ActivationOps.h"
#include "autograd/operations/TrigonometryOps.h"
#include "autograd/operations/LossOps.h"
#include "compiler/mlir/GraphCompiler.h"
#include <iostream>

using namespace OwnTensor;
using namespace OwnTensor::compiler;

int main() {
    std::cout << "Testing 3-Layer MLP with Relu,  Tanh, gelu  activations and sparse cross entropy loss..." << std::endl;
    
    // Input: 1x10
    auto x = Tensor::ones(Shape{{1, 10}}, TensorOptions().with_req_grad(true).with_device(Device::CUDA));
    
    // Layer 1: 10 -> 8 with Relu
    auto w1 = Tensor::ones(Shape{{10, 8}}, TensorOptions().with_req_grad(true).with_device(Device::CUDA));
    auto b1 = Tensor::ones(Shape{{1, 8}}, TensorOptions().with_req_grad(true).with_device(Device::CUDA));
    auto h1 = autograd::matmul(x, w1);
    auto h1_bias = autograd::add(h1, b1);
    auto a1 = autograd::relu(h1_bias);
    
    // Layer 2: 8 -> 6 with Sigmoid
    auto w2 = Tensor::ones(Shape{{8, 6}}, TensorOptions().with_req_grad(true).with_device(Device::CUDA));
    auto b2 = Tensor::ones(Shape{{1, 6}}, TensorOptions().with_req_grad(true).with_device(Device::CUDA));
    auto h2 = autograd::matmul(a1, w2);
    auto h2_bias = autograd::add(h2, b2);
    auto a2 = autograd::tanh(h2_bias);
    
    // Layer 3: 6 -> 4 with Tanh
    auto w3 = Tensor::ones(Shape{{6, 4}}, TensorOptions().with_req_grad(true).with_device(Device::CUDA));
    auto b3 = Tensor::ones(Shape{{1, 4}}, TensorOptions().with_req_grad(true).with_device(Device::CUDA));
    auto h3 = autograd::matmul(a2, w3);
    auto h3_bias = autograd::add(h3, b3);
    auto output = autograd::gelu(h3_bias);
    
    // MSE Loss
    auto target = Tensor::ones(Shape{{1}}, TensorOptions().with_dtype(Dtype::Int32).with_device(Device::CUDA));
    auto loss = autograd::sparse_cross_entropy_loss(output, target);
    
    // Compile with backward pass
    GraphCompiler compiler;
    CompileOptions opts;
    opts.include_backward = true;
    
    // Parameters: x, w1, b1, w2, b2, w3, b3
    std::vector<Tensor> params = {w1, b1, w2, b2, w3, b3};
    
    auto compiled = compiler.compile(loss, {x, target}, params, opts);
    std::cout << "\n3-Layer MLP MLIR:\n" << compiled.mlir_source << std::endl;
    
    return 0;
}
