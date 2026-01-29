#include "core/Tensor.h"
#include "autograd/ops_template.h"
#include "autograd/operations/ActivationOps.h"
#include "autograd/operations/TrigonometryOps.h"
#include "compiler/mlir/GraphCompiler.h"
#include <iostream>

using namespace OwnTensor;
using namespace OwnTensor::compiler;

int main() {
    // Test Relu
    {
        std::cout << "Testing Relu Backward..." << std::endl;
        auto x = Tensor::randn<float>(Shape{{5, 5}}, TensorOptions().with_req_grad(true));
        auto y = autograd::relu(x);
        
        GraphCompiler compiler;
        CompileOptions opts;
        opts.include_backward = true;
        
        auto compiled = compiler.compile(y, {x}, {x}, opts);
        std::cout << "Relu MLIR:\n" << compiled.mlir_source << std::endl;
    }

    // Test Sigmoid
    {
        std::cout << "\nTesting Sigmoid Backward..." << std::endl;
        auto x = Tensor::randn<float>(Shape{{5, 5}}, TensorOptions().with_req_grad(true));
        auto y = autograd::sigmoid(x);
        
        GraphCompiler compiler;
        CompileOptions opts;
        opts.include_backward = true;
        
        auto compiled = compiler.compile(y, {x}, {x}, opts);
        std::cout << "Sigmoid MLIR:\n" << compiled.mlir_source << std::endl;
    }

    // Test Tanh
    {
        std::cout << "\nTesting Tanh Backward..." << std::endl;
        auto x = Tensor::randn<float>(Shape{{5, 5}}, TensorOptions().with_req_grad(true));
        auto y = autograd::tanh(x);
        
        GraphCompiler compiler;
        CompileOptions opts;
        opts.include_backward = true;
        
        auto compiled = compiler.compile(y, {x}, {x}, opts);
        std::cout << "Tanh MLIR:\n" << compiled.mlir_source << std::endl;
    }

    return 0;
}
