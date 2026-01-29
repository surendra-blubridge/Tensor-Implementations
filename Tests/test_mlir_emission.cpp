#include "compiler/mlir/GraphCompiler.h"
#include "autograd/operations/BinaryOps.h"
#include "autograd/operations/MatrixOps.h"
#include <iostream>

using namespace OwnTensor;
using namespace OwnTensor::compiler;

int main() {
    // Create a simple graph: z = x * w + b
    auto x = Tensor::ones(Shape{{1, 10}}, TensorOptions().with_req_grad(true).with_device(Device::CUDA));
    auto w = Tensor::ones(Shape{{10, 5}}, TensorOptions().with_req_grad(true).with_device(Device::CUDA));
    auto b = Tensor::ones(Shape{{1, 5}}, TensorOptions().with_req_grad(true).with_device(Device::CUDA));
    
    auto y = autograd::matmul(x, w); // Use matmul for matrix shapes
    auto z = autograd::add(y, b);

    GraphCompiler compiler;
    CompileOptions opts;
    opts.include_backward = true;

    std::cout << "Compiling graph..." << std::endl;
    auto compiled = compiler.compile(z, {x}, {w, b}, opts);

    std::cout << "\nGenerated MLIR (Nova Dialect):" << std::endl;
    std::cout << compiled.mlir_source << std::endl;

    return 0;
}
