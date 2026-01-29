#include "core/Tensor.h"
#include "autograd/ops_template.h"
#include "autograd/operations/MatrixOps.h"
#include "autograd/operations/BinaryOps.h"
#include "autograd/operations/ActivationOps.h"
#include "autograd/operations/LossOps.h"
#include "compiler/mlir/GraphCompiler.h"
#include <iostream>

using namespace OwnTensor;
using namespace OwnTensor::compiler;

void test_gelu_softmax() {
    std::cout << "\n--- Testing GELU and Softmax Backward Emission ---" << std::endl;
    auto x = Tensor::ones(Shape{{1, 10}}, TensorOptions().with_req_grad(true));
    auto h1 = autograd::gelu(x);
    auto output = autograd::softmax(h1, 1);
    
    GraphCompiler compiler;
    CompileOptions opts;
    opts.include_backward = true;
    
    auto compiled = compiler.compile(output, {x}, {}, opts);
    std::cout << "GELU + Softmax MLIR:\n" << compiled.mlir_source << std::endl;
}

void test_losses() {
    std::cout << "\n--- Testing MAE, BCE, CCE, and SCE Loss Backward Emission ---" << std::endl;
    auto pred = Tensor::ones(Shape{{1, 4}}, TensorOptions().with_req_grad(true));
    auto target = Tensor::ones(Shape{{1, 4}}, TensorOptions());
    
    GraphCompiler compiler;
    CompileOptions opts;
    opts.include_backward = true;

    // MAE
    auto mae = autograd::mae_loss(pred, target);
    auto compiled_mae = compiler.compile(mae, {target}, {pred}, opts);
    std::cout << "MAE Loss MLIR:\n" << compiled_mae.mlir_source << std::endl;

    // BCE
    auto bce = autograd::binary_cross_entropy(pred, target);
    auto compiled_bce = compiler.compile(bce, {target}, {pred}, opts);
    std::cout << "BCE Loss MLIR:\n" << compiled_bce.mlir_source << std::endl;

    // CCE
    auto cce = autograd::categorical_cross_entropy(pred, target);
    auto compiled_cce = compiler.compile(cce, {target}, {pred}, opts);
    std::cout << "CCE Loss MLIR:\n" << compiled_cce.mlir_source << std::endl;

    // SCE
    auto logits = Tensor::ones(Shape{{1, 4}}, TensorOptions().with_req_grad(true));
    auto targets_sce = Tensor::ones(Shape{{1}}, TensorOptions().with_dtype(Dtype::Int64));
    auto sce = autograd::sparse_cross_entropy_loss(logits, targets_sce);
    auto compiled_sce = compiler.compile(sce, {targets_sce}, {logits}, opts);
    std::cout << "SCE Loss MLIR:\n" << compiled_sce.mlir_source << std::endl;
}

int main() {
    test_gelu_softmax();
    test_losses();
    return 0;
}
