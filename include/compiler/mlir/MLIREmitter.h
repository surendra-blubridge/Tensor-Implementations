#pragma once

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "Compiler/Dialect/nova/NovaDialect.h"
#include "Compiler/Dialect/nova/NovaOps.h"
#include <memory>
#include <vector>
#include <string>
#include <variant>
#include <unordered_map>
#include "core/Tensor.h"

namespace OwnTensor {
namespace compiler {

// Forward declarations
class Node;

// Tensor metadata for MLIR emission
struct TensorMetadata {
    std::vector<int64_t> shape;
    Dtype dtype;
    int device{0}; // 0 for CPU, 1 for GPU
};

// Argument sources for a Step
struct ArgInput  { int idx; };
struct ArgParam  { int idx; };
struct ArgSlot   { int slot; };
struct ArgLit    { 
    Tensor t; 
    ArgLit(Tensor tensor) : t(std::move(tensor)) {}
};
using Arg = std::variant<ArgInput, ArgParam, ArgSlot, ArgLit>;

// Operation types (subset of what Nova supports)
enum class OpType {
    Add, Sub, Mul, Div,
    Matmul, Transpose, Constant,
    Relu, Sigmoid, Tanh, Exp, Log, Sign, Abs,
    Sum, Mean, Max, Min,
    Gather, ScatterAdd,
    MSELoss, MAELoss, BCE, CCE, SparseCrossEntropy,
    Gelu, Softmax
};

// Step in execution plan
struct Step {
    OpType op;
    std::vector<Arg> args;
    int out_slot{};
    TensorMetadata out_meta;

    // Attributes for specific operations
    std::vector<int64_t> axes;        // For Sum, Mean, Max
    int64_t dim{1};                   // For Softmax
    int64_t axis1{0}, axis2{1};       // For Transpose
    int64_t axis{0};                  // For Gather, ScatterAdd
};

// Compilation plan
struct Plan {
    std::vector<TensorMetadata> in_meta;
    std::vector<TensorMetadata> param_meta;
    std::vector<Step> steps;
    int num_slots{0};
    std::vector<int> out_slots;
};

class MLIREmitter {
public:
    MLIREmitter();
    ~MLIREmitter();

    /// Emit MLIR module from a compilation plan
    std::pair<mlir::OwningOpRef<mlir::ModuleOp>, std::string> 
    emitModule(const Plan& plan);

    std::shared_ptr<mlir::MLIRContext> getContext() { return context_; }

private:
    std::shared_ptr<mlir::MLIRContext> context_;

    mlir::Type dtypeToMLIRType(mlir::OpBuilder& builder, Dtype dtype);

    mlir::RankedTensorType createTensorType(
        mlir::OpBuilder& builder,
        const std::vector<int64_t>& shape,
        Dtype dtype,
        int device = 0
    );

    void registerDialects();
};

} // namespace compiler
} // namespace OwnTensor
