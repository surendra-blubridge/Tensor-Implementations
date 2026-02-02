#include "compiler/mlir/MLIREmitter.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "llvm/Support/raw_ostream.h"
#include <iostream>

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Arith/Transforms/BufferDeallocationOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/Transforms/BufferDeallocationOpInterfaceImpl.h"
#include "mlir/Dialect/GPU/Transforms/BufferDeallocationOpInterfaceImpl.h"


namespace OwnTensor {
namespace compiler {

MLIREmitter::MLIREmitter() {
    context_ = std::make_shared<mlir::MLIRContext>();
    
    mlir::DialectRegistry registry;
    registry.insert<mlir::nova::NovaDialect>();
    registry.insert<mlir::func::FuncDialect>();
    registry.insert<mlir::arith::ArithDialect>();
    registry.insert<mlir::tosa::TosaDialect>();
    registry.insert<mlir::linalg::LinalgDialect>();
    registry.insert<mlir::tensor::TensorDialect>();
    registry.insert<mlir::scf::SCFDialect>();
    registry.insert<mlir::vector::VectorDialect>();
    registry.insert<mlir::memref::MemRefDialect>();
    registry.insert<mlir::bufferization::BufferizationDialect>();
    
    // Register interfaces
    mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::linalg::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::arith::registerBufferDeallocationOpInterfaceExternalModels(registry);
    mlir::scf::registerBufferDeallocationOpInterfaceExternalModels(registry);
    mlir::gpu::registerBufferDeallocationOpInterfaceExternalModels(registry);
    mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::scf::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::vector::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(registry);

    
    context_->appendDialectRegistry(registry);
    context_->loadAllAvailableDialects();
}

MLIREmitter::~MLIREmitter() = default;

void MLIREmitter::registerDialects() {
    // Already handled in constructor via registry
}

mlir::Type MLIREmitter::dtypeToMLIRType(mlir::OpBuilder& builder, Dtype dtype) {
    switch (dtype) {
        case Dtype::Float32: return builder.getF32Type();
        case Dtype::Float64: return builder.getF64Type();
        case Dtype::Int32: return builder.getI32Type();
        case Dtype::Int64: return builder.getI64Type();
        case Dtype::Bool: return builder.getI1Type();
        default: return builder.getF32Type(); // Default to F32
    }
}

mlir::RankedTensorType MLIREmitter::createTensorType(
    mlir::OpBuilder& builder,
    const std::vector<int64_t>& shape,
    Dtype dtype,
    int device
) {
    auto elementType = dtypeToMLIRType(builder, dtype);
    if (device == 1) {
        auto deviceAttr = mlir::nova::NovaDeviceAttr::get(context_.get(), mlir::StringAttr::get(context_.get(), "1"));
        return mlir::RankedTensorType::get(shape, elementType, deviceAttr);
    }
    return mlir::RankedTensorType::get(shape, elementType);
}

std::pair<mlir::OwningOpRef<mlir::ModuleOp>, std::string> 
MLIREmitter::emitModule(const Plan& plan) {
    mlir::OpBuilder builder(context_.get());
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    builder.setInsertionPointToEnd(module.getBody());

    // Create function signature
    std::vector<mlir::Type> inputTypes;
    for (const auto& meta : plan.in_meta) {
        inputTypes.push_back(createTensorType(builder, meta.shape, meta.dtype, meta.device));
    }
    for (const auto& meta : plan.param_meta) {
        inputTypes.push_back(createTensorType(builder, meta.shape, meta.dtype, meta.device));
    }

    std::vector<mlir::Type> outputTypes;
    // We need to determine output types from the plan.out_slots
    // For now, let's assume we can find them in the steps or we need to pre-calculate them.
    // A better way is to have out_meta in the Plan for each out_slot.
    // Let's assume for now we can find the type from the step that produces it.
    std::unordered_map<int, mlir::Value> slotMap;

    auto funcType = builder.getFunctionType(inputTypes, {}); // Return types added later
    auto func = builder.create<mlir::func::FuncOp>(builder.getUnknownLoc(), "main1", funcType);
    func->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
    auto entryBlock = func.addEntryBlock();
    builder.setInsertionPointToStart(entryBlock);
    std::cout << "[DEBUG] MLIREmitter: Function created." << std::endl;

    // Map inputs and params to slots
    int argIdx = 0;
    for (size_t i = 0; i < plan.in_meta.size(); ++i) {
        slotMap[-(int)(i + 1)] = entryBlock->getArgument(argIdx++);
    }
    for (size_t i = 0; i < plan.param_meta.size(); ++i) {
        slotMap[-(int)(plan.in_meta.size() + i + 1)] = entryBlock->getArgument(argIdx++);
    }

    auto loc = builder.getUnknownLoc();

    for (const auto& step : plan.steps) {
        // std::cout << "[DEBUG] MLIREmitter: Processing step op=" << (int)step.op << " out_slot=" << step.out_slot << std::endl;
        std::vector<mlir::Value> operands;
        for (const auto& arg : step.args) {
            if (std::holds_alternative<ArgInput>(arg)) {
                int key = -(std::get<ArgInput>(arg).idx + 1);
                if (slotMap.count(key)) operands.push_back(slotMap[key]);
                else llvm::errs() << "Missing input slot: " << key << "\n";
            } else if (std::holds_alternative<ArgParam>(arg)) {
                int key = -(int)(plan.in_meta.size() + std::get<ArgParam>(arg).idx + 1);
                if (slotMap.count(key)) operands.push_back(slotMap[key]);
                else llvm::errs() << "Missing param slot: " << key << "\n";
            } else if (std::holds_alternative<ArgSlot>(arg)) {
                int key = std::get<ArgSlot>(arg).slot;
                if (slotMap.count(key)) operands.push_back(slotMap[key]);
                else llvm::errs() << "Missing intermediate slot: " << key << "\n";
            } else if (std::holds_alternative<ArgLit>(arg)) {
                auto& t = std::get<ArgLit>(arg).t;
                
                // Transfer to CPU if on CUDA device to avoid segfault when accessing GPU memory
                Tensor t_cpu = t.device().is_cuda() ? t.to_cpu() : t;
                
                auto type = createTensorType(builder, t.shape().dims, t.dtype(), t.device().is_cuda() ? 1 : 0);
                mlir::DenseElementsAttr attr;
                
                if (t.dtype() == Dtype::Float32) {
                    std::vector<float> data(t.numel());
                    for (int64_t i = 0; i < (int64_t)t.numel(); ++i) data[i] = t_cpu.data<float>()[i];
                    attr = mlir::DenseElementsAttr::get(type, llvm::ArrayRef<float>(data));
                } else if (t.dtype() == Dtype::Int32) {
                    std::vector<int32_t> data(t.numel());
                    for (int64_t i = 0; i < (int64_t)t.numel(); ++i) data[i] = t_cpu.data<int32_t>()[i];
                    attr = mlir::DenseElementsAttr::get(type, llvm::ArrayRef<int32_t>(data));
                } else if (t.dtype() == Dtype::Int64) {
                    std::vector<int64_t> data(t.numel());
                    for (int64_t i = 0; i < (int64_t)t.numel(); ++i) data[i] = t_cpu.data<int64_t>()[i];
                    attr = mlir::DenseElementsAttr::get(type, llvm::ArrayRef<int64_t>(data));
                } else if (t.dtype() == Dtype::Float64) {
                    std::vector<double> data(t.numel());
                    for (int64_t i = 0; i < (int64_t)t.numel(); ++i) data[i] = t_cpu.data<double>()[i];
                    attr = mlir::DenseElementsAttr::get(type, llvm::ArrayRef<double>(data));
                } else {
                    // Fallback to float for now or throw error
                    std::vector<float> data(t.numel());
                    for (int64_t i = 0; i < (int64_t)t.numel(); ++i) data[i] = static_cast<float>(t_cpu.data<float>()[i]);
                    attr = mlir::DenseElementsAttr::get(type, llvm::ArrayRef<float>(data));
                }
                operands.push_back(builder.create<mlir::nova::ConstantOp>(loc, type, attr).getResult());
            }
        }

        auto resultType = createTensorType(builder, step.out_meta.shape, step.out_meta.dtype, step.out_meta.device);
        mlir::Value result;

        switch (step.op) {
            case OpType::Add:
                result = builder.create<::mlir::nova::AddOp>(loc, operands[0], operands[1]).getResult();
                break;
            case OpType::Sub:
                result = builder.create<::mlir::nova::SubOp>(loc, operands[0], operands[1]).getResult();
                break;
            case OpType::Mul:
                result = builder.create<::mlir::nova::MulOp>(loc, operands[0], operands[1]).getResult();
                break;
            case OpType::Div:
                result = builder.create<::mlir::nova::DivOp>(loc, operands[0], operands[1]).getResult();
                break;
            case OpType::Matmul:
                {
                    // std::cout << "[DEBUG] Creating MatmulOp. Operands: " << operands.size() << std::endl;
                    if (operands.size() < 2) {
                        std::cerr << "[ERROR] MatmulOp requires 2 operands, got " << operands.size() << std::endl;
                    }
                    // Nova Matmul
                    result = builder.create<::mlir::nova::MatmulOp>(loc, operands[0], operands[1]).getResult();
                }
                break;
            case OpType::Constant:
                if (operands.empty()) {
                    llvm::errs() << "Constant op requires an operand (ArgLit)\n";
                    return {mlir::OwningOpRef<mlir::ModuleOp>(module), ""};
                }
                result = operands[0];
                break;
            case OpType::Transpose:
                {
                    auto axes1 = builder.getI32IntegerAttr(static_cast<int32_t>(step.axis1));
                    auto axes2 = builder.getI32IntegerAttr(static_cast<int32_t>(step.axis2));
                    result = builder.create<::mlir::nova::TransposeOp>(loc, operands[0], axes1, axes2).getResult();
                }
                break;
            case OpType::Relu:
                result = builder.create<::mlir::nova::ReluOp>(loc, operands[0]).getResult();
                break;
            case OpType::Sigmoid:
                result = builder.create<::mlir::nova::SigmoidOp>(loc, operands[0]).getResult();
                break;
            case OpType::Tanh:
                result = builder.create<::mlir::nova::TanhOp>(loc, operands[0]).getResult();
                break;
            case OpType::Exp:
                result = builder.create<::mlir::nova::ExpOp>(loc, operands[0]).getResult();
                break;
            case OpType::Log:
                result = builder.create<::mlir::nova::LogOp>(loc, operands[0]).getResult();
                break;
            case OpType::Sign:
                result = builder.create<::mlir::nova::SignOp>(loc, operands[0]).getResult();
                break;
            case OpType::Sum:
                result = builder.create<::mlir::nova::ReduceOp>(
                    loc, mlir::nova::ReductionKind::SUM, operands[0], resultType, /*keepdims=*/true, /*dimension=*/llvm::ArrayRef<int64_t>(step.axes), /*ignore_nan=*/false
                ).getResult();
                break;
            case OpType::Mean:
                result = builder.create<::mlir::nova::ReduceOp>(
                    loc, mlir::nova::ReductionKind::MEAN, operands[0], resultType, /*keepdims=*/true, /*dimension=*/llvm::ArrayRef<int64_t>(step.axes), /*ignore_nan=*/false
                ).getResult();
                break;
            case OpType::Abs:
                result = builder.create<::mlir::nova::AbsOp>(loc, operands[0]).getResult();
                break;
            case OpType::Max:
                if (operands.size() == 2) {
                    result = builder.create<::mlir::nova::MaxOp>(loc, operands[0], operands[1]).getResult();
                } else {
                    result = builder.create<::mlir::nova::ReduceOp>(
                        loc, mlir::nova::ReductionKind::MAX, operands[0], resultType, /*keepdims=*/true, /*dimension=*/llvm::ArrayRef<int64_t>(step.axes), /*ignore_nan=*/false
                    ).getResult();
                }
                break;
            case OpType::Min:
                if (operands.size() == 2) {
                    result = builder.create<::mlir::nova::MinOp>(loc, operands[0], operands[1]).getResult();
                } else {
                    result = builder.create<::mlir::nova::ReduceOp>(
                        loc, mlir::nova::ReductionKind::MIN, operands[0], resultType, /*keepdims=*/true, /*dimension=*/llvm::ArrayRef<int64_t>(step.axes), /*ignore_nan=*/false
                    ).getResult();
                }
                break;
            case OpType::Gather:
                {
                    auto axisAttr = builder.getI64IntegerAttr(static_cast<int64_t>(step.axis));
                    result = builder.create<::mlir::nova::GatherOp>(loc, resultType, operands[0], operands[1], axisAttr).getResult();
                }
                break;
            case OpType::ScatterAdd:
                {
                    auto axisAttr = builder.getI64IntegerAttr(static_cast<int64_t>(step.axis));
                    result = builder.create<::mlir::nova::ScatterAddOp>(loc, resultType, operands[0], operands[1], operands[2], axisAttr).getResult();
                }
                break;
            case OpType::MSELoss:
                {
                    auto scalarType = createTensorType(builder, {}, step.out_meta.dtype, step.out_meta.device);
                    auto val = builder.create<::mlir::nova::MseOp>(loc, scalarType, operands[0], operands[1]).getResult();
                    if (resultType != scalarType) {
                        auto dimsAttr = builder.getI64ArrayAttr({});
                        result = builder.create<::mlir::nova::BroadcastInDimOp>(loc, resultType, val, dimsAttr).getResult();
                    } else {
                        result = val;
                    }
                }
                break;
            case OpType::MAELoss:
                {
                    auto scalarType = createTensorType(builder, {}, step.out_meta.dtype, step.out_meta.device);
                    auto val = builder.create<::mlir::nova::MaeOp>(loc, scalarType, operands[0], operands[1]).getResult();
                    if (resultType != scalarType) {
                        auto dimsAttr = builder.getI64ArrayAttr({});
                        result = builder.create<::mlir::nova::BroadcastInDimOp>(loc, resultType, val, dimsAttr).getResult();
                    } else {
                        result = val;
                    }
                }
                break;
            case OpType::BCE:
                {
                    auto scalarType = createTensorType(builder, {}, step.out_meta.dtype, step.out_meta.device);
                    auto val = builder.create<::mlir::nova::BceOp>(loc, scalarType, operands[0], operands[1]).getResult();
                    if (resultType != scalarType) {
                        auto dimsAttr = builder.getI64ArrayAttr({});
                        result = builder.create<::mlir::nova::BroadcastInDimOp>(loc, resultType, val, dimsAttr).getResult();
                    } else {
                        result = val;
                    }
                }
                break;
            case OpType::CCE:
                {
                    auto scalarType = createTensorType(builder, {}, step.out_meta.dtype, step.out_meta.device);
                    auto val = builder.create<::mlir::nova::CceOp>(loc, scalarType, operands[0], operands[1]).getResult();
                    if (resultType != scalarType) {
                        auto dimsAttr = builder.getI64ArrayAttr({});
                        result = builder.create<::mlir::nova::BroadcastInDimOp>(loc, resultType, val, dimsAttr).getResult();
                    } else {
                        result = val;
                    }
                }
                break;
            case OpType::Gelu:
                result = builder.create<::mlir::nova::GeluOp>(loc, operands[0]).getResult();
                break;
            case OpType::SparseCrossEntropy:
                {
                    auto scalarType = createTensorType(builder, {}, step.out_meta.dtype, step.out_meta.device);
                    auto val = builder.create<::mlir::nova::SceOp>(loc, scalarType, operands[1], operands[0]).getResult();
                    if (resultType != scalarType) {
                        auto dimsAttr = builder.getI64ArrayAttr({});
                        result = builder.create<::mlir::nova::BroadcastInDimOp>(loc, resultType, val, dimsAttr).getResult();
                    } else {
                        result = val;
                    }
                }
                break;
            case OpType::Softmax:
                {
                    auto dimAttr = builder.getI32IntegerAttr(static_cast<int32_t>(step.dim));
                    result = builder.create<::mlir::nova::SoftmaxOp>(loc, resultType, operands[0], dimAttr).getResult();
                }
                break;
            default:
                llvm::errs() << "Unsupported op in MLIR emission\n";
                return {mlir::OwningOpRef<mlir::ModuleOp>(module), ""};
        }

        slotMap[step.out_slot] = result;
    }

    // Create return statement
    std::vector<mlir::Value> returnValues;
    std::vector<mlir::Type> retTypes;
    for (int slot : plan.out_slots) {
        returnValues.push_back(slotMap[slot]);
        retTypes.push_back(slotMap[slot].getType());
    }
    
    // Update function type with return types
    func.setType(builder.getFunctionType(inputTypes, retTypes));
    builder.create<mlir::func::ReturnOp>(loc, returnValues);

    std::string mlirStr;
    llvm::raw_string_ostream os(mlirStr);
    module.print(os);
    os.flush();

    // Verify
    if (mlir::failed(mlir::verify(module))) {
        llvm::errs() << "MLIR module verification failed\n";
        return {mlir::OwningOpRef<mlir::ModuleOp>(module), ""};
    }

    return {mlir::OwningOpRef<mlir::ModuleOp>(module), mlirStr};
}

} // namespace compiler
} // namespace OwnTensor
