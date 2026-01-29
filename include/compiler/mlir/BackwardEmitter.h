#pragma once

#include "compiler/mlir/MLIREmitter.h"
#include "autograd/Node.h"
#include <unordered_map>

namespace OwnTensor {
namespace compiler {

class BackwardEmitter {
public:
    BackwardEmitter(Plan& plan);

    /// Emit backward pass steps for the given output node
    void emitBackward(OwnTensor::Node* outputNode);

    void setTensorMapping(const std::unordered_map<TensorImpl*, int>& mapping) {
        tensorToSlot_ = mapping;
    }

    void set_grad_slot(OwnTensor::Node* node, int slot) {
        grad_slot_of_[node] = slot;
    }

    int get_grad_slot(OwnTensor::Node* node);

private:
    Plan& plan_;
    std::unordered_map<OwnTensor::Node*, int> grad_slot_of_;
    std::unordered_map<TensorImpl*, int> tensorToSlot_;

    int get_tensor_slot(const Tensor& t);
    void accumulate_grad(OwnTensor::Node* node, int grad_slot);
    Arg make_arg(int slot);
    TensorMetadata get_meta(const Arg& arg);
    
    // VJP rules for different operations
    void emitAddBackward(OwnTensor::Node* node, int gy_slot);
    void emitSubBackward(OwnTensor::Node* node, int gy_slot);
    void emitMulBackward(OwnTensor::Node* node, int gy_slot);
    void emitDivBackward(OwnTensor::Node* node, int gy_slot);
    void emitMatmulBackward(OwnTensor::Node* node, int gy_slot);
    void emitReluBackward(OwnTensor::Node* node, int gy_slot);
    void emitSigmoidBackward(OwnTensor::Node* node, int gy_slot);
    void emitTanhBackward(OwnTensor::Node* node, int gy_slot);
    void emitMSELossBackward(OwnTensor::Node* node, int gy_slot);
    void emitGELUBackward(OwnTensor::Node* node, int gy_slot);
    void emitSoftmaxBackward(OwnTensor::Node* node, int gy_slot);
    void emitMAELossBackward(OwnTensor::Node* node, int gy_slot);
    void emitBCELossBackward(OwnTensor::Node* node, int gy_slot);
    void emitCCELossBackward(OwnTensor::Node* node, int gy_slot);
    void emitSparseCrossEntropyLossBackward(OwnTensor::Node* node, int gy_slot);
};

} // namespace compiler
} // namespace OwnTensor
