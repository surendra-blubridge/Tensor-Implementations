#include "compiler/mlir/BackwardEmitter.h"
#include "autograd/Node.h"
#include "autograd/backward/BinaryBackward.h"
#include "autograd/backward/MatrixBackward.h"
#include "autograd/backward/ActivationBackward.h"
#include "autograd/backward/TrigonometryBackward.h"
#include "autograd/backward/LossBackward.h"
#include "core/TensorImpl.h"
#include "ops/ScalarOps.h"
#include "ops/TensorOps.h"
#include <iostream>

namespace OwnTensor {
namespace compiler {

BackwardEmitter::BackwardEmitter(Plan& plan) : plan_(plan) {}

void BackwardEmitter::emitBackward(OwnTensor::Node* outputNode) {
    if (!outputNode) {
        return;
    }

    std::string name = outputNode->name();
    int gy_slot = get_grad_slot(outputNode);

    if (name == "AddBackward") {
        emitAddBackward(outputNode, gy_slot);
    } else if (name == "SubBackward") {
        emitSubBackward(outputNode, gy_slot);
    } else if (name == "MulBackward") {
        emitMulBackward(outputNode, gy_slot);
    } else if (name == "DivBackward") {
        emitDivBackward(outputNode, gy_slot);
    } else if (name == "MatmulBackward") {
        emitMatmulBackward(outputNode, gy_slot);
    } else if (name == "ReluBackward") {
        emitReluBackward(outputNode, gy_slot);
    } else if (name == "SigmoidBackward") {
        emitSigmoidBackward(outputNode, gy_slot);
    } else if (name == "TanhBackward") {
        emitTanhBackward(outputNode, gy_slot);
    } else if (name == "MSELossBackward") {
        emitMSELossBackward(outputNode, gy_slot);
    } else if (name == "GeLUBackward") {
        emitGELUBackward(outputNode, gy_slot);
    } else if (name == "SoftmaxBackward") {
        emitSoftmaxBackward(outputNode, gy_slot);
    } else if (name == "MAELossBackward") {
        emitMAELossBackward(outputNode, gy_slot);
    } else if (name == "BCELossBackward") {
        emitBCELossBackward(outputNode, gy_slot);
    } else if (name == "CCELossBackward") {
        emitCCELossBackward(outputNode, gy_slot);
    } else if (name == "SparseCrossEntropyLossBackward") {
        emitSparseCrossEntropyLossBackward(outputNode, gy_slot);
    } else {
        std::cerr << "Warning: Unsupported backward node " << name << std::endl;
    }
}

int BackwardEmitter::get_grad_slot(OwnTensor::Node* node) {
    if (grad_slot_of_.count(node)) {
        return grad_slot_of_[node];
    }
    return -1; 
}

int BackwardEmitter::get_tensor_slot(const Tensor& t) {
    TensorImpl* impl = t.unsafeGetTensorImpl();
    if (tensorToSlot_.count(impl)) {
        return tensorToSlot_[impl];
    }
    return -999999; // Unique not found value
}

Arg BackwardEmitter::make_arg(int slot) {
    if (slot < 0) {
        int idx = -slot - 1;
        if (idx < (int)plan_.in_meta.size()) return ArgInput{idx};
        return ArgParam{idx - (int)plan_.in_meta.size()};
    }
    return ArgSlot{slot};
}

TensorMetadata BackwardEmitter::get_meta(const Arg& arg) {
    if (std::holds_alternative<ArgInput>(arg)) {
        return plan_.in_meta[std::get<ArgInput>(arg).idx];
    } else if (std::holds_alternative<ArgParam>(arg)) {
        return plan_.param_meta[std::get<ArgParam>(arg).idx];
    } else if (std::holds_alternative<ArgSlot>(arg)) {
        int slot = std::get<ArgSlot>(arg).slot;
        // Find step with this out_slot
        for (const auto& step : plan_.steps) {
            if (step.out_slot == slot) return step.out_meta;
        }
    } else if (std::holds_alternative<ArgLit>(arg)) {
        const auto& t = std::get<ArgLit>(arg).t;
        TensorMetadata meta;
        meta.shape = t.shape().dims;
        meta.dtype = t.dtype();
        meta.device = t.device().is_cuda() ? 1 : 0;
        return meta;
    }
    return {};
}

void BackwardEmitter::accumulate_grad(OwnTensor::Node* node, int grad_slot) {
    if (!node) {
        return;
    }
    if (grad_slot_of_.count(node)) {
        // Add to existing gradient
        int old_slot = grad_slot_of_[node];
        Step st;
        st.op = OpType::Add;
        st.args.push_back(ArgSlot{old_slot});
        st.args.push_back(ArgSlot{grad_slot});
        st.out_slot = plan_.num_slots++;
        st.out_meta = get_meta(ArgSlot{grad_slot}); // Should match
        int out_slot = st.out_slot;
        plan_.steps.push_back(std::move(st));
        grad_slot_of_[node] = out_slot;
    } else {
        grad_slot_of_[node] = grad_slot;
    }
}

void BackwardEmitter::emitAddBackward(OwnTensor::Node* node, int gy_slot) {
    // grad_a = gy, grad_b = gy
    for (size_t i = 0; i < node->num_inputs(); ++i) {
        auto edge = node->next_edge(i);
        if (edge.is_valid()) {
            accumulate_grad(edge.function.get(), gy_slot);
        }
    }
}

void BackwardEmitter::emitSubBackward(OwnTensor::Node* node, int gy_slot) {
    // grad_a = gy, grad_b = -gy
    auto edge0 = node->next_edge(0);
    if (edge0.is_valid()) {
        accumulate_grad(edge0.function.get(), gy_slot);
    }
    
    auto edge1 = node->next_edge(1);
    if (edge1.is_valid()) {
        // grad_b = -gy
        Step neg;
        neg.op = OpType::Mul;
        TensorMetadata meta = get_meta(make_arg(gy_slot));
        neg.args.push_back(make_arg(gy_slot));
        Tensor neg_ones = Tensor::ones(Shape(meta.shape), 
            TensorOptions().with_dtype(meta.dtype).with_device(meta.device == 1 ? Device::CUDA : Device::CPU)) * -1.0f;
        neg.args.push_back(ArgLit{neg_ones});
        neg.out_slot = plan_.num_slots++;
        neg.out_meta = meta;
        int out_slot = neg.out_slot;
        plan_.steps.push_back(std::move(neg));

        accumulate_grad(edge1.function.get(), out_slot);
    }
}

void BackwardEmitter::emitMulBackward(OwnTensor::Node* node, int gy_slot) {
    auto* mulNode = static_cast<autograd::MulBackward*>(node);
    int a_slot = get_tensor_slot(mulNode->saved_a());
    int b_slot = get_tensor_slot(mulNode->saved_b());

    // grad_a = gy * b
    if (a_slot != -999999 && node->next_edge(0).is_valid()) {
        Step st;
        st.op = OpType::Mul;
        st.args.push_back(make_arg(gy_slot));
        st.args.push_back(make_arg(b_slot));
        st.out_slot = plan_.num_slots++;
        st.out_meta = get_meta(make_arg(gy_slot)); // Assume shape of gy
        int out_slot = st.out_slot;
        plan_.steps.push_back(std::move(st));
        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }

    // grad_b = gy * a
    if (b_slot != -999999 && node->next_edge(1).is_valid()) {
        Step st;
        st.op = OpType::Mul;
        st.args.push_back(make_arg(gy_slot));
        st.args.push_back(make_arg(a_slot));
        st.out_slot = plan_.num_slots++;
        st.out_meta = get_meta(make_arg(gy_slot)); // Assume shape of gy
        int out_slot = st.out_slot;
        plan_.steps.push_back(std::move(st));
        accumulate_grad(node->next_edge(1).function.get(), out_slot);
    }
}

void BackwardEmitter::emitMatmulBackward(OwnTensor::Node* node, int gy_slot) {
    auto* matmulNode = static_cast<autograd::MatmulBackward*>(node);
    int a_slot = get_tensor_slot(matmulNode->saved_a());
    int b_slot = get_tensor_slot(matmulNode->saved_b());

    // grad_a = gy @ b.T
    if (a_slot != -999999 && node->next_edge(0).is_valid()) {
        Step trans;
        trans.op = OpType::Transpose; 
        trans.args.push_back(make_arg(b_slot));
        trans.out_slot = plan_.num_slots++;
        
        TensorMetadata meta = get_meta(trans.args[0]);
        trans.out_meta = meta;
        if (trans.out_meta.shape.size() >= 2) {
            std::swap(trans.out_meta.shape[trans.out_meta.shape.size()-1], 
                      trans.out_meta.shape[trans.out_meta.shape.size()-2]);
        }
        int trans_slot = trans.out_slot;
        plan_.steps.push_back(std::move(trans));

        Step st;
        st.op = OpType::Matmul;
        st.args.push_back(make_arg(gy_slot));
        st.args.push_back(ArgSlot{trans_slot});
        st.out_slot = plan_.num_slots++;
        st.out_meta = get_meta(make_arg(a_slot)); // grad_a has shape of a
        int out_slot = st.out_slot;
        plan_.steps.push_back(std::move(st));
        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }

    // grad_b = a.T @ gy
    if (b_slot != -999999 && node->next_edge(1).is_valid()) {
        Step trans;
        trans.op = OpType::Transpose;
        trans.args.push_back(make_arg(a_slot));
        trans.out_slot = plan_.num_slots++;
        
        TensorMetadata meta = get_meta(trans.args[0]);
        trans.out_meta = meta;
        if (trans.out_meta.shape.size() >= 2) {
            std::swap(trans.out_meta.shape[trans.out_meta.shape.size()-1], 
                      trans.out_meta.shape[trans.out_meta.shape.size()-2]);
        }
        int trans_slot = trans.out_slot;
        plan_.steps.push_back(std::move(trans));

        Step st;
        st.op = OpType::Matmul;
        st.args.push_back(ArgSlot{trans_slot});
        st.args.push_back(make_arg(gy_slot));
        st.out_slot = plan_.num_slots++;
        st.out_meta = get_meta(make_arg(b_slot)); // grad_b has shape of b
        int out_slot = st.out_slot;
        plan_.steps.push_back(std::move(st));
        accumulate_grad(node->next_edge(1).function.get(), out_slot);
    }
}

void BackwardEmitter::emitReluBackward(OwnTensor::Node* node, int gy_slot) {
    auto* reluNode = static_cast<autograd::ReluBackward*>(node);
    int x_slot = get_tensor_slot(reluNode->saved_input());

    if (x_slot != -999999 && node->next_edge(0).is_valid()) {
        // grad_x = gy * min(relu(x * 1e6), 1.0)
        
        // Step 1: scale_x = x * 1e6
        Step scale;
        scale.op = OpType::Mul;
        scale.args.push_back(make_arg(x_slot));
        scale.args.push_back(ArgLit{Tensor::full(reluNode->saved_input().shape(), reluNode->saved_input().opts(), 1e6f)});
        int scale_slot = plan_.num_slots++;
        scale.out_slot = scale_slot;
        scale.out_meta = get_meta(make_arg(x_slot));
        plan_.steps.push_back(std::move(scale));

        // Step 2: mask = relu(scale_x)
        Step relu_mask;
        relu_mask.op = OpType::Relu;
        relu_mask.args.push_back(ArgSlot{scale_slot});
        int mask_slot = plan_.num_slots++;
        relu_mask.out_slot = mask_slot;
        relu_mask.out_meta = get_meta(ArgSlot{scale_slot});
        plan_.steps.push_back(std::move(relu_mask));

        // Step 3: clipped_mask = min(mask, 1.0)
        Step min_op;
        min_op.op = OpType::Min;
        min_op.args.push_back(ArgSlot{mask_slot});
        min_op.args.push_back(ArgLit{Tensor::full(reluNode->saved_input().shape(), reluNode->saved_input().opts(), 1.0f)});
        int clipped_mask_slot = plan_.num_slots++;
        min_op.out_slot = clipped_mask_slot;
        min_op.out_meta = get_meta(ArgSlot{mask_slot});
        plan_.steps.push_back(std::move(min_op));

        // Step 4: grad_x = gy * clipped_mask
        Step mul;
        mul.op = OpType::Mul;
        mul.args.push_back(make_arg(gy_slot));
        mul.args.push_back(ArgSlot{clipped_mask_slot});
        mul.out_slot = plan_.num_slots++;
        mul.out_meta = get_meta(make_arg(gy_slot));
        int out_slot = mul.out_slot;
        plan_.steps.push_back(std::move(mul));

        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }
}

void BackwardEmitter::emitSigmoidBackward(OwnTensor::Node* node, int gy_slot) {
    auto* sigmoidNode = static_cast<autograd::SigmoidBackward*>(node);
    
    // For Sigmoid, the saved output is the forward output itself
    int y_slot = get_tensor_slot(sigmoidNode->saved_output());
    
    if (y_slot == -999999) {
        if (node->next_edge(0).is_valid()) {
            return;
        }
    }

    if (y_slot != -999999 && node->next_edge(0).is_valid()) {
        // grad_x = gy * y * (1 - y)
        
        Step one;
        one.op = OpType::Constant;
        TensorMetadata meta = get_meta(make_arg(y_slot));
        one.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), TensorOptions().with_dtype(meta.dtype).with_device(meta.device == 1 ? Device::CUDA : Device::CPU))});
        one.out_slot = plan_.num_slots++;
        one.out_meta = meta;
        int one_slot = one.out_slot;
        plan_.steps.push_back(std::move(one));

        Step sub;
        sub.op = OpType::Sub;
        sub.args.push_back(ArgSlot{one_slot});
        sub.args.push_back(make_arg(y_slot));
        sub.out_slot = plan_.num_slots++;
        sub.out_meta = meta;
        int sub_slot = sub.out_slot;
        plan_.steps.push_back(std::move(sub));

        Step mul1;
        mul1.op = OpType::Mul;
        mul1.args.push_back(make_arg(y_slot));
        mul1.args.push_back(ArgSlot{sub_slot});
        mul1.out_slot = plan_.num_slots++;
        mul1.out_meta = meta;
        int mul1_slot = mul1.out_slot;
        plan_.steps.push_back(std::move(mul1));

        Step mul2;
        mul2.op = OpType::Mul;
        mul2.args.push_back(make_arg(gy_slot));
        mul2.args.push_back(ArgSlot{mul1_slot});
        mul2.out_slot = plan_.num_slots++;
        mul2.out_meta = get_meta(make_arg(gy_slot));
        int out_slot = mul2.out_slot;
        plan_.steps.push_back(std::move(mul2));

        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }
}

void BackwardEmitter::emitTanhBackward(OwnTensor::Node* node, int gy_slot) {
    auto* tanhNode = static_cast<autograd::TanhBackward*>(node);
    int x_slot = get_tensor_slot(tanhNode->saved_input());

    if (x_slot != -999999 && node->next_edge(0).is_valid()) {
        // grad_x = gy * (1 - tanh(x)^2)
        TensorMetadata meta = get_meta(make_arg(x_slot));

        Step tanh;
        tanh.op = OpType::Tanh;
        tanh.args.push_back(make_arg(x_slot));
        tanh.out_slot = plan_.num_slots++;
        tanh.out_meta = meta;
        int tanh_slot = tanh.out_slot;
        plan_.steps.push_back(std::move(tanh));

        Step sq;
        sq.op = OpType::Mul;
        sq.args.push_back(ArgSlot{tanh_slot});
        sq.args.push_back(ArgSlot{tanh_slot});
        sq.out_slot = plan_.num_slots++;
        sq.out_meta = meta;
        int sq_slot = sq.out_slot;
        plan_.steps.push_back(std::move(sq));

        Step one;
        one.op = OpType::Constant;
        one.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), TensorOptions().with_dtype(meta.dtype).with_device(meta.device == 1 ? Device::CUDA : Device::CPU))});
        one.out_slot = plan_.num_slots++;
        one.out_meta = meta;
        int one_slot = one.out_slot;
        plan_.steps.push_back(std::move(one));

        Step sub;
        sub.op = OpType::Sub;
        sub.args.push_back(ArgSlot{one_slot});
        sub.args.push_back(ArgSlot{sq_slot});
        sub.out_slot = plan_.num_slots++;
        sub.out_meta = meta;
        int sub_slot = sub.out_slot;
        plan_.steps.push_back(std::move(sub));

        Step mul;
        mul.op = OpType::Mul;
        mul.args.push_back(make_arg(gy_slot));
        mul.args.push_back(ArgSlot{sub_slot});
        mul.out_slot = plan_.num_slots++;
        mul.out_meta = meta;
        int out_slot = mul.out_slot;
        plan_.steps.push_back(std::move(mul));

        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }
}

void BackwardEmitter::emitDivBackward(OwnTensor::Node* node, int gy_slot) {
    auto* divNode = static_cast<autograd::DivBackward*>(node);
    int a_slot = get_tensor_slot(divNode->saved_a());
    int b_slot = get_tensor_slot(divNode->saved_b());

    // grad_a = gy / b
    if (a_slot != -999999 && node->next_edge(0).is_valid()) {
        Step st;
        st.op = OpType::Div;
        st.args.push_back(make_arg(gy_slot));
        st.args.push_back(make_arg(b_slot));
        st.out_slot = plan_.num_slots++;
        st.out_meta = get_meta(make_arg(gy_slot));
        int out_slot = st.out_slot;
        plan_.steps.push_back(std::move(st));
        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }

    // grad_b = -gy * a / (b^2)
    if (b_slot != -999999 && node->next_edge(1).is_valid()) {
        TensorMetadata meta_b = get_meta(make_arg(b_slot));
        TensorMetadata meta_gy = get_meta(make_arg(gy_slot));

        // b^2
        Step b_sq;
        b_sq.op = OpType::Mul;
        b_sq.args.push_back(make_arg(b_slot));
        b_sq.args.push_back(make_arg(b_slot));
        b_sq.out_slot = plan_.num_slots++;
        b_sq.out_meta = meta_b;
        int b_sq_slot = b_sq.out_slot;
        plan_.steps.push_back(std::move(b_sq));

        // gy * a
        Step gy_a;
        gy_a.op = OpType::Mul;
        gy_a.args.push_back(make_arg(gy_slot));
        gy_a.args.push_back(make_arg(a_slot));
        gy_a.out_slot = plan_.num_slots++;
        gy_a.out_meta = meta_gy;
        int gy_a_slot = gy_a.out_slot;
        plan_.steps.push_back(std::move(gy_a));

        // (gy * a) / (b^2)
        Step div;
        div.op = OpType::Div;
        div.args.push_back(ArgSlot{gy_a_slot});
        div.args.push_back(ArgSlot{b_sq_slot});
        div.out_slot = plan_.num_slots++;
        div.out_meta = meta_gy;
        int div_slot = div.out_slot;
        plan_.steps.push_back(std::move(div));

        // -1 * ((gy * a) / (b^2))
        Step neg;
        neg.op = OpType::Mul;
        neg.args.push_back(ArgSlot{div_slot});
        Tensor neg_ones = Tensor::ones(Shape(meta_gy.shape), 
            TensorOptions().with_dtype(meta_gy.dtype).with_device(meta_gy.device == 1 ? Device::CUDA : Device::CPU)) * -1.0f;
        neg.args.push_back(ArgLit{neg_ones});
        neg.out_slot = plan_.num_slots++;
        neg.out_meta = meta_gy;
        int out_slot = neg.out_slot;
        plan_.steps.push_back(std::move(neg));

        accumulate_grad(node->next_edge(1).function.get(), out_slot);
    }
}

void BackwardEmitter::emitMSELossBackward(OwnTensor::Node* node, int gy_slot) {
    auto* mseNode = static_cast<autograd::MSELossBackward*>(node);
    int pred_slot = get_tensor_slot(mseNode->saved_pred());
    int target_slot = get_tensor_slot(mseNode->saved_target());

    if (pred_slot != -999999 && target_slot != -999999 && node->next_edge(0).is_valid()) {
        // grad_pred = 2 * (pred - target) / numel * gy
        
        Step sub;
        sub.op = OpType::Sub;
        sub.args.push_back(make_arg(pred_slot));
        sub.args.push_back(make_arg(target_slot));
        int sub_slot = plan_.num_slots++;
        sub.out_slot = sub_slot;
        TensorMetadata meta = get_meta(make_arg(pred_slot));
        sub.out_meta = meta;
        plan_.steps.push_back(std::move(sub));

        Step scale;
        scale.op = OpType::Constant;
        float scale_val = 2.0f / static_cast<float>(mseNode->numel());
        Tensor scale_tensor = Tensor::ones(Shape(meta.shape), 
            TensorOptions().with_dtype(meta.dtype).with_device(meta.device == 1 ? Device::CUDA : Device::CPU)) * scale_val;
        scale.args.push_back(ArgLit{scale_tensor});
        int scale_slot = plan_.num_slots++;
        scale.out_slot = scale_slot;
        scale.out_meta = meta;
        plan_.steps.push_back(std::move(scale));

        Step mul1;
        mul1.op = OpType::Mul;
        mul1.args.push_back(ArgSlot{sub_slot});
        mul1.args.push_back(ArgSlot{scale_slot});
        mul1.out_slot = plan_.num_slots++;
        mul1.out_meta = meta;
        int mul1_slot = mul1.out_slot;
        plan_.steps.push_back(std::move(mul1));

        Step mul2;
        mul2.op = OpType::Mul;
        mul2.args.push_back(ArgSlot{mul1_slot});
        mul2.args.push_back(make_arg(gy_slot));
        mul2.out_slot = plan_.num_slots++;
        mul2.out_meta = meta;
        int out_slot = mul2.out_slot;
        plan_.steps.push_back(std::move(mul2));

        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }
}

void BackwardEmitter::emitGELUBackward(OwnTensor::Node* node, int gy_slot) {
    auto* geluNode = static_cast<autograd::GeLUBackward*>(node);
    int x_slot = get_tensor_slot(geluNode->saved_input());

    if (x_slot != -999999 && node->next_edge(0).is_valid()) {
        TensorMetadata meta = get_meta(make_arg(x_slot));
        Device device = meta.device == 1 ? Device::CUDA : Device::CPU;
        TensorOptions options = TensorOptions().with_dtype(meta.dtype).with_device(device);

        // Constants
        const float sqrt_2_over_pi = 0.79788456f;
        const float c = 0.044715f;
        const float three_c = 0.134145f;

        // x^2
        Step x2;
        x2.op = OpType::Mul;
        x2.args.push_back(make_arg(x_slot));
        x2.args.push_back(make_arg(x_slot));
        x2.out_slot = plan_.num_slots++;
        x2.out_meta = meta;
        int x2_slot = x2.out_slot;
        plan_.steps.push_back(std::move(x2));

        // x^3
        Step x3;
        x3.op = OpType::Mul;
        x3.args.push_back(ArgSlot{x2_slot});
        x3.args.push_back(make_arg(x_slot));
        x3.out_slot = plan_.num_slots++;
        x3.out_meta = meta;
        int x3_slot = x3.out_slot;
        plan_.steps.push_back(std::move(x3));

        // u = sqrt(2/pi) * (x + c * x^3)
        Step c_x3;
        c_x3.op = OpType::Mul;
        c_x3.args.push_back(ArgSlot{x3_slot});
        c_x3.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), options) * c});
        c_x3.out_slot = plan_.num_slots++;
        c_x3.out_meta = meta;
        int c_x3_slot = c_x3.out_slot;
        plan_.steps.push_back(std::move(c_x3));

        Step x_plus_c_x3;
        x_plus_c_x3.op = OpType::Add;
        x_plus_c_x3.args.push_back(make_arg(x_slot));
        x_plus_c_x3.args.push_back(ArgSlot{c_x3_slot});
        x_plus_c_x3.out_slot = plan_.num_slots++;
        x_plus_c_x3.out_meta = meta;
        int x_plus_c_x3_slot = x_plus_c_x3.out_slot;
        plan_.steps.push_back(std::move(x_plus_c_x3));

        Step u;
        u.op = OpType::Mul;
        u.args.push_back(ArgSlot{x_plus_c_x3_slot});
        u.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), options) * sqrt_2_over_pi});
        u.out_slot = plan_.num_slots++;
        u.out_meta = meta;
        int u_slot = u.out_slot;
        plan_.steps.push_back(std::move(u));

        // tanh(u)
        Step tanh_u;
        tanh_u.op = OpType::Tanh;
        tanh_u.args.push_back(ArgSlot{u_slot});
        tanh_u.out_slot = plan_.num_slots++;
        tanh_u.out_meta = meta;
        int tanh_u_slot = tanh_u.out_slot;
        plan_.steps.push_back(std::move(tanh_u));

        // term1 = 0.5 * (1 + tanh(u))
        Step one;
        one.op = OpType::Constant;
        one.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), options)});
        one.out_slot = plan_.num_slots++;
        one.out_meta = meta;
        int one_slot = one.out_slot;
        plan_.steps.push_back(std::move(one));

        Step one_plus_tanh;
        one_plus_tanh.op = OpType::Add;
        one_plus_tanh.args.push_back(ArgSlot{one_slot});
        one_plus_tanh.args.push_back(ArgSlot{tanh_u_slot});
        one_plus_tanh.out_slot = plan_.num_slots++;
        one_plus_tanh.out_meta = meta;
        int one_plus_tanh_slot = one_plus_tanh.out_slot;
        plan_.steps.push_back(std::move(one_plus_tanh));

        Step term1;
        term1.op = OpType::Mul;
        term1.args.push_back(ArgSlot{one_plus_tanh_slot});
        term1.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), options) * 0.5f});
        term1.out_slot = plan_.num_slots++;
        term1.out_meta = meta;
        int term1_slot = term1.out_slot;
        plan_.steps.push_back(std::move(term1));

        // term2 = 0.5 * x * sech^2(u) * du/dx
        // sech^2(u) = 1 - tanh^2(u)
        Step tanh2;
        tanh2.op = OpType::Mul;
        tanh2.args.push_back(ArgSlot{tanh_u_slot});
        tanh2.args.push_back(ArgSlot{tanh_u_slot});
        tanh2.out_slot = plan_.num_slots++;
        tanh2.out_meta = meta;
        int tanh2_slot = tanh2.out_slot;
        plan_.steps.push_back(std::move(tanh2));

        Step sech2;
        sech2.op = OpType::Sub;
        sech2.args.push_back(ArgSlot{one_slot});
        sech2.args.push_back(ArgSlot{tanh2_slot});
        sech2.out_slot = plan_.num_slots++;
        sech2.out_meta = meta;
        int sech2_slot = sech2.out_slot;
        plan_.steps.push_back(std::move(sech2));

        // du/dx = sqrt(2/pi) * (1 + 3*c*x^2)
        Step three_c_x2;
        three_c_x2.op = OpType::Mul;
        three_c_x2.args.push_back(ArgSlot{x2_slot});
        three_c_x2.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), options) * three_c});
        three_c_x2.out_slot = plan_.num_slots++;
        three_c_x2.out_meta = meta;
        int three_c_x2_slot = three_c_x2.out_slot;
        plan_.steps.push_back(std::move(three_c_x2));

        Step one_plus_three_c_x2;
        one_plus_three_c_x2.op = OpType::Add;
        one_plus_three_c_x2.args.push_back(ArgSlot{one_slot});
        one_plus_three_c_x2.args.push_back(ArgSlot{three_c_x2_slot});
        one_plus_three_c_x2.out_slot = plan_.num_slots++;
        one_plus_three_c_x2.out_meta = meta;
        int one_plus_three_c_x2_slot = one_plus_three_c_x2.out_slot;
        plan_.steps.push_back(std::move(one_plus_three_c_x2));

        Step du_dx;
        du_dx.op = OpType::Mul;
        du_dx.args.push_back(ArgSlot{one_plus_three_c_x2_slot});
        du_dx.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), options) * sqrt_2_over_pi});
        du_dx.out_slot = plan_.num_slots++;
        du_dx.out_meta = meta;
        int du_dx_slot = du_dx.out_slot;
        plan_.steps.push_back(std::move(du_dx));

        Step term2_part1;
        term2_part1.op = OpType::Mul;
        term2_part1.args.push_back(make_arg(x_slot));
        term2_part1.args.push_back(ArgSlot{sech2_slot});
        term2_part1.out_slot = plan_.num_slots++;
        term2_part1.out_meta = meta;
        int term2_part1_slot = term2_part1.out_slot;
        plan_.steps.push_back(std::move(term2_part1));

        Step term2_part2;
        term2_part2.op = OpType::Mul;
        term2_part2.args.push_back(ArgSlot{term2_part1_slot});
        term2_part2.args.push_back(ArgSlot{du_dx_slot});
        term2_part2.out_slot = plan_.num_slots++;
        term2_part2.out_meta = meta;
        int term2_part2_slot = term2_part2.out_slot;
        plan_.steps.push_back(std::move(term2_part2));

        Step term2;
        term2.op = OpType::Mul;
        term2.args.push_back(ArgSlot{term2_part2_slot});
        term2.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), options) * 0.5f});
        term2.out_slot = plan_.num_slots++;
        term2.out_meta = meta;
        int term2_slot = term2.out_slot;
        plan_.steps.push_back(std::move(term2));

        // GELU'(x) = term1 + term2
        Step gelu_prime;
        gelu_prime.op = OpType::Add;
        gelu_prime.args.push_back(ArgSlot{term1_slot});
        gelu_prime.args.push_back(ArgSlot{term2_slot});
        gelu_prime.out_slot = plan_.num_slots++;
        gelu_prime.out_meta = meta;
        int gelu_prime_slot = gelu_prime.out_slot;
        plan_.steps.push_back(std::move(gelu_prime));

        // grad_x = gy * GELU'(x)
        Step grad_x;
        grad_x.op = OpType::Mul;
        grad_x.args.push_back(make_arg(gy_slot));
        grad_x.args.push_back(ArgSlot{gelu_prime_slot});
        grad_x.out_slot = plan_.num_slots++;
        grad_x.out_meta = get_meta(make_arg(gy_slot));
        int out_slot = grad_x.out_slot;
        plan_.steps.push_back(std::move(grad_x));

        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }
}

void BackwardEmitter::emitSoftmaxBackward(OwnTensor::Node* node, int gy_slot) {
    auto* softmaxNode = static_cast<autograd::SoftmaxBackward*>(node);
    int y_slot = get_tensor_slot(softmaxNode->saved_output());

    if (y_slot != -999999 && node->next_edge(0).is_valid()) {
        // grad_x = y * (gy - sum(gy * y, dim=dim))
        TensorMetadata meta = get_meta(make_arg(y_slot));
        
        Step mul1;
        mul1.op = OpType::Mul;
        mul1.args.push_back(make_arg(gy_slot));
        mul1.args.push_back(make_arg(y_slot));
        mul1.out_slot = plan_.num_slots++;
        mul1.out_meta = meta;
        int mul1_slot = mul1.out_slot;
        plan_.steps.push_back(std::move(mul1));

        Step sum1;
        sum1.op = OpType::Sum;
        sum1.args.push_back(ArgSlot{mul1_slot});
        sum1.out_slot = plan_.num_slots++;
        // Reduction shape: keepdims=true, so same rank, but dim=1
        TensorMetadata sum_meta = meta;
        if (softmaxNode->dim() >= 0 && softmaxNode->dim() < (int64_t)sum_meta.shape.size()) {
            sum_meta.shape[softmaxNode->dim()] = 1;
            sum1.axes = {softmaxNode->dim()};
        } else if (softmaxNode->dim() == -1 && !sum_meta.shape.empty()) {
            sum_meta.shape.back() = 1;
            sum1.axes = {(int64_t)sum_meta.shape.size() - 1};
        }
        sum1.out_meta = sum_meta;
        int sum1_slot = sum1.out_slot;
        plan_.steps.push_back(std::move(sum1));

        Step sub1;
        sub1.op = OpType::Sub;
        sub1.args.push_back(make_arg(gy_slot));
        sub1.args.push_back(ArgSlot{sum1_slot});
        sub1.out_slot = plan_.num_slots++;
        sub1.out_meta = meta;
        int sub1_slot = sub1.out_slot;
        plan_.steps.push_back(std::move(sub1));

        Step mul2;
        mul2.op = OpType::Mul;
        mul2.args.push_back(make_arg(y_slot));
        mul2.args.push_back(ArgSlot{sub1_slot});
        mul2.out_slot = plan_.num_slots++;
        mul2.out_meta = meta;
        int mul2_slot = mul2.out_slot;
        plan_.steps.push_back(std::move(mul2));

        accumulate_grad(node->next_edge(0).function.get(), mul2_slot);
    }
}

void BackwardEmitter::emitMAELossBackward(OwnTensor::Node* node, int gy_slot) {
    auto* maeNode = static_cast<autograd::MAELossBackward*>(node);
    int pred_slot = get_tensor_slot(maeNode->saved_pred());
    int target_slot = get_tensor_slot(maeNode->saved_target());

    if (pred_slot != -999999 && target_slot != -999999 && node->next_edge(0).is_valid()) {
        // grad_pred = sign(pred - target) / numel * gy
        
        Step sub;
        sub.op = OpType::Sub;
        sub.args.push_back(make_arg(pred_slot));
        sub.args.push_back(make_arg(target_slot));
        sub.out_slot = plan_.num_slots++;
        sub.out_meta = get_meta(make_arg(pred_slot));
        int sub_slot = sub.out_slot;
        plan_.steps.push_back(std::move(sub));

        Step sign;
        sign.op = OpType::Sign;
        sign.args.push_back(ArgSlot{sub_slot});
        sign.out_slot = plan_.num_slots++;
        sign.out_meta = get_meta(ArgSlot{sub_slot});
        int sign_slot = sign.out_slot;
        plan_.steps.push_back(std::move(sign));

        Step scale;
        scale.op = OpType::Constant;
        float scale_val = 1.0f / static_cast<float>(maeNode->numel());
        TensorMetadata meta = get_meta(ArgSlot{sub_slot});
        Tensor scale_tensor = Tensor::ones(Shape(meta.shape), 
            TensorOptions().with_dtype(meta.dtype).with_device(meta.device == 1 ? Device::CUDA : Device::CPU)) * scale_val;
        scale.args.push_back(ArgLit{scale_tensor});
        scale.out_slot = plan_.num_slots++;
        scale.out_meta = meta;
        int scale_slot = scale.out_slot;
        plan_.steps.push_back(std::move(scale));

        Step mul1;
        mul1.op = OpType::Mul;
        mul1.args.push_back(ArgSlot{sign_slot});
        mul1.args.push_back(ArgSlot{scale_slot});
        mul1.out_slot = plan_.num_slots++;
        mul1.out_meta = meta;
        int mul1_slot = mul1.out_slot;
        plan_.steps.push_back(std::move(mul1));

        Step mul2;
        mul2.op = OpType::Mul;
        mul2.args.push_back(ArgSlot{mul1_slot});
        mul2.args.push_back(make_arg(gy_slot));
        mul2.out_slot = plan_.num_slots++;
        mul2.out_meta = meta;
        int out_slot = mul2.out_slot;
        plan_.steps.push_back(std::move(mul2));

        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }
}

void BackwardEmitter::emitBCELossBackward(OwnTensor::Node* node, int gy_slot) {
    auto* bceNode = static_cast<autograd::BCELossBackward*>(node);
    int pred_slot = get_tensor_slot(bceNode->saved_pred());
    int target_slot = get_tensor_slot(bceNode->saved_target());

    if (pred_slot != -999999 && target_slot != -999999 && node->next_edge(0).is_valid()) {
        // grad_pred = (-target/pred + (1-target)/(1-pred)) / numel * gy
        TensorMetadata meta = get_meta(make_arg(pred_slot));
        
        // -target / pred
        Step div1;
        div1.op = OpType::Div;
        div1.args.push_back(make_arg(target_slot));
        div1.args.push_back(make_arg(pred_slot));
        div1.out_slot = plan_.num_slots++;
        div1.out_meta = meta;
        int div1_slot = div1.out_slot;
        plan_.steps.push_back(std::move(div1));

        Step neg1;
        neg1.op = OpType::Mul;
        neg1.args.push_back(ArgSlot{div1_slot});
        neg1.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), 
            TensorOptions().with_dtype(meta.dtype).with_device(meta.device == 1 ? Device::CUDA : Device::CPU)) * -1.0f});
        neg1.out_slot = plan_.num_slots++;
        neg1.out_meta = meta;
        int neg1_slot = neg1.out_slot;
        plan_.steps.push_back(std::move(neg1));

        // (1 - target) / (1 - pred)
        Step one;
        one.op = OpType::Constant;
        one.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), 
            TensorOptions().with_dtype(meta.dtype).with_device(meta.device == 1 ? Device::CUDA : Device::CPU))});
        one.out_slot = plan_.num_slots++;
        one.out_meta = meta;
        int one_slot = one.out_slot;
        plan_.steps.push_back(std::move(one));

        Step sub1;
        sub1.op = OpType::Sub;
        sub1.args.push_back(ArgSlot{one_slot});
        sub1.args.push_back(make_arg(target_slot));
        sub1.out_slot = plan_.num_slots++;
        sub1.out_meta = meta;
        int sub1_slot = sub1.out_slot;
        plan_.steps.push_back(std::move(sub1));

        Step sub2;
        sub2.op = OpType::Sub;
        sub2.args.push_back(ArgSlot{one_slot});
        sub2.args.push_back(make_arg(pred_slot));
        sub2.out_slot = plan_.num_slots++;
        sub2.out_meta = meta;
        int sub2_slot = sub2.out_slot;
        plan_.steps.push_back(std::move(sub2));

        Step div2;
        div2.op = OpType::Div;
        div2.args.push_back(ArgSlot{sub1_slot});
        div2.args.push_back(ArgSlot{sub2_slot});
        div2.out_slot = plan_.num_slots++;
        div2.out_meta = meta;
        int div2_slot = div2.out_slot;
        plan_.steps.push_back(std::move(div2));

        // Sum terms
        Step add;
        add.op = OpType::Add;
        add.args.push_back(ArgSlot{neg1_slot});
        add.args.push_back(ArgSlot{div2_slot});
        add.out_slot = plan_.num_slots++;
        add.out_meta = meta;
        int add_slot = add.out_slot;
        plan_.steps.push_back(std::move(add));

        // Scale by 1/numel and gy
        Step scale;
        scale.op = OpType::Constant;
        float scale_val = 1.0f / static_cast<float>(bceNode->numel());
        scale.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), 
            TensorOptions().with_dtype(meta.dtype).with_device(meta.device == 1 ? Device::CUDA : Device::CPU)) * scale_val});
        scale.out_slot = plan_.num_slots++;
        scale.out_meta = meta;
        int scale_slot = scale.out_slot;
        plan_.steps.push_back(std::move(scale));

        Step mul1;
        mul1.op = OpType::Mul;
        mul1.args.push_back(ArgSlot{add_slot});
        mul1.args.push_back(ArgSlot{scale_slot});
        mul1.out_slot = plan_.num_slots++;
        mul1.out_meta = meta;
        int mul1_slot = mul1.out_slot;
        plan_.steps.push_back(std::move(mul1));

        Step mul2;
        mul2.op = OpType::Mul;
        mul2.args.push_back(ArgSlot{mul1_slot});
        mul2.args.push_back(make_arg(gy_slot));
        mul2.out_slot = plan_.num_slots++;
        mul2.out_meta = meta;
        int out_slot = mul2.out_slot;
        plan_.steps.push_back(std::move(mul2));

        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }
}

void BackwardEmitter::emitCCELossBackward(OwnTensor::Node* node, int gy_slot) {
    auto* cceNode = static_cast<autograd::CCELossBackward*>(node);
    int pred_slot = get_tensor_slot(cceNode->saved_pred());
    int target_slot = get_tensor_slot(cceNode->saved_target());

    if (pred_slot != -999999 && target_slot != -999999 && node->next_edge(0).is_valid()) {
        // grad_pred = -target / pred / numel * gy
        TensorMetadata meta = get_meta(make_arg(pred_slot));

        Step div_step;
        div_step.op = OpType::Div;
        div_step.args.push_back(make_arg(target_slot));
        div_step.args.push_back(make_arg(pred_slot));
        div_step.out_slot = plan_.num_slots++;
        div_step.out_meta = meta;
        int div_slot = div_step.out_slot;
        plan_.steps.push_back(std::move(div_step));

        Step neg;
        neg.op = OpType::Mul;
        neg.args.push_back(ArgSlot{div_slot});
        neg.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), 
            TensorOptions().with_dtype(meta.dtype).with_device(meta.device == 1 ? Device::CUDA : Device::CPU)) * -1.0f});
        neg.out_slot = plan_.num_slots++;
        neg.out_meta = meta;
        int neg_slot = neg.out_slot;
        plan_.steps.push_back(std::move(neg));

        Step scale;
        scale.op = OpType::Constant;
        float scale_val = 1.0f / static_cast<float>(cceNode->numel());
        scale.args.push_back(ArgLit{Tensor::ones(Shape(meta.shape), 
            TensorOptions().with_dtype(meta.dtype).with_device(meta.device == 1 ? Device::CUDA : Device::CPU)) * scale_val});
        scale.out_slot = plan_.num_slots++;
        scale.out_meta = meta;
        int scale_slot = scale.out_slot;
        plan_.steps.push_back(std::move(scale));

        Step mul1;
        mul1.op = OpType::Mul;
        mul1.args.push_back(ArgSlot{neg_slot});
        mul1.args.push_back(ArgSlot{scale_slot});
        mul1.out_slot = plan_.num_slots++;
        mul1.out_meta = meta;
        int mul1_slot = mul1.out_slot;
        plan_.steps.push_back(std::move(mul1));

        Step mul2;
        mul2.op = OpType::Mul;
        mul2.args.push_back(ArgSlot{mul1_slot});
        mul2.args.push_back(make_arg(gy_slot));
        mul2.out_slot = plan_.num_slots++;
        mul2.out_meta = meta;
        int out_slot = mul2.out_slot;
        plan_.steps.push_back(std::move(mul2));

        accumulate_grad(node->next_edge(0).function.get(), out_slot);
    }
}

void BackwardEmitter::emitSparseCrossEntropyLossBackward(OwnTensor::Node* node, int gy_slot) {
    auto* sceNode = static_cast<autograd::SparseCrossEntropyLossBackward*>(node);
    int logits_slot = get_tensor_slot(sceNode->saved_logits());
    int targets_slot = get_tensor_slot(sceNode->saved_targets());

    if (logits_slot != -999999 && targets_slot != -999999 && node->next_edge(0).is_valid()) {
        TensorMetadata logits_meta = get_meta(make_arg(logits_slot));
        Device device = logits_meta.device == 1 ? Device::CUDA : Device::CPU;
        TensorOptions options = TensorOptions().with_dtype(logits_meta.dtype).with_device(device);

        // 1. prob = Softmax(logits, dim=1)
        Step softmax;
        softmax.op = OpType::Softmax;
        softmax.args.push_back(make_arg(logits_slot));
        softmax.dim = 1;
        softmax.out_slot = plan_.num_slots++;
        softmax.out_meta = logits_meta;
        int prob_slot = softmax.out_slot;
        plan_.steps.push_back(std::move(softmax));

        // 2. neg_ones = -1.0 (shape of targets)
        TensorMetadata targets_meta = get_meta(make_arg(targets_slot));
        Step neg_ones;
        neg_ones.op = OpType::Constant;
        neg_ones.args.push_back(ArgLit{Tensor::ones(Shape(targets_meta.shape), options) * -1.0f});
        neg_ones.out_slot = plan_.num_slots++;
        neg_ones.out_meta = targets_meta;
        int neg_ones_slot = neg_ones.out_slot;
        plan_.steps.push_back(std::move(neg_ones));

        // 3. grad = ScatterAdd(prob, targets, neg_ones, axis=1)
        Step scatter;
        scatter.op = OpType::ScatterAdd;
        scatter.args.push_back(ArgSlot{prob_slot});
        scatter.args.push_back(make_arg(targets_slot));
        scatter.args.push_back(ArgSlot{neg_ones_slot});
        scatter.axis = 1;
        scatter.out_slot = plan_.num_slots++;
        scatter.out_meta = logits_meta;
        int grad_slot = scatter.out_slot;
        plan_.steps.push_back(std::move(scatter));

        // 4. grad = grad / batch_size
        Step batch_size_const;
        batch_size_const.op = OpType::Constant;
        batch_size_const.args.push_back(ArgLit{Tensor::ones(Shape(logits_meta.shape), options) * (1.0f / (float)sceNode->batch_size())});
        batch_size_const.out_slot = plan_.num_slots++;
        batch_size_const.out_meta = logits_meta;
        int scale_slot = batch_size_const.out_slot;
        plan_.steps.push_back(std::move(batch_size_const));

        Step div_step;
        div_step.op = OpType::Mul; // We multiply by 1/batch_size
        div_step.args.push_back(ArgSlot{grad_slot});
        div_step.args.push_back(ArgSlot{scale_slot});
        div_step.out_slot = plan_.num_slots++;
        div_step.out_meta = logits_meta;
        int scaled_grad_slot = div_step.out_slot;
        plan_.steps.push_back(std::move(div_step));

        // 5. grad = grad * gy
        Step final_mul;
        final_mul.op = OpType::Mul;
        final_mul.args.push_back(ArgSlot{scaled_grad_slot});
        final_mul.args.push_back(make_arg(gy_slot));
        final_mul.out_slot = plan_.num_slots++;
        final_mul.out_meta = logits_meta;
        int final_slot = final_mul.out_slot;
        plan_.steps.push_back(std::move(final_mul));

        accumulate_grad(node->next_edge(0).function.get(), final_slot);
    }
}

} // namespace compiler
} // namespace OwnTensor
