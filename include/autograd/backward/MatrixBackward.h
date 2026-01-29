#pragma once

#include "autograd/Node.h"
#include "core/Tensor.h"

namespace OwnTensor {
namespace autograd {

/**
 * @brief Backward function for matrix multiplication: a @ b
 * 
 * Forward: out = a @ b
 * Backward: grad_a = grad_out @ b.T, grad_b = a.T @ grad_out
 */
class MatmulBackward : public Node {
private:
    Tensor saved_a_;
    Tensor saved_b_;
    
public:
    MatmulBackward(const Tensor& a, const Tensor& b);
    
    std::string name() const override { return "MatmulBackward"; }
    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override;

    const Tensor& saved_a() const { return saved_a_; }
    const Tensor& saved_b() const { return saved_b_; }
    
    void release_saved_variables() override {
        saved_a_ = Tensor();  // Release reference
        saved_b_ = Tensor();
    }
};

} // namespace autograd
} // namespace OwnTensor
