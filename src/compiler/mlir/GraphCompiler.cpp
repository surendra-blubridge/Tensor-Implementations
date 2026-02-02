#include "compiler/mlir/GraphCompiler.h"
#include "compiler/mlir/AOTRuntime.h"
#include "Compiler/API/NovaCompilerAPI.h"
#include "autograd/Node.h"
#include "autograd/backward/GradAccumulator.h"
#include "autograd/backward/LossBackward.h"
#include "autograd/backward/ActivationBackward.h"
#include "autograd/backward/MatrixBackward.h"
#include "autograd/backward/BinaryBackward.h"
#include "autograd/Variable.h"
#include "core/TensorImpl.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <stack>
#include <set>
#include <iostream>

namespace OwnTensor {
namespace compiler {

GraphCompiler::GraphCompiler() = default;
GraphCompiler::~GraphCompiler() = default;

Compiled::~Compiled() {
    // AOT context cleanup handled by shared_ptr
}

bool Compiled::compileToExecutable(const std::string& device) {
    if (!mlir_module) {
        std::cerr << "Error: No MLIR module to compile\n";
        return false;
    }
    
    if (mlir_source.empty()) {
        std::cerr << "Error: No MLIR source available\n";
        return false;
    }
    
    void* dl_handle = nullptr;
    void* func_ptr = compileAndLoad(mlir_source, &dl_handle, device, is_optimized);
    
    if (!func_ptr) {
        std::cerr << "Error: Compilation failed\n";
        return false;
    }
    
    compiled_func = func_ptr;
    target_device = device;
    
    storeAOTContext(func_ptr, dl_handle, plan, mlir_source, aot_context);
    is_compiled = true;
    
    return true;
}

bool Compiled::run(const std::vector<Tensor>& inputs,
                   const std::vector<Tensor>& params,
                   std::vector<Tensor>& outputs) {
    if (!compiled_func) {
        std::cerr << "Error: Function not compiled. Call compileToExecutable() first\n";
        return false;
    }

    if (!aot_context) {
        std::cerr << "Error: AOT context is null. Compilation likely failed.\n";
        return false;
    }
    
    // Ensure tensors are contiguous
    std::vector<Tensor> contiguous_inputs;
    std::vector<Tensor*> final_inputs;
    for (const auto& t : inputs) {
        if (!t.is_contiguous()) {
            contiguous_inputs.push_back(t.contiguous());
            final_inputs.push_back(&contiguous_inputs.back());
        } else {
            final_inputs.push_back(const_cast<Tensor*>(&t));
        }
    }
    
    std::vector<Tensor> contiguous_params;
    contiguous_params.reserve(params.size());
    std::vector<Tensor*> final_params;
    for (const auto& t : params) {
        if (!t.is_contiguous()) {
            contiguous_params.push_back(t.contiguous());
            final_params.push_back(&contiguous_params.back());
        } else {
            final_params.push_back(const_cast<Tensor*>(&t));
        }
    }
    
    std::vector<void*> exec_inputs;
    exec_inputs.reserve(final_inputs.size() + final_params.size());
    for (auto* t : final_inputs) exec_inputs.push_back(t);
    for (auto* t : final_params) exec_inputs.push_back(t);
    
    auto* result_tensors = static_cast<std::vector<Tensor>*>(
        ABIAdapter(exec_inputs.data(), aot_context.get())
    );
    
    if (!result_tensors) return false;
    
    for (auto& tensor : *result_tensors) {
        // Move scalar CUDA results to CPU
        if (tensor.is_cuda() && tensor.shape().dims.empty()) {
            outputs.push_back(tensor.to_cpu());
        } else {
            outputs.push_back(std::move(tensor));
        }
    }
    
    delete result_tensors;
    return true;
}

Compiled GraphCompiler::compile(const Tensor& output,
                               const std::vector<Tensor>& inputs,
                               const std::vector<Tensor>& params,
                               const CompileOptions& opts) {
    std::unordered_map<TensorImpl*, int> tensorToArg;
    auto [plan, sortedNodes] = captureGraph(output, inputs, params, tensorToArg);

    if (opts.include_backward) {
        BackwardEmitter backwardEmitter(plan);
        backwardEmitter.setTensorMapping(tensorToArg);
        
        // Initial gradient of 1.0 for the output
        Step grad_init;
        grad_init.op = OpType::Constant;
        
        // Ensure initial gradient is at least rank-2 to avoid rank mismatch during lowering
        Shape init_shape = output.shape();
        if (init_shape.dims.empty()) {
            init_shape = Shape{{1, 1}};
        } else if (init_shape.dims.size() == 1) {
            init_shape = Shape{{1, init_shape.dims[0]}};
        }

        grad_init.args.push_back(ArgLit{Tensor::ones(init_shape, output.opts())});
        grad_init.out_slot = plan.num_slots++;
        
        // Match meta to standardized shape
        grad_init.out_meta.shape = init_shape.dims;
        grad_init.out_meta.dtype = output.dtype();
        grad_init.out_meta.device = output.device().is_cuda() ? 1 : 0;
        
        int out_slot = grad_init.out_slot;
        plan.steps.push_back(std::move(grad_init));

        backwardEmitter.set_grad_slot(output.grad_fn().get(), out_slot);
        
        // Traverse in reverse topological order (Output -> Inputs)
        for (auto it = sortedNodes.rbegin(); it != sortedNodes.rend(); ++it) {
            // std::cout << "[DEBUG] Emitting backward for node: " << (*it)->name() << std::endl;
            backwardEmitter.emitBackward(*it);
        }

        // Add output gradient (dz/dz)
        plan.out_slots.push_back(out_slot);

        // Add gradients of parameters to outputs
        for (size_t i = 0; i < params.size(); ++i) {
            const auto& param = params[i];
            if (param.requires_grad()) {
                auto acc = impl::grad_accumulator(param);
                if (acc) {
                    int grad_slot = backwardEmitter.get_grad_slot(acc.get());
                    if (grad_slot != -1) {
                        plan.out_slots.push_back(grad_slot);
                    }
                }
            }
        }

        // Add gradients of inputs to outputs
        for (const auto& in : inputs) {
            if (in.requires_grad()) {
                auto acc = impl::grad_accumulator(in);
                if (acc) {
                    int grad_slot = backwardEmitter.get_grad_slot(acc.get());
                    if (grad_slot != -1) {
                        plan.out_slots.push_back(grad_slot);
                    }
                }
            }
        }
    }

    MLIREmitter emitter;
    auto [module, mlirStr] = emitter.emitModule(plan);

    Compiled c;
    c.mlir_source = mlirStr;
    c.mlir_module = std::move(module);
    c.context = emitter.getContext();
    c.plan = plan; // Store the plan for execution

    // Run optimization pipeline in-memory
    if (c.mlir_module) {
        try {
            mlir::nova::NovaCompilerAPI compiler;
            mlir::nova::CompilerOptions options;
            options.runFullPipeline = true;
            options.device = (opts.target_device == "cuda") ? "gpu" : "cpu";
            
            llvm::LLVMContext llvmContext;
            auto llvmModule = compiler.compileToLLVMModule(*c.mlir_module, llvmContext, options);
            
            if (llvmModule) {
                std::string llvmIR;
                llvm::raw_string_ostream os(llvmIR);
                llvmModule->print(os, nullptr);
                os.flush();
                
                // For now, we still store it in mlir_source but it's actually LLVM IR
                // We'll need to update compileToExecutable to handle this.
                c.mlir_source = llvmIR;
                c.is_optimized = true;
                c.is_optimized = true;
            } else {
                std::cerr << "Warning: NovaCompilerAPI pipeline failed\n";
            }
        } catch (const std::exception& e) {
            std::cerr << "Warning: NovaCompilerAPI integration failed: " << e.what() << "\n";
        }
    }
    
    // Optionally compile to executable
    if (opts.compile_to_executable) {
        if (!c.compileToExecutable(opts.target_device)) {
            std::cerr << "Warning: Executable compilation failed\n";
        }
    }
    
    return c;
}

std::pair<Plan, std::vector<OwnTensor::Node*>> GraphCompiler::captureGraph(const Tensor& output,
                                const std::vector<Tensor>& inputs,
                                const std::vector<Tensor>& params,
                                std::unordered_map<TensorImpl*, int>& tensorToArg) {
    Plan plan;
    
    // Map inputs
    for (size_t i = 0; i < inputs.size(); ++i) {
        TensorMetadata meta;
        meta.shape = inputs[i].shape().dims;
        meta.dtype = inputs[i].dtype();
        meta.device = inputs[i].device().is_cuda() ? 1 : 0;
        plan.in_meta.push_back(meta);
        TensorImpl* impl = inputs[i].unsafeGetTensorImpl();
        tensorToArg[impl] = -(int)(i + 1);
    }

    // Map params
    for (size_t i = 0; i < params.size(); ++i) {
        TensorMetadata meta;
        meta.shape = params[i].shape().dims;
        meta.dtype = params[i].dtype();
        meta.device = params[i].device().is_cuda() ? 1 : 0;
        plan.param_meta.push_back(meta);
        TensorImpl* impl = params[i].unsafeGetTensorImpl();
        tensorToArg[impl] = -(int)(inputs.size() + i + 1);
    }

    // Topological sort of backward nodes to reconstruct forward pass
    std::vector<OwnTensor::Node*> sortedNodes;
    std::set<OwnTensor::Node*> visited;
    std::stack<OwnTensor::Node*> stack;

    if (output.grad_fn()) {
        stack.push(output.grad_fn().get());
    }

    while (!stack.empty()) {
        OwnTensor::Node* node = stack.top();
        if (visited.count(node)) {
            stack.pop();
            continue;
        }

        bool allInputsVisited = true;
        for (const auto& edge : node->next_edges()) {
            if (edge.is_valid()) {
                OwnTensor::Node* next_node = edge.function.get();
                if (next_node->name() != "GradAccumulator" && !visited.count(next_node)) {
                    stack.push(next_node);
                    allInputsVisited = false;
                }
            }
        }

        if (allInputsVisited) {
            visited.insert(node);
            sortedNodes.push_back(node);
            stack.pop();
        }
    }

    // Map nodes to steps
    std::unordered_map<OwnTensor::Node*, int> nodeToSlot;

    for (OwnTensor::Node* node : sortedNodes) {
        Step step;
        std::string name = node->name();
        
        if (name == "AddBackward") step.op = OpType::Add;
        else if (name == "SubBackward") step.op = OpType::Sub;
        else if (name == "MulBackward") step.op = OpType::Mul;
        else if (name == "DivBackward") step.op = OpType::Div;
        else if (name == "MatmulBackward") step.op = OpType::Matmul;
        else if (name == "ReluBackward") step.op = OpType::Relu;
        else if (name == "SigmoidBackward") step.op = OpType::Sigmoid;
        else if (name == "TanhBackward") step.op = OpType::Tanh;
        else if (name == "MSELossBackward") step.op = OpType::MSELoss;
        else if (name == "GeLUBackward") step.op = OpType::Gelu;
        else if (name == "SoftmaxBackward") {
            step.op = OpType::Softmax;
            auto* smNode = static_cast<autograd::SoftmaxBackward*>(node);
            step.dim = smNode->dim();
        }
        else if (name == "MAELossBackward") step.op = OpType::MAELoss;
        else if (name == "BCELossBackward") step.op = OpType::BCE;
        else if (name == "CCELossBackward") step.op = OpType::CCE;
        else if (name == "SparseCrossEntropyLossBackward") step.op = OpType::SparseCrossEntropy;
        else continue;

        // 1. Capture non-gradient operands (e.g., loss targets)
        if (step.op == OpType::MSELoss || step.op == OpType::MAELoss || 
            step.op == OpType::BCE || step.op == OpType::CCE || 
            step.op == OpType::SparseCrossEntropy) {
            
            Tensor target;
            if (step.op == OpType::MSELoss) target = static_cast<autograd::MSELossBackward*>(node)->saved_target();
            else if (step.op == OpType::MAELoss) target = static_cast<autograd::MAELossBackward*>(node)->saved_target();
            else if (step.op == OpType::BCE) target = static_cast<autograd::BCELossBackward*>(node)->saved_target();
            else if (step.op == OpType::CCE) target = static_cast<autograd::CCELossBackward*>(node)->saved_target();
            else if (step.op == OpType::SparseCrossEntropy) target = static_cast<autograd::SparseCrossEntropyLossBackward*>(node)->saved_targets();

            if (target.is_valid()) {
                TensorImpl* impl = target.unsafeGetTensorImpl();
                if (tensorToArg.count(impl)) {
                    int argIdx = tensorToArg[impl];
                    if (argIdx < 0) {
                        if (argIdx >= -(int)plan.in_meta.size())
                            step.args.push_back(ArgInput{-(argIdx + 1)});
                        else
                            step.args.push_back(ArgParam{-(argIdx + (int)plan.in_meta.size() + 1)});
                    }
                } else {
                    step.args.push_back(ArgLit{target});
                }
            }
        }

        // 2. Capture operands (either from saved tensors or next_edges)
        bool handled_via_saved = false;

        auto capture_tensor = [&](const Tensor& t) {
            if (t.is_valid()) {
                TensorImpl* impl = t.unsafeGetTensorImpl();
                if (tensorToArg.count(impl)) {
                    int argIdx = tensorToArg[impl];
                    if (argIdx < 0) {
                        if (argIdx >= -(int)plan.in_meta.size())
                            step.args.push_back(ArgInput{-(argIdx + 1)});
                        else
                            step.args.push_back(ArgParam{-(argIdx + (int)plan.in_meta.size() + 1)});
                    } else {
                        step.args.push_back(ArgSlot{argIdx});
                    }
                } else {
                    // If not found in tensorToArg, it might be a literal/constant
                    step.args.push_back(ArgLit{t});
                }
            }
        };

        if (step.op == OpType::Matmul) {
            auto* typed_node = static_cast<autograd::MatmulBackward*>(node);
            capture_tensor(typed_node->saved_a());
            capture_tensor(typed_node->saved_b());
            handled_via_saved = true;
        } else if (step.op == OpType::Add) {
            auto* typed_node = static_cast<autograd::AddBackward*>(node);
            capture_tensor(typed_node->saved_a());
            capture_tensor(typed_node->saved_b());
            handled_via_saved = true;
        } else if (step.op == OpType::Sub) {
            auto* typed_node = static_cast<autograd::SubBackward*>(node);
            capture_tensor(typed_node->saved_a());
            capture_tensor(typed_node->saved_b());
            handled_via_saved = true;
        } else if (step.op == OpType::Mul) {
            auto* typed_node = static_cast<autograd::MulBackward*>(node);
            capture_tensor(typed_node->saved_a());
            capture_tensor(typed_node->saved_b());
            handled_via_saved = true;
        } else if (step.op == OpType::Div) {
            auto* typed_node = static_cast<autograd::DivBackward*>(node);
            capture_tensor(typed_node->saved_a());
            capture_tensor(typed_node->saved_b());
            handled_via_saved = true;
        }

        if (!handled_via_saved) {
            // Fallback to next_edges for ops that don't save inputs (or we haven't handled yet)
            for (const auto& edge : node->next_edges()) {
                if (edge.is_valid()) {
                    OwnTensor::Node* next_node = edge.function.get();
                    if (next_node->name() == "GradAccumulator") {
                        auto* acc = static_cast<autograd::GradAccumulator*>(next_node);
                        TensorImpl* impl = acc->leaf_impl();
                        if (tensorToArg.count(impl)) {
                            int argIdx = tensorToArg[impl];
                            if (argIdx < 0) {
                                if (argIdx >= -(int)plan.in_meta.size())
                                    step.args.push_back(ArgInput{-(argIdx + 1)});
                                else
                                    step.args.push_back(ArgParam{-(argIdx + (int)plan.in_meta.size() + 1)});
                            }
                        }
                    } else if (nodeToSlot.count(next_node)) {
                        step.args.push_back(ArgSlot{nodeToSlot[next_node]});
                    }
                }
            }
        }

        step.out_slot = plan.num_slots++;
        step.out_meta.shape = node->output_shape();
        step.out_meta.dtype = node->output_dtype();
        step.out_meta.device = node->output_device();
        
        // std::cout << "[DEBUG] Captured step op=" << (int)step.op << " name=" << name << " args=" << step.args.size() << std::endl;

        int out_slot = step.out_slot;
        plan.steps.push_back(std::move(step));
        nodeToSlot[node] = out_slot;
        if (node->output_tensor()) {
            tensorToArg[node->output_tensor()] = out_slot;
        }
    }

    if (output.grad_fn()) {
        plan.out_slots.push_back(nodeToSlot[output.grad_fn().get()]);
    }

    return {plan, sortedNodes};
}



} // namespace compiler
} // namespace OwnTensor
