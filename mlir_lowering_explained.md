# OwnTensor MLIR Lowering and AOT Runtime

## 1. Big Picture

This document explains how an **existing eager autograd graph** is:

1. Captured into a **Plan** (forward + optional backward).
2. Lowered into **MLIR IR** (Nova dialect + func/arith).
3. Optionally compiled and run through the **AOT runtime**.

Main components:

- `GraphCompiler` – captures graph and orchestrates compilation.
- `Plan`, `Step`, `OpType` – abstract IR for the compiler.
- `BackwardEmitter` – generates backward Steps into the Plan.
- `MLIREmitter` – lowers Plan → MLIR.
- `AOTRuntime` – compiles MLIR to a shared lib and executes it.

---

## 2. Plan Abstraction

**File:**

- `include/compiler/mlir/MLIREmitter.h`

### 2.1 TensorMetadata

```cpp
struct TensorMetadata {
    std::vector<int64_t> shape;
    Dtype dtype;
    int device; // 0 = CPU, 1 = GPU
};
```

### 2.2 Arg (where a Step reads from)

```cpp
struct ArgInput  { int idx; };    // plan.in_meta[idx]
struct ArgParam  { int idx; };    // plan.param_meta[idx]
struct ArgSlot   { int slot; };   // intermediate Step output
struct ArgLit    { Tensor t; };   // literal tensor constant
using Arg = std::variant<ArgInput, ArgParam, ArgSlot, ArgLit>;
```

### 2.3 OpType and Step

```cpp
enum class OpType {
    Add, Sub, Mul, Div,
    Matmul, Transpose, Constant,
    Relu, Sigmoid, Tanh, Exp, Log, Sign,
    Sum, Mean, Max,
    Gather, ScatterAdd,
    MSELoss, MAELoss, BCE, CCE, SparseCrossEntropy,
    Gelu, Softmax
};

struct Step {
    OpType op;
    std::vector<Arg> args;
    int out_slot;
    TensorMetadata out_meta;

    std::vector<int64_t> axes; // for reductions
    int64_t dim;               // for Softmax
    int64_t axis1, axis2;      // for Transpose
    int64_t axis;              // for Gather/ScatterAdd
};
```

### 2.4 Plan

```cpp
struct Plan {
    std::vector<TensorMetadata> in_meta;
    std::vector<TensorMetadata> param_meta;
    std::vector<Step> steps;
    int num_slots;
    std::vector<int> out_slots; // which slots are function outputs
};
```

---

## 3. Graph Capture: Eager Graph → Plan

**Files:**

- `include/compiler/mlir/GraphCompiler.h`
- `src/compiler/mlir/GraphCompiler.cpp`

### 3.1 GraphCompiler::compile

```cpp
Compiled GraphCompiler::compile(const Tensor& output,
                               const std::vector<Tensor>& inputs,
                               const std::vector<Tensor>& params,
                               const CompileOptions& opts);
```

Outline:

1. `captureGraph(output, inputs, params, tensorToArg)` → `(Plan, sortedNodes)`.
2. If `opts.include_backward` → use `BackwardEmitter` to add backward Steps.
3. Call `MLIREmitter emitter; auto [module, mlirStr] = emitter.emitModule(plan);`
4. Fill `Compiled` struct with `mlir_source`, `mlir_module`, `plan`, `context`.
5. Optionally call `compileToExecutable()` to JIT/AOT compile.

### 3.2 captureGraph

Responsibilities:

1. **Record `inputs` and `params`**:

   - Fill `plan.in_meta` and `plan.param_meta`.
   - Build `tensorToArg : TensorImpl* → int`:
     - Inputs: keys = `-(i+1)` → `ArgInput{i}`.
     - Params: keys = `-(inputs.size()+i+1)` → `ArgParam{i}`.

2. **Perform topological sort of autograd Nodes**:

   - Use a DFS/stack over `Node::next_edges()` starting at `output.grad_fn()`.
   - Ignore `GradAccumulator` nodes.
   - Produce `sortedNodes` ≈ forward order (inputs → loss).

3. **Create a `Step` per Node**:

   For each `node` in `sortedNodes`:

   - Map `node->name()` to `OpType` (e.g. `"AddBackward"` → `OpType::Add`).
   - Build `Step::args` using:
     - `node->next_edges()` and `tensorToArg` for inputs.
     - `saved tensors` (e.g. `saved_a_`, `saved_b_`) for some ops.
   - Set `Step::out_slot = plan.num_slots++`.
   - Copy `Step::out_meta` from `node`’s output metadata (`output_shape`, `output_dtype`, `output_device`).
   - Append to `plan.steps`.

This reconstructs the **forward computation** as a sequence of abstract Steps.

---

## 4. BackwardEmitter: Adding Backward Steps

**Files:**

- `include/compiler/mlir/BackwardEmitter.h`
- `src/compiler/mlir/BackwardEmitter.cpp`

### 4.1 Purpose

- Implement **symbolic VJP rules** on top of the Plan.
- For each backward `Node` (e.g. `AddBackward`, `MatmulBackward`, `ReluBackward`), add Steps that compute its input gradients using `OpType`s and slots.

### 4.2 Data Members

```cpp
class BackwardEmitter {
    Plan& plan_;
    std::unordered_map<Node*, int> grad_slot_of_;    // Node* → slot holding its incoming grad
    std::unordered_map<TensorImpl*, int> tensorToSlot_; // Tensor → slot or negative input/param code
};
```

### 4.3 High‑level Algorithm

Given `(plan, sortedNodes)` and `tensorToSlot`:

1. **Initial gradient** for the output:

   - Add `OpType::Constant` Step producing `ones_like(output)`.
   - Mark this slot as gradient for `output.grad_fn()` via `set_grad_slot`.

2. **Traverse `sortedNodes` in reverse order** (output → inputs):

   For each node:

   - `gy_slot = get_grad_slot(node)` – the gradient wrt its output.
   - Dispatch on `node->name()`:

     ```cpp
     if (name == "AddBackward") emitAddBackward(node, gy_slot);
     else if (name == "MatmulBackward") emitMatmulBackward(node, gy_slot);
     // ...
     ```

   - Each `emit*Backward` creates new Steps (e.g. `Mul`, `Transpose`, `Sum`) and calls `accumulate_grad` on input nodes.

3. **accumulate_grad**:

   - If a node already has a gradient slot:
     - Create an `OpType::Add` Step to sum old and new grads.
     - Update `grad_slot_of_[node]` to the new slot.
   - Else:
     - `grad_slot_of_[node] = grad_slot`.

4. After all nodes:

   - Add slot for `d(output)/d(output)` to `plan.out_slots`.
   - For each param and input requiring grad:
     - Find their `GradAccumulator` node, get its gradient slot and append to `plan.out_slots`.

### 4.4 Example: emitMulBackward

For `z = a * b`:

- `MulBackward` stores `saved_a_`, `saved_b_`.
- `emitMulBackward` (simplified):

  - `grad_a = gy * saved_b_` → `Step(Mul, [gy_slot, b_slot])`.
  - `grad_b = gy * saved_a_` → `Step(Mul, [gy_slot, a_slot])`.
  - `accumulate_grad` on the Nodes that `next_edge(0/1)` point to.

---

## 5. MLIR Emission: Plan → Nova Dialect

**Files:**

- `include/compiler/mlir/MLIREmitter.h`
- `src/compiler/mlir/MLIREmitter.cpp`

### 5.1 Register Dialects

```cpp
context_->loadDialect<mlir::nova::NovaDialect, 
                      mlir::func::FuncDialect,
                      mlir::arith::ArithDialect>();
```

### 5.2 emitModule(Plan)

1. Create `mlir::ModuleOp` and `func::FuncOp`:

   - Input types from `plan.in_meta` and `plan.param_meta` using `createTensorType`.
   - Set attribute `"llvm.emit_c_interface"` on the function to get a C ABI.

2. Initialize `slotMap<int, mlir::Value>`:

   - Negative keys for inputs/params:
     - `-(i+1)` → `entryBlock->getArgument(i)`.
   - Later, positive keys for intermediate slots.

3. For each `Step` in `plan.steps`:

   - Resolve `Step.args` into `operands : std::vector<mlir::Value>`:
     - `ArgInput`   → `slotMap[-(idx+1)]`.
     - `ArgParam`   → `slotMap[-(in_meta.size()+idx+1)]`.
     - `ArgSlot`    → `slotMap[slot]`.
     - `ArgLit`     → create a `nova::ConstantOp` with `DenseElementsAttr`.

   - Determine result type via `createTensorType(builder, step.out_meta.shape, step.out_meta.dtype, step.out_meta.device)`.

   - Switch on `step.op` and emit Nova op:

     ```cpp
     case OpType::Add:
         result = builder.create<mlir::nova::AddOp>(loc, resultType, operands[0], operands[1]).getResult();
         break;
     case OpType::Matmul:
         result = builder.create<mlir::nova::MatmulOp>(loc, resultType, operands[0], operands[1]).getResult();
         break;
     case OpType::MSELoss:
         // usually returns scalar type derived from out_meta
         result = builder.create<mlir::nova::MseOp>(loc, scalarType, operands[0], operands[1]).getResult();
         break;
     // ... other ops ...
     ```

   - Store `slotMap[step.out_slot] = result`.

4. At the end, arrange return values to correspond to `plan.out_slots` (future extension if not already done in the file).

---

## 6. AOTRuntime: Compilation and Execution

**File:**

- `include/compiler/mlir/AOTRuntime.h`

### 6.1 AOTContext

```cpp
struct ResultMetadata {
    std::vector<int64_t> shape;
    Dtype dtype;
    DeviceIndex device;
};

struct AOTContext {
    void* ciface_func = nullptr;
    void* dl_handle = nullptr;
    Plan plan;
    std::string mlir_source;
    std::vector<ResultMetadata> result_meta;

    ~AOTContext();
};
```

### 6.2 Helper Functions

- `getElementSize(Dtype dtype)` – element size in bytes.
- `buildMemRefDescriptor(Tensor* tensor, const TensorMetadata& meta)` – builds the descriptor used by the MLIR compiled function (interprets `Tensor` as a memref‑like object).
- `compileAndLoad(const std::string& mlir_source, void** out_dl_handle, const std::string& device)` – compiles MLIR to a shared library and loads it, returning a function pointer.
- `storeAOTContext(...)` – stores function pointer, handle, plan, and MLIR source into `AOTContext`.
- `extern "C" void* ABIAdapter(void** args, void* context_ptr);` – C entrypoint that:
  - converts `Tensor*` arguments into memref descriptors,
  - calls the compiled MLIR function,
  - wraps outputs into a `std::vector<Tensor>` and returns it.

### 6.3 Execution Wrapper: Compiled

**Files:**

- `include/compiler/mlir/GraphCompiler.h`
- `src/compiler/mlir/GraphCompiler.cpp`

`struct Compiled`:

- Holds:
  - `mlir_source`, `context` (MLIRContext), `mlir_module`, `Plan plan`.
  - `compiled_func` pointer from `compileAndLoad`.
  - `aot_context` (shared_ptr<void>) from `storeAOTContext`.

`Compiled::compileToExecutable(device)`:

1. Check `mlir_module` and `mlir_source` exist.
2. Call `compileAndLoad(mlir_source, &dl_handle, device)`.
3. Store function pointer, `dl_handle`, and context with `storeAOTContext`.
4. Mark `is_compiled = true`.

`Compiled::run(inputs, params, outputs)`:

1. Make inputs and params contiguous tensors if necessary.
2. Build `std::vector<void*> exec_inputs` containing pointers to `Tensor` objects.
3. Call:

   ```cpp
   auto* result_tensors = static_cast<std::vector<Tensor>*>(
       ABIAdapter(exec_inputs.data(), aot_context.get())
   );
   ```

4. Move the resulting `Tensor`s into `outputs` (with small device conversions if needed).
5. Delete the returned `std::vector<Tensor>*`.

---

## 7. Flowcharts

### 7.1 captureGraph and BackwardEmitter

```mermaid
flowchart TD
    start[GraphCompiler.compile] --> capture[captureGraph(output,_inputs,_params)]
    capture --> planReady[Plan_+_sortedNodes]

    planReady --> checkBW{include_backward?}
    checkBW -->|No| emitMLIR[MLIREmitter.emitModule(plan)]
    checkBW -->|Yes| initBE[Create_BackwardEmitter(plan)]

    initBE --> mapTensors[BackwardEmitter.setTensorMapping(tensorToArg)]
    mapTensors --> initGrad[Add_Constant_Step_for_d(output)/d(output)]
    initGrad --> revLoop[For_node_in_reverse(sortedNodes)]
    revLoop --> emitBW[BackwardEmitter.emitBackward(node)]
    emitBW --> revLoop
    revLoop -->|done| collectOuts[Collect_gradient_slots_for_output,_params,_inputs]
    collectOuts --> emitMLIR

    emitMLIR --> haveModule[Have_MLIR_module_+_source]
```

### 7.2 MLIR Emission

```mermaid
flowchart TD
    start[emitModule(plan)] --> makeModule[Create_mlir.ModuleOp]
    makeModule --> makeFunc[Create_func.FuncOp_with_C_interface]
    makeFunc --> mapInputs[Fill_slotMap_for_inputs/params]

    mapInputs --> stepLoop[For_each_Step_in_plan.steps]
    stepLoop --> resolveArgs[Resolve_Args_to_mlir.Value_operands]
    resolveArgs --> createNova[Create_Nova_op_(Add,_Matmul,_etc.)]
    createNova --> recordSlot[slotMap[Step.out_slot]_=result]
    recordSlot --> moreSteps{More_Steps?}
    moreSteps -->|Yes| stepLoop
    moreSteps -->|No| done[Return_Module_+_MLIR_string]
```

### 7.3 AOT Runtime & Execution

```mermaid
flowchart TD
    compileStart[Compiled.compileToExecutable] --> callCL[compileAndLoad(mlir_source,_device)]
    callCL --> okCL{func_ptr_non-null?}
    okCL -->|No| fail[Compilation_failed]
    okCL -->|Yes| storeCtx[storeAOTContext(func_ptr,_dl_handle,_plan,_mlir_source)]
    storeCtx --> markCompiled[compiled_func_set,_is_compiled=true]

    subgraph exec[Compiled.run]
      runStart[run(inputs,_params)] --> makeContig[Contiguize_inputs/params]
      makeContig --> buildArgs[Build_exec_inputs:_void*_→_Tensor*]
      buildArgs --> callABI[Call_ABIAdapter(exec_inputs,_aot_context)]
      callABI --> getVec[Receive_std::vector<Tensor>*]
      getVec --> moveOuts[Move_outputs_into_result_vector]
      moveOuts --> endExec[Return_true]
    end
```

---

## 8. File Index

- **Plan & MLIR**:
  - `include/compiler/mlir/MLIREmitter.h`
  - `src/compiler/mlir/MLIREmitter.cpp`
- **Graph compiler**:
  - `include/compiler/mlir/GraphCompiler.h`
  - `src/compiler/mlir/GraphCompiler.cpp`
- **Backward emission**:
  - `include/compiler/mlir/BackwardEmitter.h`
  - `src/compiler/mlir/BackwardEmitter.cpp`
- **AOT runtime**:
  - `include/compiler/mlir/AOTRuntime.h`
  - (implementations under `Nova-Compiler/` tree)
- **Dialect**:
  - `Compiler/Dialect/nova/NovaDialect.h`
  - `Compiler/Dialect/nova/NovaOps.h`

