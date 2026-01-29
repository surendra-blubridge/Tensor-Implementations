# OwnTensor Eager Autograd and Backpropagation

## 1. Big Picture

This document explains how OwnTensor builds the **eager computational graph** and how **backpropagation** is executed. It does **not** cover MLIR or compiler lowering.

Key components:

- `autograd::Node` and `Edge` – nodes and edges in the backward graph
- `AutogradMeta` – per‑tensor autograd metadata
- Backward node classes – e.g. `AddBackward`, `MatmulBackward`, etc.
- `autograd::Engine` – runs the backward pass

---

## 2. Core Data Structures

### 2.1 Node and Edge

**Files:**

- `include/autograd/Node.h`
- `src/autograd/Node.cpp`

**Concept:**

- `Node` is the base class for all backward functions.
- `Edge` connects one `Node` to another.

Each `Node`:

- stores `next_edges_` – one `Edge` per input
- has a `name()` used for debugging
- has `apply(variable_list&& grads)` – the real backward function
- is called via `operator()(variable_list&&)` which runs pre/post hooks then `apply`.

### 2.2 AutogradMeta

**File:**

- `include/core/AutogradMeta.h`
- `src/core/AutogradMeta.cpp`

Each `TensorImpl` can have an `AutogradMeta`:

- `grad_fn_` – pointer to the `Node` that created this tensor (non‑leaf)
- `grad_accumulator_` – weak_ptr to a `GradAccumulator` node (for leaves)
- `grad_` – accumulated gradient stored on leaf tensors
- `requires_grad_`, `retains_grad_`, etc.

### 2.3 GradAccumulator

**Files:**

- `include/autograd/backward/GradAccumulator.h`
- `src/autograd/backward/GradAccumulator.cpp`

Purpose:

- Special `Node` used for **leaf tensors** (parameters).
- When gradients reach this node, it accumulates into `AutogradMeta::grad_`.

---

## 3. Graph Construction in Forward Pass

### 3.1 Helper Templates

**Files:**

- `include/autograd/ops_template.h`
- `src/autograd/ops_template.cpp`

Key pieces:

- `get_grad_edge(Tensor& tensor)`:
  - If `tensor.grad_fn()` exists → returns an `Edge` to that node (non‑leaf).
  - Else if `tensor.requires_grad()` → creates/gets a `GradAccumulator` and returns `Edge` to it.
  - Else → returns invalid `Edge` (no gradient).

- `make_unary_op<BackwardNode>` and `make_binary_op<BackwardNode>`:
  - Execute the **forward** op to get `result`.
  - If any input requires grad:
    - Make `std::shared_ptr<BackwardNode> grad_fn`.
    - Connect `grad_fn->set_next_edge(i, get_grad_edge(input_i))`.
    - Set `result.set_grad_fn(grad_fn)` and `result.set_requires_grad(true)`.

### 3.2 Example: Add and Mul

**Files:**

- `src/autograd/operations/BinaryOps.cpp`
- `include/autograd/backward/BinaryBackward.h`
- `src/autograd/backward/BinaryBackward.cpp`

Example forward definitions:

- `Tensor add(const Tensor& a, const Tensor& b)`:
  - `make_binary_op<AddBackward>(a, b, [](x,y){ return x + y; }, a, b);`
- `Tensor mul(const Tensor& a, const Tensor& b)`:
  - `make_binary_op<MulBackward>(a, b, [](x,y){ return x * y; }, a, b);`

The corresponding backward classes (e.g. `AddBackward`, `MulBackward`) store saved tensors and implement `apply()`.

### 3.3 How Edges Are Set

During graph building:

1. Forward op computes `result`.
2. If any input requires grad:
   - Create `grad_fn` node (e.g. `AddBackward`).
   - For each input `x`:
     - `grad_fn->set_next_edge(index, get_grad_edge(x))`.
   - `result.set_grad_fn(grad_fn)`.
   - `result.set_requires_grad(true)`.

Thus, the **backward graph** is a DAG of `Node`s connected via `Edge`s.

---

## 4. Backward Execution

### 4.1 Engine API

**Files:**

- `include/autograd/Engine.h`
- `src/autograd/Engine.cpp`

Key functions:

- `topological_sort(const Tensor& root)`
- `backward(const Tensor& root, const Tensor* grad_output = nullptr)`

### 4.2 Backward Algorithm

1. **Validate**:
   - `root.requires_grad()` must be `true`.

2. **Initialize root gradient**:
   - If `grad_output` provided → `root_grad = *grad_output`.
   - Else if scalar → `root_grad = ones_like(root)`.
   - Else → error: must specify `grad_output`.

3. **Topological sort**:
   - `auto nodes = topological_sort(root);`
   - This collects all `Node`s reachable from `root.grad_fn()`.

4. **Gradient map**:
   - `std::unordered_map<Node*, std::vector<Tensor>> grad_map;`
   - Initialize with root:
     - If root has `grad_fn`: `grad_map[root_fn.get()] = {root_grad}`.
     - Else (leaf root): accumulate directly into `AutogradMeta::grad_` and return.

5. **Main loop** (over nodes in topo order):

   - For each `node`:
     - Sum all incoming gradients in `grad_map[node]`.
     - Call `(*node)({grad})` to get input gradients.
     - Distribute each input grad to the corresponding `next_edges[i].function` by appending into `grad_map[next_fn]`.

6. **Leaf processing**:

   - After main loop:
     - For each entry in `grad_map` pointing to a **GradAccumulator** node:
       - Sum its gradients and call `GradAccumulator::apply({sum_grad})`.
       - This writes/accumulates into the leaf tensor’s `AutogradMeta::grad_`.

---

## 5. Example Computation

Pseudocode:

```cpp
Tensor a = ...; // requires_grad = true
Tensor b = ...; // requires_grad = true
Tensor c = autograd::add(a, b);   // c = a + b
Tensor d = autograd::mul(c, b);   // d = c * b
autograd::backward(d);            // compute da, db
```

Forward phase builds:

- `AddBackward` for `c`, pointing to leaf `a` and leaf `b`.
- `MulBackward` for `d`, pointing to `AddBackward` and leaf `b`.

Backward phase:

- Start with `grad_d = 1`.
- `MulBackward.apply({grad_d})` → `grad_c`, `grad_b1`.
- `AddBackward.apply({grad_c})` → `grad_a`, `grad_b2`.
- Leaf gradients:
  - `a.grad = grad_a`.
  - `b.grad = grad_b1 + grad_b2`.

---

## 6. Flowcharts

### 6.1 Forward Graph Construction

```mermaid
flowchart TD
    start[User_calls_op_e.g._add] --> forward[Run_forward_kernel]
    forward --> checkReq{Any_input_requires_grad?}
    checkReq -->|No| returnNoGraph[Return_result_(no_grad_fn)]
    checkReq -->|Yes| createNode[Create_Backward_Node]
    createNode --> edgeLoop[For_each_input_i]
    edgeLoop --> getEdge[get_grad_edge(input_i)]
    getEdge --> setEdge[grad_fn.set_next_edge(i,_edge)]
    setEdge --> moreInputs{More_inputs?}
    moreInputs -->|Yes| edgeLoop
    moreInputs -->|No| attachFn[result.set_grad_fn(grad_fn)]
    attachFn --> markReq[result.set_requires_grad(true)]
    markReq --> returnRes[Return_result]
```

### 6.2 Backward Pass

```mermaid
flowchart TD
    start[autograd.backward(root)] --> initGrad[Init_root_grad]
    initGrad --> topoSort[topological_sort(root)]
    topoSort --> initMap[grad_map[root.grad_fn]_=_{root_grad}]
    initMap --> nodeLoop[For_node_in_topo_order]
    nodeLoop --> checkGrads{grad_map[node]_non-empty?}
    checkGrads -->|No| nextNode[Next_node]
    checkGrads -->|Yes| sumGrads[Sum_grads_for_node]
    sumGrads --> callNode[Call_node.operator()_(sumGrad)]
    callNode --> distribute[Distribute_input_grads_to_next_edges]
    distribute --> nextNode
    nextNode --> moreNodes{More_nodes?}
    moreNodes -->|Yes| nodeLoop
    moreNodes -->|No| leafLoop[For_each_GradAccumulator_node]
    leafLoop --> sumLeafGrads[Sum_leaf_grads]
    sumLeafGrads --> callAccum[GradAccumulator.apply(sumGrads)]
    callAccum --> moreLeaves{More_leaves?}
    moreLeaves -->|Yes| leafLoop
    moreLeaves -->|No| done[Backward_complete]
```

---

## 7. File Index

- **Graph & nodes**:
  - `include/autograd/Node.h`
  - `src/autograd/Node.cpp`
- **Autograd metadata**:
  - `include/core/AutogradMeta.h`
  - `src/core/AutogradMeta.cpp`
- **Grad accumulator**:
  - `include/autograd/backward/GradAccumulator.h`
  - `src/autograd/backward/GradAccumulator.cpp`
- **Operation templates**:
  - `include/autograd/ops_template.h`
  - `src/autograd/ops_template.cpp`
- **Backward engine**:
  - `include/autograd/Engine.h`
  - `src/autograd/Engine.cpp`
- **Backward implementations**:
  - `include/autograd/backward/*.h`
  - `src/autograd/backward/*.cpp`
- **Autograd/Variable helpers**:
  - `include/autograd/Variable.h`
  - `src/autograd/Variable.cpp`

