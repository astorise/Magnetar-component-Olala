# magnetar-component-olala

Olala model component for [Magnetar](https://github.com/astorise/Magnetar).

## Status

The initial Rust library reads Olala's ordered Mamba-3 and differential TPA
attention layer layout from a Hugging Face configuration. It also contains
independent CPU references for the sigmoid expert router, with biased
selection and unbiased combination weights, and for learned geodesic residual
updates. Integration tests exercise the published Olala mini configuration and
the actual upstream PyTorch routing and geodesic code at a pinned revision,
plus malformed inputs. A separate CPU reference evaluates the preprocessed
Mamba-3 MIMO recurrence with explicit angle, SSM, previous-key and previous-input
states; its synthetic prefill, continuation and reset cases match pinned
upstream PyTorch. An experimental Component graph producer targets the released
1.19 contract. In a Magnetar integration branch, a synthetic two-block graph ran
through Wasmtime and the reference CPU Provider: full prefill, a prefix with four
cached decode steps, and the Mamba, token-shift and bounded attention states
matched independent upstream PyTorch. History-aware prefill graphs also matched
logits and states across chunks before and after the attention window saturated.
It does not load checkpoint weights or qualify real model inference; Olala is not
yet runnable in Magnetar.

The library can also validate the checkpoint's no-RoPE differential attention
settings and derive head grouping, score scale, window and the portable CPU
reference's query/history size limits. It lists the expected checkpoint tensors
in operator input order, including the matrix transpositions required on load;
their names, shapes and storage dtypes were checked against the pinned header.
For a contiguous sequence it can plan the portable operator's input/output
shapes, attention parameters and explicit raw-state and history boundaries.
Its finite-window plan keeps absolute positions separate from retained history:
for the published 32,768-row window it can describe decode through the
100,000-position checkpoint limit, subject to the CPU operator's intermediate
tensor bounds. The original full-history plan remains available separately.
It can reorder already-decoded f32 weights for that operator.
This validates a configuration profile;
it does not make the checkpoint executable. In particular, the CPU graph's
synthetic f32 projection fixture is not a qualification of real bfloat16
checkpoint inference.

For the same pinned mini checkpoint, the library validates the Mamba-3
configuration and plans the portable mixer's four state slots, operator
shapes and eleven learned inputs. Their names, shapes and dtypes match the
Safetensors header for all 29 Mamba-3 layers. It can reorder already-decoded
f32 weights, including swapping the checkpoint's head/rank axes. It does
not read tensor bytes, implement BF16 arithmetic or execute a hybrid model.

For the byte-exact published configuration, the library can also describe
each block's mixer and attention-gate projections, geodesic scale and bias,
router, routed and shared expert weights, plus embedding and LM head layouts.
Their checkpoint names, shapes and storage dtypes are checked against the
verified Safetensors header. The plans describe expert packing and matrix
transpositions but do not load, transform or allocate those tensors. They do
not make the checkpoint runnable.

## Work required

Mamba-3 recurrent state, hybrid attention, mixture-of-experts routing and
checkpoint-specific loading remain to be implemented. The necessary Magnetar
state and graph work is tracked in [Magnetar #213](https://github.com/astorise/Magnetar/issues/213),
Provider-side routing in [Magnetar #216](https://github.com/astorise/Magnetar/issues/216),
geodesic updates in [Magnetar #220](https://github.com/astorise/Magnetar/issues/220),
and differential tensor-product attention in
[Magnetar #222](https://github.com/astorise/Magnetar/issues/222).

A real implementation must identify a specific checkpoint and its license, integrate the relevant Magnetar component and runtime contracts, and validate outputs against an independent reference. See the [upstream model or project](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B). Model weights are not included.

The experimental producer builds graphs for prefill at position zero,
single-token cached decode, history-aware multi-token prefill and layer segments.
The current Magnetar production path does not yet invoke the history-aware
exports. The synthetic graph tests build segments but do not execute them as a
pipeline; they do not qualify checkpoint loading, BF16 execution or GPU support.

This repository contains a model component, not a hardware Provider. It is intended to be checked out by Magnetar at `components/olala`.
