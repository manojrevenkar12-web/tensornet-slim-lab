# 0002 Train MPO layers through the rebuilt matrix; deploy them factored

**Context.** Contracting the input against three cores is ~8x slower than one matrix product at these widths on
CPU, which made healing too slow.

**Decision.** During healing and evaluation, an MPO layer rebuilds W from its cores each forward pass (same maths,
gradients reach the cores). Latency and ONNX numbers use the factored contraction, the form that saves memory at
run time.

**Consequences.** Quality numbers are unaffected. Latency numbers show the real trade-off: at this size the
factored form is slower than dense, so MPO's win here is storage and memory, not speed.
