# 06 — Simulation, Estimators, and Performance

How the circuit is evaluated before hardware, and why several intuitive
performance ideas turned out to be wrong.

## 6.1 Three tiers of evaluation

Design D5 defines a deliberate progression:

| tier | what it models | used for |
|---|---|---|
| **exact statevector** | perfect, noiseless quantum mechanics | training, the ideal baseline |
| **shot-based simulator** | finite measurement sampling only | the shot-noise bridge |
| **real hardware** | sampling **and** device noise | the hardware arms |

**Why three and not two?** Jumping straight from an exact simulator to hardware
conflates three separate effects — shot noise, device noise, and error
mitigation — into one unexplained accuracy drop. The middle tier isolates
sampling error on a simulator, so whatever remains on hardware is attributable
to the device.

It also catches a cheap failure cheaply: if the decision margin were smaller than
the shot noise, that is far better discovered on a simulator than after spending
a monthly QPU budget.

## 6.2 The estimator and its dangerous default

```python
EstimatorQNN(
    circuit=...,
    estimator=StatevectorEstimator(),
    default_precision=0.0,      # EXACT — must be stated explicitly
)
```

`StatevectorEstimator` computes expectation values by linear algebra on the full
state vector. For 8 qubits that is 2⁸ = **256 complex amplitudes** — about 4 KB.

### The trap

`EstimatorQNN` defaults `default_precision` to **0.015625**, which **overrides**
`StatevectorEstimator`'s own exact default of `0.0`.

`precision = 1/√shots`, so 0.015625 = 1/64 corresponds to **4,096 shots** of
simulated sampling noise.

Left alone, this would have:

- made the "ideal" arm **stochastic** — two identical forward passes differed by
  about 0.04
- broken the determinism guarantee the training spec requires
- folded sampling noise into the exact baseline that the entire
  hardware-versus-ideal comparison is measured against

It was caught by a test asserting that two identical forward passes are
bit-identical. A regression test now pins `EXACT_PRECISION == 0.0`, and a
companion test asserts that a non-zero precision *does* sample — needed for the
shot-noise bridge.

## 6.3 The shot-noise bridge

The question: **is the decision margin larger than the measurement noise?**

If the model's expectation values cluster near the threshold of 0, sampling alone
randomises predictions no matter how good the circuit is.

### Method

Evaluate the trained weights on 400 validation samples at several shot counts,
8 repeats each, and compare to the exact result.

### Results

Exact statevector accuracy on these samples: **0.9475**
Median decision margin `|⟨Z⟩ − threshold|`: **0.4521**

| shots | σ = 1/√shots | accuracy | drop vs exact | predictions flipped | within 2σ of threshold |
|---|---|---|---|---|---|
| 256 | 0.0625 | 0.9394 ± 0.0051 | +0.0081 | 2.1% | 10.5% |
| 1,024 | 0.0313 | 0.9434 ± 0.0033 | +0.0041 | 0.8% | 6.0% |
| **4,096** | 0.0156 | 0.9469 ± 0.0021 | **+0.0006** | 0.25% | 1.8% |
| 16,384 | 0.0078 | 0.9463 ± 0.0018 | +0.0013 | 0.13% | 1.0% |

### The verdict

**PASS.** The median margin (0.4521) is roughly **29× the shot noise** at 4,096
shots. Sampling barely perturbs the decision.

The practical consequence: any accuracy loss observed on hardware is
attributable to **device noise**, not to finite sampling. That attribution is
what makes the mitigation comparison interpretable at all.

The module **exits non-zero** when the margin does not survive, so it functions
as an executable gate before hardware, not as advisory output.

### A budget lever this exposed

The accuracy cost of fewer shots is small — 1,024 shots costs only 0.0041. Since
QPU time scales with shots, this is a real lever if budget binds. (It did not
bind at the time; see `07` for how the cost estimate turned out.)

## 6.4 Why the GPU is not used for quantum simulation

Intuition says a GPU should accelerate quantum simulation. Here it does not, for
three stacked reasons — all verified.

### Reason 1: the state is tiny

8 qubits → 2⁸ = 256 complex amplitudes → **4 KB**.

GPU acceleration pays off when linear algebra dominates. At 4 KB, the kernel
launch overhead for a single gate application is comparable to or larger than
the entire CPU computation. The GPU would be **slower**.

### Reason 2: the training code never touches Aer

A finding that is easy to miss and would have wasted a whole afternoon:

```
estimator class: StatevectorEstimator
module:          qiskit.primitives.statevector_estimator
```

That is the **reference primitive** from qiskit core — pure NumPy, with **no GPU
support on any platform**. Installing `qiskit-aer-gpu` would change nothing
without also rewriting the estimator path.

### Reason 3: no Windows build exists

`qiskit-aer-gpu` publishes `manylinux_2_17_x86_64` wheels only.
`AerSimulator().available_devices()` returns `('CPU',)` on this machine. WSL2
would be the only route.

There is also a trap worth knowing: `AerEstimator(device="GPU")` **constructs
successfully** and fails only at execution —

```
RuntimeError: Simulation device "GPU" is not supported on this system
```

so a naive attempt fails late. Our `gpu_availability()` check queries
`available_devices()` up front to catch it before any work is done.

### And Aer would be slower anyway

Measured back-to-back under identical load:

| estimator | forward | backward |
|---|---|---|
| `StatevectorEstimator` (current) | 1.54 ms/sample | **81.5 ms/sample** |
| Aer `EstimatorV2` (CPU) | **0.42 ms/sample** | 122.4 ms/sample |

Aer is 3.7× faster on forward but **1.5× slower on backward** — and backward is
~98% of training cost under parameter-shift. **The current choice is correct by
measurement, not by luck.**

### The benchmark gate

Design D2 makes the GPU path opt-in and evidence-gated. The code **refuses** to
select GPU without a recorded benchmark showing it beats CPU on the *actual*
circuit and batch shape, and refuses again if the recorded benchmark shows GPU
losing. Benchmark results are keyed by a circuit signature, so a measurement for
one topology or batch size cannot silently authorise another.

### Where the GPU *is* used

ResNet18 feature extraction — 10,000 images in ~1.8 min at ~95 img/s on the RTX
4060. That is genuinely GPU-shaped work: large tensors, heavy convolution.

**The lesson to present:** "GPU" is not one question. Classical deep learning and
8-qubit state-vector simulation have opposite answers.

## 6.5 Recorded CPU throughput

Benchmarked on the real circuit at the real batch shapes:

| batch | forward ms/sample | backward ms/sample | circuit evals/s |
|---|---|---|---|
| 8 | 2.16 | 108.57 | 442 |
| 32 | 2.09 | 130.54 | 368 |
| 128 | 2.62 | 146.34 | 328 |

Backward is roughly 50–60× forward, consistent with 48 parameter-shift
evaluations plus overhead.

### The implication for planning

At ~146 ms/sample:

- 2,000 samples × 20 epochs ≈ **1.6 hours** (actual: 49 min, since the final
  circuit is cheaper than the benchmarked one)
- full 7,116-sample epochs × 20 ≈ 5.8 hours

The original project roadmap estimated 12–48 hours. The actual figure is far
lower, mostly because design decisions D10 and D11 shrank the circuit roughly 4×.

---

**Key files:** `src/qml_colon/training/benchmark.py`,
`src/qml_colon/analysis/shot_noise.py`
**Design decisions:** D2 (GPU gate), D3 (throughput), D5 (three tiers)
**Figure:** `figures/shot_noise.png`

**Next:** `07-transpilation-and-hardware.md`
