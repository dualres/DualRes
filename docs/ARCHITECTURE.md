# Architecture and exact scope

Input `x` has shape `(B, 32768)`, representing 0.512 s on a 64-kHz grid.
Normalize each window by removing its mean and dividing by RMS (floor 1e-10).
This removes absolute amplitude; resampling cannot recover missing bandwidth.

The periodic-Hann STFTs use FFT/window sizes 256 and 1024, hop 128,
`center=False`, no normalization, and all one-sided magnitude bins. Apply
`log1p`. Crop short frames `[3:252]` to align their centers with the 249 long
frames: `(j+3)*128+128 = j*128+512`. Learned affine maps 129→32 and 513→32
are concatenated to `(B,249,64)` before LayerNorm.

Each channel has eight complex oscillator states. On the 500-Hz token clock:

```text
delta[t,d] = exp(log_gamma[d] + tanh(gamma_projection(v[t])[d])) / 500
omega[k]   = 2*pi*250*sigmoid(frequency_logit[k])
h[t,d,k]   = exp(-delta[t,d] - i*omega[k]/500)*h[t-1,d,k]
             + (1-exp(-delta[t,d]))*b[t,k]*u[t,d]
y[t,d]     = sum_k real(conj(c[t,k])*h[t,d,k])
```

`b` and `c` are input-dependent complex vectors shared across channels, each
component tanh bounded; `c` is scaled by `1/sqrt(8)`. States and damping are
channel-specific. Frequencies initialize logarithmically at 10–200 Hz on the
token clock; they are not raw vibration carrier frequencies.

Training multiplies damping by `exp(0.1*epsilon - 0.5*0.1**2)`, one draw per
window/channel shared over time. The homogeneous transition contracts, but this
does not prove generalization or bound all neural-network gradients.

The rotated-coordinate implementation uses the official real selective scan.
The recurrence is a chosen normalized discrete write, not an exact forced-ODE
discretization. `reference_scan` implements the direct complex recurrence only
for explicit verification. It is not an inference-speed substitute.

Readout: `out = tokens + mix(y)*SiLU(gate(y))`; temporal mean, dropout 0.1,
linear class head, supervised cross-entropy. There is no attention pooling,
raw-waveform bypass, FFT phase input, or JEPA objective in the final model.

Parameter count: `39528 + 65*C`. Legacy RNG draws are reproduced during
initialization solely to retain the original seeded weights; the two discarded
stem layers do not exist in the model state dict or forward graph.
