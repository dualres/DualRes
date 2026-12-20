# Published neural fault-diagnosis comparators

MSCResNet: Xin et al., IEEE TII, DOI10.1109/TII.2021.3136144.
Full primary HTML equations4–7 and Table I verified on6November2026.
Table I has input1×33×509, conv7×7/stride2/pad3→64, BN/ReLU,
maxpool3/stride2/pad1; block1 two modified self-calibrated convolutions64;
block2 conv1×1(64), MSCconv64, conv1×1(256); global average and linear head.
MSC convolution splits channels equally, pools by4, applies K2, bilinear-resizes,
adds the unpooled branch, tanh-gates K3; concatenate with conventional K1 branch.
K1/K2/K3 are3×3. Retain residual connections; projection for64→256.

Explicit reproduction choices: no author code found. Use bias-free convolutions
with BN, projected skip with BN, ReLU after residual addition, bilinear
align_corners=False, natural log magnitude floored1e-8. The paper's log(complex
STFT) notation is ambiguous; a real magnitude image is used. TableI's509 frames
for8192samples/N64 implies hop16 (48overlap); text calls48 a shift. Resolve from
the stated tensor dimensions. At this benchmark's64kHz, scale N64/hop16 to
N256/hop64, approximately preserving physical resolution and509 timeframes
for32768samples. Frequency dimension becomes129 rather than33; adaptive average
pooling preserves the original global pooling operation. These choices must be
reported as a documented reproduction/adaptation, not an exact author release.

TFN: Chen et al., MSSP207110952, DOI10.1016/j.ymssp.2023.110952.
Unmodified official TFN_STTF and BackboneCNN,64 learned frequency filters,
127-point Gaussian complex sinusoidal kernels, original CNN/BN/ReLU/pooling
and fully connected head with output class count adapted. Commit
bb8af32c380fa047631b960e6a08ed0b261f1874, MIT. Raw32768-point normalized windows
replace original1024-point examples; adaptive pooling already supports length.
Reset RNG after importing author's module to prevent its seed999 side effect
from overriding registered experimental seeds. Kernels remain in normalized
cycles/sample as implemented. No target tuning or pretrained weights.

Both: unchanged parent campaign data, label budgets,100/300 full-set Adam
updates,lr5e-4*.99,CE,microbatch4,finalcheckpoint,record mean probability.
BatchNorm uses actual microbatches, as a documented consequence of limited
training data; gradient accumulation does not make BN a full-set normalization.
Both methods use seeds 41–45 on the six bearing datasets and at all seven MCC5
label budgets. MSCResNet also uses seeds 41–45 in the fixed-duration allocation
study. Exact jobs are listed in `configs/experiments.json`.
Source-validation tuning is a separate later study, not silently mixed here.


# Bispectrum–PCA–SVM adaptation

Reference: Saidi, Ben Ali and Fnaiech, ISA Transactions54(2015),193–206,
DOI10.1016/j.isatra.2014.08.007. 
Equations1–3, Table1, Sections2.2 and3.3 define the implemented components.

## Published components

Estimate B(i,j)=mean_m X_m(i) X_m(j) conjugate(X_m(i+j)). Use the principal
region0<=j<=i<=NFFT/2 and j<=NFFT-2i from Equation2. Table1 defines8 features:
sum log magnitudes, diagonal sum log magnitudes, index-weighted diagonal sum,
magnitude entropy, squared-magnitude entropy, phase histogram entropy and two
weighted frequency centers. Keep the printed negative-valued phase statistic
sum p log p. PCA retains5 components. RBF SVM uses C=100 and gamma=0.5.

## Explicit implementation/adaptation choices

The paper does not specify all estimator settings or supply executable code.
For each existing32768-point benchmark window, center and RMS-normalize, split
into32 disjoint1024-point segments, center each segment and apply a periodic
Hann window. Use a1024-point complex FFT divided by1024. Averaging32 segment
triple products estimates Equation1. This uses the full principal region.
The paper's CWRU-specific3.5–4.5kHz illustration is not a target-selected band
in this cross-dataset adaptation. Sampling stays at the existing64kHz grid.

Use16 equally spaced phase bins on[-pi,pi]. Log magnitudes use a relative
floor max(1e-30,1e-12*max(abs(B))). Zero-energy inputs give8 zeros. For the
two Table1 centers, compute the real part of the printed complex ratio
sum i*B/sum B and sum j*B/sum B. Return0 when the complex denominator is
smaller than1e-12 times sum(abs(B)). The paper omits a real-valued convention
for those ratios. This choice preserves signed centers and is documented.

Standardize the8 features using source-training means/SDs before covariance
PCA. PCA is centered, has5 components and no whitening. This train-only scaling
is an explicit addition for features with different units. The paper describes
one-against-all SVMs but illustrates a three-stage four-class cascade. Use the
standard K-class one-vs-rest generalization for the benchmark label spaces.
Each binary SVC has probability=False, fixed C100/gamma0.5 and no class weights.
Softmax of the K decision margins produces normalized window scores, then the
existing recording-level mean and argmax are applied. These scores are not
claimed to be calibrated probabilities. No probability calibration is fitted.

