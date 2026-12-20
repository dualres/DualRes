# Third-party methods and attribution

The submitted method is DualRes. Comparator models are credited to their
original authors; our files describe the experimental adaptation.

- Official selective scan: https://github.com/state-spaces/mamba
- MambaSL and its released classification adaptations:
  https://github.com/yoom618/MambaSL
- TSCMamba: https://github.com/Atik-Ahamed/TSCMamba
- MiniRocket: https://github.com/angus924/minirocket
- PatchTST: Nie et al., ICLR 2023.
- iTransformer: Liu et al., ICLR 2024.
- Crossformer: Zhang and Yan, ICLR 2023.
- Medformer: Wang et al., multi-granularity biomedical time-series transformer.
- ModernTCN: Luo and Wang, ICLR 2024.

The manuscript bibliography provides full citations. Upstream code is not
redistributed or relicensed by this package; obtain it from its authors.
No blanket license is assigned here to third-party software.

The revision adds the following methods.

- MSCResNet by Xin et al., IEEE Transactions on Industrial Informatics, 2022.
  DOI 10.1109/TII.2021.3136144. The package implements the published architecture
  with the adaptations documented in `docs/ADAPTATIONS.md`.
- TFN-STTF by Chen et al., Mechanical Systems and Signal Processing, 2024.
  DOI 10.1016/j.ymssp.2023.110952. The author implementation is fetched from
  https://github.com/ChenQian0618/TFN at the pinned MIT-licensed revision.
- Spectral-SVM by Saidi et al., ISA Transactions, 2015.
  DOI 10.1016/j.isatra.2014.08.007. The package implements the bispectral
  features, PCA and RBF classifier with the documented estimator choices.
