# Raw data preparation
Obtain the public releases separately and respect their licenses. Extract data
under a dataset-specific raw root. Keep KAIST's vibration ZIP and PHM's
individual recording ZIPs intact. The converter recursively finds filenames
from `configs/raw/<dataset>.json`; ambiguous matches fail.

| Dataset | Native rate | Selected input | Source |
|---|---:|---|---|
| Paderborn | 64000 Hz | vibration_1, first 4 s | doi:10.36001/phme.2016.v3i1.1577 |
| CWRU | 48000 Hz | Recorded drive-end MAT variable | https://engineering.case.edu/bearingdatacenter/download-data-file |
| KAIST | 25600 Hz | Signal.y_values.values[:,0] | https://data.mendeley.com/datasets/ztmf3m7h5x/6 |
| UORED | 42000 Hz | Acceleration, MAT column 0 | https://data.mendeley.com/datasets/y2px5tg92h/5 |
| HUST | 51200 Hz | MAT data variable | https://data.mendeley.com/datasets/cbv7jyx4p9/3 |
| Ottawa | 200000 Hz | MAT Channel_1 | https://data.mendeley.com/datasets/v43hmbwxpm/2 |
| MCC5 | 12800 Hz | CSV gearbox_vibration_x | https://data.mendeley.com/datasets/p92gj2732w/2 |
| PHM2009 | 200000/3 Hz | First TXT column | https://github.com/mingzhangPHD/Supplementary-Dataset |

PHM requires the expanded labelled archive with names such as
`helical 1_30hz_High_1.zip`, and the member specified in the raw map. The
challenge's unlabelled test archive is not interchangeable. Labels represent
14 configuration/case classes, not independent fault-location labels.
The labelled mirror revision used is `10a5e62dab2a00e8dbbe82423af8fa30e12aee65`;
recording ZIPs are under `PHM2009 Gearbox/PHM_Society_2009_Competition_Expanded_txt`.

Use the README preparation command with the desired manifest and raw map.
All MCC5 budgets share `configs/raw/mcc5.json`. PHM uses
`configs/manifests/phm2009.json`. Only referenced recordings are converted.
Supports are read from frozen manifests, never resampled or regenerated.

Prepared outputs are 1D float32 NPY recordings at 64 kHz. For the five bearing
datasets other than Paderborn: remove the full-record mean in float64, then
polyphase resample with linear boundary extension. Paderborn is already 64 kHz.
MCC5 and PHM retain their original float32 polyphase/default-boundary conversion
without full-record centering. Window centering and RMS normalization then use
the backend in the manifest. These choices preserve the actual campaigns.

Known source/member hashes, finite values, required lengths and safe output
paths are checked. The preparation ledger records source/output hashes and
allows verified conversions to be reused. Upsampling adds no native frequency
information. No RPM/load/temperature enters the model.

One source recording per dataset was compared to the original cache (see
`preparation_checks.json`): seven match exactly; UORED has a one-float32-step
difference at one sample. This check does not audit every raw recording.
Evaluation prefixes: Paderborn 14 windows; CWRU/KAIST 23; UORED/Ottawa 35;
HUST 7. MCC5/PHM use all complete windows, as specified in their manifests.
