
# Local Binomial Pattern (LBiP) and Multi-Scale Local Binomial Pattern (MS-LBiP)

Local Binomial Pattern (LBiP) is a handcrafted image feature extractor based on binomial spatial weighting. Multi-Scale Local Binomial Pattern (MS-LBiP) extends the original LBiP method by incorporating multiple neighborhood scales (3 × 3, 5 × 5, 7 × 7, and 9 × 9).

This study focuses on the classification of UAV-collected plant images using the proposed lightweight MS-LBiP feature extractor and a Cubic Support Vector Machine (SVM) classifier.

The experimental framework consists of the following steps.

# 1. Data Collection and Dataset

An original dataset was created by extracting images of 17 different plant species from videos recorded using a UAV-mounted camera.

The dataset consists of 6,170 RGB images with a resolution of 1280 × 720 pixels.

The plant classes are:

**Watermelon, Corn, Pepper, Aubergine, Tomato, Wild Herb, Beans, Cucumber, Courgette, Melon, White Cabbage, Black Cabbage, Basil, Parsley, Carrot, Mint, and Strawberry.**

You can download the mini dataset (17 × 25 = 425 images), which contains 25 sample images from each plant class:

- [mini_dataset.zip](./mini_dataset.zip)
- [mini_dataset.z01](./mini_dataset.z01)

Both archive files must be downloaded before extraction.

To access the complete dataset, please contact the corresponding author.

The mini dataset is provided for demonstration purposes. The complete dataset is required to reproduce the reported experimental results.

# 2. Dataset Samples

![clip_image008](https://github.com/user-attachments/assets/3db0c03c-c7d7-40ce-95e8-90c00219dbc2)
![clip_image006](https://github.com/user-attachments/assets/4f045a65-b689-4cdd-8c16-13b289b6ba73)
![clip_image004](https://github.com/user-attachments/assets/11ac2dd4-c09a-40bb-a977-f3aeb2f16e37)
![clip_image002_0000](https://github.com/user-attachments/assets/7d45b04f-1b37-4e54-b2fc-415708225ffa)

![clip_image034](https://github.com/user-attachments/assets/04517fb3-ce98-4ed1-ab03-b6afad47cfe3)
![clip_image032](https://github.com/user-attachments/assets/f566a9c0-846c-4fc2-a7c9-b354b12a4766)
![clip_image030](https://github.com/user-attachments/assets/5be60e87-e878-46a1-a8b6-051691a5b7d4)
![clip_image028](https://github.com/user-attachments/assets/e518affb-2d09-4292-8e45-36bd73b46e03)

![clip_image026](https://github.com/user-attachments/assets/cdcccb38-b218-46ee-a33f-b344264ee008)
![clip_image024](https://github.com/user-attachments/assets/62c8923e-5343-4578-9597-10d00487af08)
![clip_image022](https://github.com/user-attachments/assets/7547c5fa-94a2-43b0-b828-60640f7ac6d1)
![clip_image020](https://github.com/user-attachments/assets/a24ecd03-006f-429a-a3f5-e6c02a746007)

![clip_image018](https://github.com/user-attachments/assets/3dbcb716-4908-4327-88a6-4d1e98b8ec38)
![clip_image016](https://github.com/user-attachments/assets/50b22efb-d154-4aa9-9f6a-2b60908efb1b)
![clip_image014](https://github.com/user-attachments/assets/7fe3bef2-76f9-4a25-a740-8f90ef8dad1e)
![clip_image012](https://github.com/user-attachments/assets/c17b344f-f589-4e85-8077-91cae600651c)
![clip_image010](https://github.com/user-attachments/assets/321c5e3b-8908-4d91-b318-2a721bb15822)

# 3. Software Requirements and Installation

The experimental implementations were developed using MATLAB R2022a.

Required toolboxes:

- Image Processing Toolbox
- Statistics and Machine Learning Toolbox
- Deep Learning Toolbox (for CNN experiments)

Clone the repository:

```bash
git clone https://github.com/irfankilic/local_binomial_pattern.git
cd local_binomial_pattern
```

Open MATLAB, navigate to the repository directory, and add the implementation files to the MATLAB search path.

```matlab
addpath(genpath(pwd));
```

Extract the dataset and update the dataset directory in the corresponding MATLAB scripts before running the experiments.

# 4. Image Grayscale Histogram

**[Histogram.m](./Histogram.m)**

MATLAB implementation for converting an RGB image into a grayscale image and extracting its 256-bin intensity histogram.

Feature dimension: **256**

![image](https://github.com/user-attachments/assets/8311a2bb-1322-48f7-af9c-0e32db8ebe7f)

![image](https://github.com/user-attachments/assets/9614cada-eb37-4629-b803-e268654a69d7)

# 5. Local Binary Pattern (LBP) + Grayscale Histogram

**[LBP_Histogram.m](./LBP_Histogram.m)**

MATLAB implementation of the conventional Local Binary Pattern feature extractor combined with grayscale histogram features.

The LBP descriptor uses eight neighboring pixels within a 3 × 3 square neighborhood.

Feature dimension: **512**

![image](https://github.com/user-attachments/assets/8311a2bb-1322-48f7-af9c-0e32db8ebe7f)

![image](https://github.com/user-attachments/assets/78f64703-b9b2-45c9-afd7-fd8de8a327e5)

# 6. Local Binomial Pattern (LBiP) + Grayscale Histogram

**[LBiP_Histogram.m](./LBiP_Histogram.m)**

MATLAB implementation of the original Local Binomial Pattern feature extractor using a fixed 9 × 9 binomial-based neighborhood weighting matrix.

The resulting LBiP histogram is combined with the grayscale intensity histogram.

Feature dimension: **512**

![image](https://github.com/user-attachments/assets/8311a2bb-1322-48f7-af9c-0e32db8ebe7f)

![image](https://github.com/user-attachments/assets/c00a3ae6-3e7b-462b-b686-c508c2de42c3)

![image](https://github.com/user-attachments/assets/457801b4-3789-4a18-8804-5d4b89d1d47f)

# 7. Multi-Scale Local Binomial Pattern (MS-LBiP) + Grayscale Histogram

**[Final_Fair_Comparison_MS_LBiP_100_Iterations.m](./Final_Fair_Comparison_MS_LBiP_100_Iterations.m)**

The proposed MS-LBiP descriptor extends the original LBiP method by generating binomial-based spatial weighting matrices at four different neighborhood scales.

| Descriptor | Neighborhood | Active neighbors | Features |
|---|---|---:|---:|
| MS3 | 3 × 3 | 4 | 256 |
| MS5 | 5 × 5 | 12 | 256 |
| MS7 | 7 × 7 | 24 | 256 |
| MS9 | 9 × 9 | 40 | 256 |

The feature extraction procedure consists of:

1. RGB-to-grayscale conversion.
2. Generation of binomial coefficients.
3. Construction of diamond-shaped neighborhoods.
4. Calculation of spatial weighting matrices.
5. Weight scaling, rounding, and adjustment.
6. Binary comparison of neighboring and central pixel intensities.
7. Calculation of weighted neighborhood responses.
8. Generation of 256-bin histograms.
9. L1 normalization, square-root transformation, and L2 normalization.
10. Concatenation of grayscale and multi-scale texture features.

Only valid center pixels are processed without boundary padding.

The weighted responses are restricted to the interval [0, 255].

The full feature vector is constructed as follows:

```matlab
X = [GrayHist MS3 MS5 MS7 MS9];
```

Feature dimension: **1280**

A reduced three-scale configuration is also available:

```matlab
Xreduced = [GrayHist MS5 MS7 MS9];
```

Feature dimension: **1024**

# 8. Grayscale Histogram + SVM

**[SVM_Histogram.m](./SVM_Histogram.m)**

Classification of grayscale histogram features using a Support Vector Machine classifier.

Feature dimension: **256**

# 9. Local Binary Pattern (LBP) + Grayscale Histogram + SVM

**[SVM_LBP.m](./SVM_LBP.m)**

Classification of combined LBP and grayscale histogram features using a Support Vector Machine classifier.

Feature dimension: **512**

# 10. Local Binomial Pattern (LBiP) + Grayscale Histogram + SVM

**[SVM_LBiP.m](./SVM_LBiP.m)**

Classification of combined original LBiP and grayscale histogram features using a Support Vector Machine classifier.

Feature dimension: **512**

# 11. MS-LBiP + Grayscale Histogram + Cubic SVM

**[Final_Fair_Comparison_MS_LBiP_100_Iterations.m](./Final_Fair_Comparison_MS_LBiP_100_Iterations.m)**

This script performs the main comparative classification experiments using the following feature representations:

- Grayscale Histogram
- LBP + Grayscale Histogram
- Original LBiP + Grayscale Histogram
- MS-LBiP + Grayscale Histogram

Run the MATLAB script:

```matlab
run('Final_Fair_Comparison_MS_LBiP_100_Iterations.m');
```

## Experimental Configuration

| Parameter | Value |
|---|---|
| Dataset size | 6,170 images |
| Number of classes | 17 |
| Image resolution | 1280 × 720 |
| Classifier | Cubic SVM |
| Polynomial order | 3 |
| Box constraint | 1 |
| Kernel scale | Automatic |
| Standardization | Enabled |
| Multiclass strategy | One-vs-one ECOC |
| Cross-validation | Stratified 10-fold |
| Number of repetitions | 100 |
| Base random seed | 2026 |
| Random generator | Mersenne Twister |

The repetition-specific random seed is defined as:

```matlab
rng(2026 + r - 1, 'twister');
```

where `r` represents the repetition index from 1 to 100.

Identical training and testing partitions are used for all handcrafted feature representations within each repetition.

No explicit class weighting or resampling is applied during SVM training.

## Output Files

- `Final_Comparison_Features.mat`
- `Final_Comparison_100Repeats_Results.mat`

The feature cache contains the grayscale histogram, LBP, original LBiP, and four MS-LBiP scale-specific feature representations.

The experimental results file contains classification metrics, confusion matrices, and saved cross-validation partitions.

# 12. Multi-Scale Ablation Study

**[MS_LBiP_15Scale_Ablation_100_Iterations.m](./MS_LBiP_15Scale_Ablation_100_Iterations.m)**

MATLAB implementation for evaluating all 15 non-empty combinations of the four MS-LBiP neighborhood scales.

The grayscale histogram is included in every configuration.

| Configuration type | Combinations | Feature dimension |
|---|---:|---:|
| Single-scale | 4 | 512 |
| Two-scale | 6 | 768 |
| Three-scale | 4 | 1024 |
| Four-scale | 1 | 1280 |

The complete ablation analysis includes:

- Classification performance of all 15 combinations.
- Leave-one-scale-out analysis.
- Paired Wilcoxon signed-rank tests.
- Bootstrap confidence intervals.
- Feature dimensionality comparisons.

The reduced three-scale configuration (MS5 + MS7 + MS9) provides a practical alternative to the full four-scale configuration.

The previously generated feature cache is required before running this experiment.

```matlab
run('MS_LBiP_15Scale_Ablation_100_Iterations.m');
```

# 13. Confusion Matrix and Class-Wise Performance Analysis

**[Confusion_Matrix_Medium_Font_Bold.m](./Confusion_Matrix_Medium_Font_Bold.m)**

MATLAB implementation for generating confusion matrices and class-wise performance results from the saved 100 repeated cross-validation experiments.

```matlab
run('Confusion_Matrix_Medium_Font_Bold.m');
```

The script generates:

- Mean confusion matrices.
- Row-normalized confusion matrices.
- Integer-valued confusion matrices.
- Class-wise recall values.
- High-resolution PNG and PDF figures.

The final confusion matrices represent the average of 100 repetitions rather than a single cross-validation experiment.

Integer-valued visualization matrices are generated using the largest remainder method to preserve class-specific sample counts.

Class-wise precision, recall, F1-score, and balanced accuracy should be calculated using the original unrounded mean confusion matrices.

```matlab
T = readtable( ...
    'CM_MS_LBiP_Histogram_Mean_6170Samples.csv');

C = table2array(T(:,2:end));

TP = diag(C);
FP = sum(C,1)' - TP;
FN = sum(C,2) - TP;

Precision = TP ./ (TP + FP + eps);
Recall = TP ./ (TP + FN + eps);

F1 = 2 .* Precision .* Recall ./ ...
    (Precision + Recall + eps);

BalancedAccuracy = mean(Recall) * 100;

Class = string(T.TrueClass);
Samples = sum(C,2);

ClassPerformance = table( ...
    Class, Samples, ...
    100*Precision, 100*Recall, 100*F1, ...
    'VariableNames', ...
    {'Class','Samples','Precision','Recall','F1'});

disp(ClassPerformance);
disp(BalancedAccuracy);
```

# 14. Corrected Statistical Significance Analysis

**[Corrected_Repeated_CV_Test.m](./Corrected_Repeated_CV_Test.m)**

MATLAB implementation of the corrected repeated cross-validation t-test based on the Nadeau–Bengio correction.

The analysis approximately accounts for statistical dependence arising from overlapping cross-validation partitions.

The statistical evaluation includes:

- 1,000 paired fold-level accuracy differences.
- Corrected standard errors.
- Corrected 95% confidence intervals.
- Corrected t-statistics.
- Holm-adjusted p-values.
- Reproducibility analysis.

The original feature cache and saved cross-validation partitions are required.

```matlab
run('Corrected_Repeated_CV_Test.m');
```

# 15. Feature Extraction Optimization

**[MSLBiP_ThreeVersions_FairBenchmark_R2022a.m](./MSLBiP_ThreeVersions_FairBenchmark_R2022a.m)**

MATLAB implementation for comparing three MS-LBiP feature extraction versions:

- V1: Original implementation.
- V2: Vectorized double-precision implementation.
- V3: Optimized integer-based implementation.

The optimized version uses integer-based response accumulation and precomputed spatial weights.

The benchmark evaluates feature extraction time, speedup, and numerical feature equivalence.

```matlab
MSLBiP_ThreeVersions_FairBenchmark_R2022a
```

# 16. Computational Efficiency and Inference Analysis

**[AllMethods_TimeMemory_Benchmark_R2022a.m](./AllMethods_TimeMemory_Benchmark_R2022a.m)**

MATLAB implementation for comparing the computational requirements of handcrafted feature extraction methods and different MS-LBiP scale configurations.

The evaluation includes:

- Image reading time.
- Feature extraction time.
- SVM inference time.
- End-to-end processing time.
- Processing throughput.
- Feature vector storage.
- Batch feature storage.
- Serialized model file size.

## Hardware and Experimental Configuration

| Parameter | Value |
|---|---|
| Processor | Intel Core i7-10700 |
| Execution environment | Desktop CPU |
| MATLAB version | R2022a |
| Computational thread limit | 8 |
| Training images | 5,553 |
| Test images | 617 |
| Batch size | 32 |
| Image resolution | 1280 × 720 |

The same test partition is used for all compared methods.

Feature storage and serialized model file sizes do not represent peak runtime memory consumption.

# 17. Comparison with Lightweight CNN Models

**[CNN_MobileNetV2_EfficientNetB0_10Epoch_10Fold_CPU_4or8_R2022a.m](./CNN_MobileNetV2_EfficientNetB0_10Epoch_10Fold_CPU_4or8_R2022a.m)**

MATLAB implementation for comparing MS-LBiP with two lightweight CNN architectures:

- MobileNetV2
- EfficientNet-B0

## CNN Training Configuration

| Parameter | Value |
|---|---|
| Pretraining | ImageNet |
| Optimizer | Adam |
| Maximum epochs | 10 |
| Mini-batch size | 32 |
| Initial learning rate | 0.0001 |
| Cross-validation | 10-fold |
| Number of classes | 17 |
| Execution environment | CPU |

Required pretrained network files:

- `mobilenetv2_pretrained.mat`
- `efficientnetb0_pretrained.mat`

Each fold is initialized independently from the original pretrained network.

The CNN evaluation uses the first repetition of the saved cross-validation partitions.

**[CNN_Trained_617_EndToEnd_R2022a.m](./CNN_Trained_617_EndToEnd_R2022a.m)**

MATLAB implementation for measuring end-to-end CNN inference performance using the same 617 test images employed in the handcrafted feature benchmarking experiments.

# 18. Potential Data Leakage Analysis

**[pHash_Leakage_Audit_R2022a.m](./pHash_Leakage_Audit_R2022a.m)**

MATLAB implementation for investigating potential image similarities between training and testing partitions.

The analysis uses 64-bit DCT-based perceptual hashing (pHash) and Hamming distance thresholds of 0, 4, 8, and 12.

The evaluation includes:

- Candidate similar-image pairs.
- Within-class image similarities.
- Cross-class image similarities.
- Potential training-test exposure.
- Exposure statistics across 100 repetitions.

The original saved cross-validation partitions are reused.

Perceptual hashing identifies potential image similarities but does not guarantee sample independence.

# 19. Experimental Execution Order

To reproduce the experimental workflow, execute the implementations in the following order.

| Step | MATLAB implementation | Purpose |
|---:|---|---|
| 1 | Final_Fair_Comparison_MS_LBiP_100_Iterations.m | Feature extraction and main classification |
| 2 | MS_LBiP_15Scale_Ablation_100_Iterations.m | Complete scale ablation |
| 3 | Confusion_Matrix_Medium_Font_Bold.m | Confusion matrix analysis |
| 4 | Corrected_Repeated_CV_Test.m | Corrected statistical analysis |
| 5 | MSLBiP_ThreeVersions_FairBenchmark_R2022a.m | Feature extraction optimization |
| 6 | AllMethods_TimeMemory_Benchmark_R2022a.m | Computational benchmarking |
| 7 | CNN_MobileNetV2_EfficientNetB0_10Epoch_10Fold_CPU_4or8_R2022a.m | CNN training and evaluation |
| 8 | CNN_Trained_617_EndToEnd_R2022a.m | CNN inference benchmarking |
| 9 | pHash_Leakage_Audit_R2022a.m | Potential data leakage analysis |

The feature cache and saved cross-validation partitions generated in Step 1 must be retained for subsequent experiments.

# 20. Results

## 20.1. Main Classification Results

The following results were obtained using 100 repetitions of stratified 10-fold cross-validation.

| Method | Feature dimension | Mean Accuracy (%) |
|---|---:|---:|
| Grayscale Histogram | 256 | 80.69 |
| LBP + Histogram | 512 | 94.36 |
| Original LBiP + Histogram | 512 | 96.11 |
| MS-LBiP + Histogram | 1280 | 96.99 |

## 20.2. Computational Efficiency Results

The following results were obtained using the same 617 test images in a desktop CPU environment.

| Method | Features | Accuracy (%) | End-to-end time (ms/image) | Throughput (images/s) |
|---|---:|---:|---:|---:|
| Histogram | 256 | 80.88 | 12.719 | 78.623 |
| LBP + Histogram | 512 | 96.27 | 22.915 | 43.639 |
| Original LBiP + Histogram | 512 | 97.89 | 48.742 | 20.516 |
| MS5 + MS9 + Histogram | 768 | 98.54 | 61.876 | 16.161 |
| MS5 + MS7 + MS9 + Histogram | 1024 | 98.22 | 83.830 | 11.929 |
| Full MS-LBiP + Histogram | 1280 | 98.22 | 88.791 | 11.262 |
| MobileNetV2 | — | 99.19 | 98.593 | 10.143 |
| EfficientNet-B0 | — | 99.51 | 91.219 | 10.963 |

These results represent a single matched test partition and should not be confused with the 100-repetition classification results.

## 20.3. Feature Extraction Optimization Results

| Implementation | Feature extraction time (ms/image) |
|---|---:|
| V1 - Original | 444.329 |
| V2 - Vectorized | 319.751 |
| V3 - Optimized | 71.791 |

The optimized implementation achieved approximately 6.19× speedup compared with the original implementation, without changing the extracted feature values in the benchmark.

## 20.4. Corrected Statistical Analysis

| Comparison | Accuracy improvement (pp) | Corrected 95% CI (pp) |
|---|---:|---|
| MS-LBiP vs. Histogram | 16.2807 | [15.2157, 17.3457] |
| MS-LBiP vs. LBP | 2.6190 | [2.1127, 3.1252] |
| MS-LBiP vs. Original LBiP | 0.8809 | [0.5239, 1.2378] |

The corrected statistical analysis supports the performance improvements of MS-LBiP over the baseline descriptors under the investigated evaluation protocol.

# 21. Reproducibility

To reproduce the reported results:

- Use the complete 6,170-image dataset.
- Preserve the original class labels and image ordering.
- Use the same MATLAB version and compatible toolboxes.
- Preserve the random seed settings.
- Reuse the saved cross-validation partitions.
- Use identical classifier configurations.
- Retain the original MAT and CSV output files.
- Regenerate cached features whenever the dataset or feature extraction implementation changes.

Minor numerical differences may arise from stochastic kernel-scale estimation, separate experimental runs, and differences in software or hardware environments.

# 22. Limitations and Future Work

The reported results are restricted to the dataset and experimental conditions investigated in this study.

Future work will include:

- Independent UAV dataset validation.
- Plant-level and flight-level group-based evaluation.
- Controlled image degradation experiments.
- Plant-only and background-only classification experiments.
- Alternative spatial weighting strategies.
- Comparisons with existing multi-scale and cross-scale LBP descriptors.
- Alternative classifiers.
- Dynamic and peak memory profiling.
- Embedded hardware and onboard UAV evaluation.

The desktop CPU benchmarks do not establish real-time onboard UAV deployment feasibility.

# 23. Citation

If you use the LBiP or MS-LBiP implementations in your research, please cite the corresponding research publication.

# 24. Contact

For questions about the MATLAB implementations, experimental results, or access to the complete dataset, please contact the corresponding author or open an issue in this repository.


