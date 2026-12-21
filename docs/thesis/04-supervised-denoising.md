# 4 Supervised Denoising Experiments

## 4.1 Task Formulation

### Overview

The objective of this project revolves around the investigation of diffusion models for image generation and restoration tasks. However, the training of diffusion models is well known to be computationally expensive, requiring extensive graphical processing unit (GPU) resources and prolonged training times due to the sequential nature of the denoising steps. As a result, to enable a more rapid and controlled exploration of model architectures and configurations, a preliminary investigation was conducted on a supervised denoising task. This auxiliary task serves as a proxy to the full diffusion modelling problem, allowing for faster iterations and more efficient utilization of computational resources.

The supervised denoising task shares strong conceptual similarities with the denoising sub-task within diffusion models. In diffusion models, data is progressively corrupted by noise following a predefined noise schedule, and the model learns to reverse this corruption at each step. To closely mirror the conditions encountered in diffusion training, the same sigmoid noise schedule employed in the diffusion experiments was adopted here, with $T = 1000$ timesteps. By maintaining consistency in the noise scheduling, the supervise denoising task provides insights into the behaviour and capabilities of various denoising architectures under conditions that approximate those in the full diffusion setting.

### Objectives

In this section, the goal is to compare the performance of conventional UNet-based denoisers with alternative architectures that incorporate lifting steps, referred to hereafter as *Lifting Denoisers*. Two UNet models were considered: a large-scale UNet comprising approximately 35 million parameters, and a smaller variant with approximately 2 million parameters. The smaller UNet was specifically selected to provide a fair parameter count comparison with the Lifting Denoisers, which typically fall within the same order of magnitude in terms of model size.

Within the Lifting Denoisers family, a series of controlled experiments were performed to systematically evaluate the influence of several architectural variations, including:

- **Operator Selection**: DCT, decimated Haar wavelet transform, and stationary Haar wavelet transform were each used to decompose the input data into lowpass and detail components before denoising.

- **Number of Detail Channels**: The dimensionality of the detail representation was varied to assess its impact on denoising efficacy.

- **Presence of Lifting Step**: Lifting Denoisers were compared with denoisers without any lifting steps. That is, the model had only a split-merge operator followed by the CLISTA denoising network. This was used to assess the importance of the lifting steps in the Lifting Denoiser.

- **Lifting Step Configurations**: Two distinct designs for the lifting steps were explored, namely the original PUNet in WINNet, and the RevNet with FiLM conditioning.

- **Detail Denoising Modules**: For denoising the high-frequency components, both CLISTA modules and compact UNet architectures were evaluated.

### Dataset

All supervised denoising models were trained on the CIFAR-10 dataset, which provides an established benchmark for image denoising tasks. Many different configurations of the Lifting Denoiser were evaluated. The best performing ones were evaluated one final time on the FashionMNIST dataset, before they were trained as diffusion models on the FashionMNIST dataset.

## 4.2 Baseline and Variants

In order to systematically investigate the supervised denoising task, a broad set of models was trained and evaluated. The design of experimental models allows for multiple axes of comparison, aimed at disentangling the effects of model capacity, architectural design choices, and operator selection.

### 4.2.1 UNet Baselines

Two conventional UNet models were employed to serve as baseline references:

- UNet-Large (35M parameters): Configured with 64 base channels, this model represents a high-capacity denoiser, commonly used in many diffusion model implementations.

- UNet-Small (2M parameters): Configured with 16 base channels, this model maintains a similar parameter count to the lifting based models, providing a more direct size-controlled baseline for comparison.

Both UNet models follow a conventional encoder-decoder structure with skip connections, spatial downsampling and upsampling, and channel-wise feature expansions typical for diffusion models. Time-step conditioning is implemented using FiLM-style modulation layers that inject information about the noise level $\sigma$ at each stage.

### 4.2.2 Split-Merge Denoisers without Lifting

To assess the efficacy of the split-merge architecture alone, without any lifting steps, several models were trained with fixed transformations and CLISTA based denoisers acting on the detail coefficients:

- DCT with 144 Detail Channels and 4 RevNet Lifting Steps.
- DCT with 9 Detail Channels and 4 RevNet Lifting Steps.
- Decimated Haar with 9 Detail Channels and 4 RevNet Lifting Steps.
- Stationary Haar with 9 Detail Channels and 4 RevNet Lifting Steps.

### 4.2.3 Lifting Denoisers

#### RevNet-Based Lifting

To explore the benefit of learned lifting steps, several models were trained using invertible RevNet blocks for the lifting operations:

- DCT with 144 Detail Channels and 4 RevNet Lifting Steps.
- DCT with 9 Detail Channels and 4 RevNet Lifting Steps.
- Decimated Haar with 9 Detail Channels and 4 RevNet Lifting Steps.
- Stationary Haar with 9 Detail Channels and 4 RevNet Lifting Steps.

#### Predict/Update Lifting

In addition to RevNet-based lifting, models using traditional Predict/Update lifting networks were trained:

- DCT with 9 Detail Channels and 4 Predict/Update Lifting Steps.
- Decimated Haar with 9 Detail Channels and 4 Predict/Update Lifting Steps.

#### Detail Denoiser

To assess the sensitivity of lifting denoisers to the choice of network applied to detail components, one model replaced CLISTA with a compact UNet:

- Stationary Haar with 9 Detail Channels, 4 RevNet Lifting Steps, and UNet Detail Denoiser.

## 4.3 Training Details

All models described in the previous section were trained under a standardized training protocol to ensure a fair comparison across architectures and variants. The Adam optimizer was employed for all training runs, with a fixed learning rate of $1 \times 10^{-4}$. Each model was trained for a total of 20 epochs.

The supervised denoising models were trained and evaluated on two benchmark datasets: CIFAR-10 and FashionMNIST. Both datasets consist of 50,000 training images and 10,000 test images, allowing for consistent dataset sizes across experiments. The use of these two datasets enables the evaluation of model performance across both natural and structured image domains.

All training runs utilized the same data partitions and noise schedule (sigmoid noise schedule with $T = 1000$) to ensure that observed performance differences are attributable solely to model architecture and parameterization choices, rather than differences in training data or corruption processes.

## 4.4 Evaluation Metrics

To comprehensively assess the denoising performance of the various models, both quantitative and qualitative evaluation protocols were employed.

During training, model performance was monitored using the mean squared error (MSE) on both the training and validation sets. This allowed for early detection of convergence behavior and overfitting trends across different architectures. The time taken per epoch was recorded as well so that the resources taken to train each model could be compared.

Upon completion of training, a more detailed quantitative evaluation was performed. For each trained model, denoising accuracy was measured at multiple representative timesteps from the noise schedule: $t \in \{0, 50, 100, 250, 500, 750, 999\}$. At each selected timestep, the following metrics were computed on the test dataset:

- Mean Squared Error (MSE): The primary loss function used during training, measuring pixel-wise reconstruction error.

- Peak Signal-to-Noise Ratio (PSNR): A logarithmic metric that quantifies the ratio between the maximum possible signal value and the power of the reconstruction error.

- Structural Similarity Index (SSIM): A perceptual quality metric that accounts for luminance, contrast, and structural similarity between the ground truth and the denoised images.

These multiple evaluation points across the noise schedule allow for analyzing model robustness across varying noise levels, which is highly relevant to downstream diffusion model applications.

In addition to quantitative metrics, visual inspection was performed by plotting example noisy inputs alongside their corresponding denoised outputs for selected models. This qualitative analysis complements the numerical evaluations, enabling readers to directly observe visual differences in denoising quality, preservation of fine structures, and potential artifacts introduced by different model variants.

By combining both quantitative and qualitative assessments, this evaluation framework provides a comprehensive understanding of the trade-offs and strengths of the various supervised denoising architectures.

## 4.5 Results and Discussion

### 4.5.1 Effect of Detail Channel Capacity

The results presented in Figure 4.1 demonstrate a clear advantage of using 9 detailed channels in conjunction with RevNet-based lifting steps. This configuration consistently achieved the highest PSNR and SSIM scores across all noise levels, outperforming all other model variants. In particular, it significantly outperformed its counterpart with no lifting steps and 9 detailed channels, where the latter exhibited poor denoising capability with PSNR values consistently below 12 dB across all evaluated noise levels. These results suggest that the introduction of lifting steps is critical for effective feature extraction and reconstruction when using a limited number of detail channels.

In contrast, the results for models with 144 detailed channels reveal a divergent trend. The variant with no lifting steps substantially outperformed the corresponding model with RevNet lifting steps, achieving a PSNR of 22.69 dB compared to only 16.63 dB for the lifting-based model at a representative noise level of $\sigma = 0.218$. This performance gap may indicate that the lifting architecture, particularly the RevNet-based lifting, struggles to effectively process a high-dimensional detail representation. One possible explanation is that the lifting blocks are less effective when the dimensionality of the detailed representation is excessively high relative to the coarse component (144 detail channels versus 3 coarse channels), potentially exceeding their capacity to model the complex relationships between components. Conversely, the no-lifting variant may benefit from the increased detail capacity by providing the CLISTA denoiser with richer input features, since its input dimensionality directly matches the number of detail channels.

> **Figure 4.1.** Comparison of models with 4 RevNet lifting steps vs. no lifting steps, and models with 144 detailed channels vs. 9 detailed channels. (a) PSNR against noise level $\sigma$; (b) SSIM against noise level $\sigma$.  *(figure omitted; see the PDF)*

The qualitative visualizations in Figure 4.2 further corroborate these quantitative findings. The RevNet lifting model with 9 detailed channels produced visually superior reconstructions, exhibiting clean and artifact-free images. This was followed by the no-lifting model with 144 detailed channels, which, despite some minor artifacts, still retained reasonable visual fidelity. In contrast, both the lifting model with 144 detail channels and the no-lifting model with 9 detail channels performed poorly, producing reconstructions with severe artifacts that often rendered the images unrecognizable.

> **Figure 4.2.** Comparison of denoised images from models with 4 RevNet lifting steps vs. no lifting steps, and models with 144 detailed channels vs. 9 detailed channels.  *(figure omitted; see the PDF)*

### 4.5.2 Effect of Lifting Steps: Lifting vs. No Lifting

Further analysis of the 9-detail channel configurations (3 coarse and 9 detailed channels) consistently demonstrated that models incorporating 4 RevNet lifting steps outperformed their no-lifting counterparts across all split-merge operators. As illustrated in Figure 4.3, the top-performing models across the board utilized lifting steps, regardless of the choice of DCT, decimated Haar, or stationary Haar operators. This highlights the robustness of the lifting architecture when the dimensionality of the detailed representation is appropriately balanced relative to the coarse component.

The qualitative comparisons presented in Figure 4.4 align with these observations. Models with lifting steps generally produced high-quality reconstructions, while among the no-lifting models, only the stationary Haar variant exhibited acceptable visual performance. The no-lifting models utilizing DCT and decimated Haar operators, on the other hand, exhibited substantial degradation. In particular, the decimated Haar model produced noisy and low-resolution reconstructions, whereas the DCT model often generated severely corrupted images dominated by pronounced artifacts.

### 4.5.3 Effect of Split-Merge Operator

The choice of split-merge operator was found to have a substantial impact on denoising performance. As illustrated in Figure 4.3a, among the models with lifting steps, the stationary wavelet transform (SWT) achieved superior performance across all noise levels, followed by the DCT, and then the DWT. These results suggest that the stationary Haar transform produces a more informative and stable decomposition of the input signal into coarse and detail components, which facilitates more effective downstream denoising.

A plausible explanation for the superior performance of the stationary Haar transform is its redundancy and shift-invariance properties. Unlike the decimated Haar transform, which subsamples the spatial resolution by a factor of two (reducing $32 \times 32$ images to $16 \times 16$), the stationary Haar transform preserves the original spatial dimensions, maintaining full-resolution feature maps at every scale. This allows the detail and coarse channels to retain spatial alignment and richer structural information, making it easier for subsequent denoising stages to model both fine- and large-scale variations in the corrupted signal. In contrast, the loss of spatial resolution in the decimated Haar transform may impair the model's ability to capture high-frequency details and spatial correlations, particularly under high noise levels. While the smaller spatial size of the decimated Haar coefficients offers faster training times (Table 4.1), this computational efficiency comes at the cost of degraded denoising quality.

> **Figure 4.3.** Comparison of models with 4 RevNet lifting steps vs. no lifting steps, and various choices of split-merge operators. (a) PSNR against noise level $\sigma$; (b) SSIM against noise level $\sigma$.  *(figure omitted; see the PDF)*

The behavior of the denoisers without lifting steps is further clarified by examining both PSNR and SSIM curves in Figure 4.3. At very low noise levels ($\sigma = 0.050$, corresponding to $t = 0$), the decimated Haar transform briefly matches the performance of the lifting-based models. This suggests that the DWT can effectively disentangle coarse and detail components when the signal is only mildly perturbed. However, as the noise level increases, its performance deteriorates rapidly. This decline indicates that the DWT's aggressive downsampling results in a loss of fine-grained information that becomes increasingly critical for accurate reconstruction at higher corruption levels. In contrast, the SWT maintains stable performance across all evaluated noise levels, making it a more robust operator for general denoising tasks. Given its consistent performance advantages, the stationary Haar transform will serve as the default operator in subsequent experiments.

> **Figure 4.4.** Comparison of denoised images from models with 4 RevNet lifting steps vs. no lifting steps, and various choices of split-merge operators.  *(figure omitted; see the PDF)*

The qualitative reconstructions presented in Figure 4.4 further corroborate these findings. Models employing lifting steps produced high-quality denoised images with minimal artifacts across all operators. Among the no-lifting variants, the stationary Haar model again demonstrated competitive visual quality, producing images comparable to those generated by models with lifting steps, though with some reduction in sharpness and fine detail. Conversely, the decimated Haar model struggled to fully remove noise artifacts, yielding images with residual noise. The DCT model without lifting frequently produced severe reconstruction artifacts, including unnatural textures and structural distortions, especially at higher noise levels. These qualitative differences further underscore the importance of selecting an appropriate split-merge operator to ensure the stability and effectiveness of the downstream denoising process.

### 4.5.4 Comparison of Lifting Architectures

The comparison between the two lifting architectures---RevNet-based lifting with FiLM conditioning and Predict/Update lifting (PUNet) with soft-thresholding---revealed a consistent and significant advantage for the RevNet approach. As shown in Figure 4.5, across all evaluated noise levels, models employing RevNet lifting achieved markedly higher PSNR and SSIM scores compared to their PUNet counterparts. This suggests that RevNet-based lifting is more effective at capturing the complex dependencies between the coarse and detailed components introduced by the split-merge operators.

One possible explanation for this performance gap lies in the conditioning mechanisms used in the two architectures. While soft-thresholding provides a simple form of conditional non-linearity, its representational capacity may be insufficient to capture the intricate transformations needed to effectively manipulate the high-dimensional feature spaces encountered in image denoising. In contrast, FiLM conditioning employed in the RevNet architecture allows for feature-wise modulation of activations, offering a richer and more flexible conditioning mechanism that can better adapt the model to varying noise levels and input statistics. This increased expressivity appears to translate into more accurate denoising across a broad range of corruption levels.

> **Figure 4.5.** Comparison of models with Predict/Update lifting (soft-threshold conditioning) vs. RevNet lifting (FiLM conditioning). (a) PSNR against noise level $\sigma$; (b) SSIM against noise level $\sigma$.  *(figure omitted; see the PDF)*

Beyond superior denoising performance, the RevNet architecture also demonstrated notable advantages in training stability and computational efficiency. As summarized in Table 4.1, models incorporating PUNet lifting consistently required approximately twice as long to complete training compared to their RevNet-based counterparts. For instance, when using the DCT operator, PUNet models required 581 seconds per epoch, while RevNet models completed an epoch in 221 seconds. Similarly, with the Haar DWT operator, PUNet models took 96 seconds versus 44 seconds for RevNet models. These training time differences suggest that the computational complexity introduced by PUNet may limit its practicality for larger-scale training or deployment.

> **Figure 4.6.** Comparison of training curves for a model using different lifting networks. In both cases 4 lifting steps were used, with the DWT split-merge operator and CLISTA denoiser. (a) PUNet training curve; (b) RevNet training curve.  *(figure omitted; see the PDF)*

Furthermore, training dynamics differed substantially between the two architectures, as illustrated in Figure 4.6. The training curves for PUNet models displayed significant instability, characterized by frequent spikes and occasional divergence. Such behavior may indicate sensitivity to optimization hyperparameters, poor gradient flow, or numerical instability within the lifting steps. In contrast, the RevNet-based models exhibited smooth and stable convergence, with steadily decreasing loss and no significant fluctuations. Stable and monotonic training curves are generally desirable in deep learning as they reflect well-conditioned gradients, improved reproducibility, and greater ease of hyperparameter tuning.

The qualitative results presented in Figure 4.7 further reinforce these findings. Models using RevNet lifting consistently produced high-quality reconstructions that were largely free from visible noise and artifacts, preserving both global structure and fine details. Conversely, PUNet models exhibited noticeable residual noise in the reconstructed images, with the DCT variant performing particularly poorly. The DCT-PUNet combination often produced heavy artifacts and corrupted textures, while the DWT-PUNet variant fared slightly better but still failed to achieve artifact-free reconstructions. These results underscore the importance of selecting both an expressive lifting architecture and a compatible conditioning mechanism to ensure robust denoising performance.

### 4.5.5 Comparison of Detailed Denoisers

In this experiment, the impact of the architecture used for denoising the detailed components was investigated by comparing CLISTA modules against compact UNet architectures. Both models demonstrated comparable denoising performance across all evaluated noise levels. As illustrated in Figure 4.8, the PSNR and SSIM curves for the CLISTA and UNet variants are nearly indistinguishable, indicating that both architectures are equally effective in reconstructing fine-scale image features under the tested conditions.

> **Figure 4.7.** Comparison of denoised images from models with Predict/Update lifting (soft-threshold conditioning) vs. RevNet lifting (FiLM conditioning).  *(figure omitted; see the PDF)*

One notable distinction between the two lies in their model complexity. The CLISTA module, being a significantly more lightweight architecture, contains approximately 1 million parameters, whereas the compact UNet variant used for detail denoising comprises roughly 3 million parameters. Despite the substantial difference in parameter count, the additional capacity of the UNet does not appear to translate into a meaningful advantage in denoising performance. This suggests that the task of denoising detail coefficients, once appropriately separated via the split-merge and lifting operations, may not require highly expressive networks and can be effectively handled by relatively simple models such as CLISTA.

Qualitative comparisons, as shown in Figure 4.9, are consistent with the quantitative findings. Both the CLISTA- and UNet-based detail denoisers produced high-quality reconstructions that had minimal noise artifacts, preserved fine textures, and maintained overall image fidelity. No visually discernible differences were observed between the two methods, further supporting the conclusion that CLISTA offers a highly parameter-efficient alternative to UNet for this subtask.

Taken together, these results indicate that when combined with effective split-merge and lifting architectures, lightweight models such as CLISTA are sufficient for detail denoising, offering a favorable trade-off between computational cost and denoising quality.

> **Figure 4.8.** Comparison between lifting denoisers with CLISTA and UNet detailed denoiser, as well as comparison between lifting denoisers and UNets. (a) PSNR against noise level $\sigma$; (b) SSIM against noise level $\sigma$.  *(figure omitted; see the PDF)*

> **Figure 4.9.** Comparison of denoised images between lifting denoisers with CLISTA and UNet detailed denoiser, as well as comparison between lifting denoisers and UNets.  *(figure omitted; see the PDF)*

#### Comparison to UNet Baselines

The best performing lifting denoisers were benchmarked directly against the baseline UNet architectures to assess their competitiveness relative to standard convolutional denoisers. The lifting denoiser configuration utilizing RevNet-based lifting steps and the SWT split-merge operator consistently yielded the strongest performance among the lifting-based models. Two variants of this lifting denoiser were evaluated, differing only in the architecture employed for the detail denoising sub-network: one using the lightweight CLISTA module, and the other employing a compact UNet architecture. Notably, the compact UNet used within the lifting denoiser shares the same design and parameterization as the standalone UNet-Small model with approximately 2 million parameters, enabling a direct comparison at matched model sizes.

Quantitative results, presented in Figure 4.8, show that both lifting denoisers achieved performance closely matching that of the UNet baselines across the full range of evaluated noise levels. At lower noise levels ($\sigma = 0.050$ corresponding to $t = 0$), both lifting models slightly outperformed UNet-Small and approached the performance of the high-capacity UNet-Large model. As the noise level increased, the UNet-Large model (35M parameters) consistently outperformed all other models, benefiting from its significantly greater representational capacity. However, across moderate to high noise levels, the lifting models and UNet-Small remained highly competitive with one another, exhibiting nearly identical PSNR and SSIM scores.

Qualitative results in Figure 4.9 are consistent with the quantitative findings. All models produced high-quality denoised images that preserved global structure and fine detail. Images produced by the UNet-Large model were typically the cleanest, with minimal visible noise or artifacts even at high noise levels. In contrast, minor residual noise artifacts were occasionally observed in the outputs of UNet-Small and both lifting denoiser variants. Importantly, no substantial qualitative degradation was observed for the lifting models relative to UNet-Small, suggesting that the lifting-based architecture is capable of achieving similar perceptual quality at comparable parameter budgets.

Taken together, these results demonstrate that lifting-based denoisers, when combined with an appropriate split-merge operator and expressive lifting steps, can match the performance of traditional UNet architectures while offering a more interpretable and structured modeling framework. Moreover, the competitive performance of the CLISTA-based lifting variant further underscores the potential for parameter-efficient designs in supervised denoising tasks.

**Table 4.1.** Summary of models trained and evaluated on the CIFAR-10 supervised denoising task. $D$ is the number of detailed channels, $M$ is the number of lifting steps, $t$ is the time taken per training epoch, and the PSNR was measured on the validation set at a noise level of $\sigma = 0.218$.

| # Params | Split-Merge | $D$ | $M$ | Lifting Type | Denoiser | $t$ (s) | PSNR (dB) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 700k | DCT | 144 | 0 | - | CLISTA | 104 | 22.69 |
| 170k | DCT | 9 | 0 | - | CLISTA | 46 | 11.10 |
| 170k | Haar DWT | 9 | 0 | - | CLISTA | 9 | 19.11 |
| 170k | Haar SWT | 9 | 0 | - | CLISTA | 46 | 22.40 |
| 3.42M | DCT | 144 | 4 | RevNet | CLISTA | 364 | 16.63 |
| 1.60M | DCT | 9 | 4 | RevNet | CLISTA | 221 | 23.49 |
| 2.66M | DCT | 9 | 4 | PUNet | CLISTA | 581 | 15.24 |
| 1.60M | Haar DWT | 9 | 4 | RevNet | CLISTA | 44 | 23.30 |
| 2.66M | Haar DWT | 9 | 4 | PUNet | CLISTA | 96 | 18.21 |
| 1.60M | Haar SWT | 9 | 4 | RevNet | CLISTA | 223 | 24.00 |
| 3.88M | Haar SWT | 9 | 4 | RevNet | UNet | 217 | 23.94 |
