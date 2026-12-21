# 5 Diffusion Experiments

## 5.1 Task Formulation

In this evaluation, we investigate the performance of various neural network architectures within the denoising diffusion probabilistic model (DDPM) framework. The primary objective is to assess the denoising capability of both conventional and lifting-based architectures when integrated into the iterative diffusion process.

The models selected for this study are the best-performing architectures identified in the preceding analysis. These include two UNet-based models UNet-Small (2M) and UNet-Large (35M) --- which serve as strong baselines due to their established efficacy in image restoration and generative modeling tasks.

In addition to the UNet baselines, we consider two lifting-based architectures, hereafter referred to as TinyDiffusion. The TinyDiffusion models leverage a combination of structured signal processing components and neural networks, consisting of:

- SWT split-merge operators to facilitate multi-resolution analysis and preserve high-frequency details;

- RevNets employed as lifting steps, offering invertibility and memory efficiency during training;

- Specialized detailed denoisers, instantiated either as a CLISTA module or a compact UNet subnetwork, to refine denoising at each scale.

This diverse model selection enables a comprehensive investigation of how architectural inductive biases affect the denoising process under the diffusion framework.

As mentioned previously, the diffusion process is formulated as a standard denoising diffusion probabilistic model, where data is progressively corrupted by additive Gaussian noise over a fixed number of steps. The forward process gradually transforms a clean data sample $\mathbf{x}_0$ into a noisy version $\mathbf{x}_T$ through a sequence of Gaussian perturbations parameterized by a variance schedule.

We adopt a sigmoid-based noise schedule, which provides a smooth transition between low and high noise levels. Compared to linear or cosine schedules, the sigmoid schedule allows finer control over noise injection in early and late stages of the process, potentially improving sample quality by concentrating learning capacity where denoising is most challenging.

The additive Gaussian noise levels span a normalized interval of $[0, 1]$ for the standard deviation $\sigma$, ensuring that the models are exposed to a broad spectrum of degradation levels during training.

Following standard practice, the models are trained using the denoising score matching objective, which directly predicts the clean data $\mathbf{x}_0$ given a noisy input $\mathbf{x}_t$ and the corresponding noise level $t$. While alternative parameterizations such as noise prediction ($\boldsymbol{\epsilon}$) or velocity-based ($\mathbf{v}$) formulations have been shown to offer certain advantages for some architectures, the direct $\mathbf{x}_0$-prediction was selected in this work for two primary reasons.

First, the custom lifting-based denoising architecture is explicitly designed to predict the clean image directly. Its internal structure, which leverages multi-resolution representations, sparsity priors, and explicit separation of coarse and detailed components, aligns naturally with reconstructing $\mathbf{x}_0$ from noisy observations. Predicting noise or intermediate latent variables would decouple the model's inductive biases from the core reconstruction objective, potentially limiting its effectiveness.

Second, this choice maintains consistency with the supervised denoising tasks on which the models were initially validated, where the networks were trained to predict $\mathbf{x}_0$ directly from corrupted inputs. Preserving this objective allows for a more controlled comparison between supervised and diffusion-based training regimes, isolating the impact of the diffusion process itself.

Empirically, the $\mathbf{x}_0$-prediction objective has also been shown to yield stable training dynamics and high-quality sample generation, making it a robust choice for this study.

At inference time, samples are generated using the Denoising Diffusion Implicit Model (DDIM) sampling algorithm. DDIM offers a deterministic alternative to ancestral sampling by leveraging non-Markovian updates, which enables faster sampling with fewer steps while maintaining high fidelity. This choice is particularly relevant for evaluating model capacity in a practical setting where sampling efficiency is often a critical consideration.

The diffusion process is discretized into $T = 1000$ timesteps. This choice reflects a trade-off between training stability and computational complexity: a sufficiently large number of timesteps allows the model to capture the gradual nature of noise corruption while keeping the training and sampling computationally feasible.

## 5.2 Baseline and Variants

In this section, we describe the architectures evaluated in the diffusion setting, consisting of two conventional UNet baselines and two lifting-based variants referred to as TinyDiffusion models. All models are trained and evaluated using the task formulation described in the previous section.

The same UNet models (UNet-Large and UNet-Small) from section 4.2 are employed as baselines.

In addition to the UNet baselines, we introduce two lifting-based models collectively referred to as TinyDiffusion. These models employ an explicit multi-scale signal processing approach, incorporating domain-specific priors such as sparsity and multi-resolution representations into the diffusion denoising process.

The TinyDiffusion architecture is defined by the following key design components:

- Multi-Scale Split-Merge: The input is decomposed using the Haar SWT, allowing the model to process and reconstruct information at multiple spatial scales. Each scale is represented by 3 coarse channels and 10 detail channels.

- Lifting Steps: The denoising transformations are implemented through 4 stacked lifting steps, each realized as a RevNet, enabling exact invertibility and efficient memory usage during training. The RevNets operate with 128 hidden channels per block.

- Conditioning Mechanism: Each lifting step is conditioned on the noise level $\sigma$ via FiLM layers, allowing the model to dynamically adapt its denoising behavior across different noise intensities.

- Detailed Denoiser: The final denoising component processes the SWT detail coefficients. Two variants are implemented:

  - TinyDiffusion (CLISTA): Uses CLISTA as the detailed denoiser, leveraging sparsity priors to effectively suppress noise while preserving fine image details.

  - TinyDiffusion (UNet-Small): Employs a lightweight UNet-Small subnetwork as the detailed denoiser, combining the benefits of convolutional feature extraction with the structured multi-scale processing of the lifting framework.

Both TinyDiffusion variants share the same overall architectural skeleton, differing only in the choice of detailed denoiser module, allowing us to isolate and study the contribution of this component to the overall denoising performance.

## 5.3 Training Details

All models were trained on the FashionMNIST dataset, which consists of grayscale images of clothing items originally sized at $28 \times 28$ pixels. Prior to training, the images were rescaled to $32 \times 32$ resolution to match the input requirements of the model architectures and to allow for multi-scale processing in the lifting-based TinyDiffusion variants. To increase data diversity and improve generalization, horizontal flipping was applied as a form of data augmentation during training. All training experiments were conducted on Google Colab using an L4 GPU, ensuring consistent computational resources across all models.

Training was conducted for a total of 100,000 iterations with a batch size of 128. The models were optimized using the Adam optimizer with $\beta_1 = 0.9$ and $\beta_2 = 0.99$, which provides adaptive gradient updates while maintaining stable convergence for diffusion models.

The learning rate was initialized at $1 \times 10^{-4}$, with a cosine decay schedule applied throughout training. The cosine schedule gradually reduces the learning rate towards zero as training progresses, allowing for larger updates in the early stages when rapid learning occurs, followed by progressively smaller updates to fine-tune the models toward convergence. This scheduling strategy has been shown to be effective in stabilizing training and improving final model performance, particularly for diffusion models which may exhibit sensitivity to learning rate hyperparameters.

Training was accelerated using mixed-precision floating point (fp16) computations enabled by the Accelerate library. Mixed-precision allowed for faster computation and reduced memory consumption, enabling larger batch sizes while preserving numerical stability.

To further enhance model stability and improve sample quality, an exponential moving average (EMA) of the model weights was maintained throughout training. The EMA weights were updated every 10 iterations using a decay rate of 0.995. EMA averaging has been widely adopted in generative modeling to produce smoother and more stable parameter estimates, often leading to improved perceptual quality in generated samples.

Throughout training, model performance was periodically monitored via sampling and evaluation using the FID metric. Model checkpoints were sampled and evaluated every 20,000 iterations, allowing for a quantitative assessment of generative quality and tracking of training dynamics.

## 5.4 Evaluation Metrics

The evaluation of model performance was conducted using a combination of quantitative, qualitative, and computational metrics to comprehensively assess both the generative quality and practical efficiency of each model.

The primary quantitative metric used in this study is the FID. FID measures the distance between the feature distributions of real and generated samples, as extracted by a pretrained Inception network. Lower FID scores indicate that the generated samples are statistically closer to the real data distribution in terms of both content and diversity.

FID scores were computed every 20,000 iterations throughout training to monitor generative performance over time and to select final model checkpoints for comparison. As FashionMNIST is a grayscale dataset, an Inception-like network pretrained on grayscale datasets was used to ensure the extracted features were appropriate for the data domain.

In addition to quantitative FID scores, qualitative evaluation was performed by visually inspecting images generated by each model at multiple stages of training. This inspection provided additional insight into the perceptual quality of the generated samples, including their realism, diversity, and ability to capture fine structural details of the FashionMNIST dataset. Qualitative inspection also helped to identify any visually apparent failure modes such as mode collapse, blurriness, or artifacts, which may not be fully captured by FID alone.

To assess the practical efficiency of each architecture, both the model size and training time were recorded. The total number of trainable parameters in each model was computed to quantify the model's capacity and storage requirements. Additionally, the wall-clock time required to complete 100,000 training iterations was measured for each model, providing a direct comparison of the computational cost associated with training the different model variants under identical conditions.

By reporting these metrics alongside generative quality, we aim to provide a balanced evaluation of both performance and efficiency, which is particularly relevant when comparing large-scale UNet architectures with the more compact TinyDiffusion variants.

## 5.5 Results and Discussion

### 5.5.1 Quantitative Evaluation (FID)

The generative performance of all models was primarily assessed using the FID metric, recorded at regular intervals during training. Table 5.1 summarizes the FID scores obtained at 20,000-iteration increments up to the full 100,000 training iterations.

As observed, UNet-Large consistently achieved the best FID scores throughout training, reaching a final score of 3.972 after 100,000 iterations. The UNet-Small model, while significantly smaller in size, also demonstrated strong performance, achieving an FID of 6.801 at convergence. These results confirm the effectiveness of the UNet architecture for diffusion-based generative modeling even under constrained parameter budgets.

Among the TinyDiffusion models, the TinyDiffusion (UNet) variant performed competitively with the UNet-Small, reaching an FID of 6.600 after 100,000 iterations. This suggests that the combination of multi-scale lifting with a lightweight UNet detailed denoiser is highly effective at capturing the structure of the data distribution.

**Table 5.1.** FID scores at various training iterations for each model. Lower FID indicates better generative performance.

| Iterations | UNet-Large | UNet-Small | TinyDiffusion (CLISTA) | TinyDiffusion (UNet) |
|:---:|:---:|:---:|:---:|:---:|
| 20000 | 6.018 | 16.14 | 41.726 | 15.902 |
| 40000 | 4.939 | 9.576 | 28.792 | 9.533 |
| 60000 | 4.101 | 7.873 | 22.813 | 7.846 |
| 80000 | 4.087 | 7.223 | 19.968 | 6.911 |
| 100000 | 3.972 | 6.801 | 18.054 | 6.600 |

### 5.5.2 Computational Efficiency

In addition to evaluating generative quality, we also compared the models in terms of their parameter counts, training time, and final FID scores after 100,000 training iterations. These results are summarized in Table 5.2.

As expected, UNet-Large is the most parameter-heavy model with approximately 35.7 million trainable parameters. It required approximately 10 hours to complete 100,000 training iterations on the L4 GPU, achieving the best final FID score of 3.972. UNet-Small, with only 2.4 million parameters, completed training in 4 hours and achieved a final FID of 6.801, demonstrating strong generative performance despite its reduced capacity.

TinyDiffusion (UNet), which combines the lifting framework with a lightweight UNet detailed denoiser, consists of approximately 3.9 million parameters. It achieved a final FID of 6.600 after 6 hours of training, demonstrating a favorable trade-off between model complexity, training time, and generative quality. Notably, it was able to approach the performance of UNet-Small while maintaining a lower parameter count and taking only slightly longer to train due to the additional computational cost of the lifting operations.

The TinyDiffusion (CLISTA) model, while having the smallest parameter count at 1.6 million, exhibited significantly longer training time (18 hours) and much weaker generative performance, with a final FID of 18.054. The extended training time can be attributed to the iterative nature of the CLISTA detailed denoiser and the computational overhead associated with recurrent sparse coding operations. These results suggest that although the lifting framework can enable highly parameter-efficient models, the choice of detailed denoiser is critical for achieving both computational and generative efficiency.

**Table 5.2.** Comparison of model complexity, training time, and final FID scores after 100,000 iterations.

| Model | Parameters | Training Time (hours) | FID |
|:---:|:---:|:---:|:---:|
| UNet-Large | $35.7 \times 10^6$ | 10 | 3.972 |
| UNet-Small | $2.4 \times 10^6$ | 4 | 6.801 |
| TinyDiffusion (CLISTA) | $1.6 \times 10^6$ | 18 | 18.054 |
| TinyDiffusion (UNet) | $3.9 \times 10^6$ | 18 | 6.600 |

### 5.5.3 Qualitative Evaluation

Qualitative inspection of generated samples further supports the quantitative findings. The UNet-Large, UNet-Small, and TinyDiffusion (UNet) models all produced visually convincing and high-quality samples, accurately capturing both the global structure and fine-grained details of the FashionMNIST dataset. The TinyDiffusion (CLISTA) model, while capable of producing some plausible samples, exhibited several notable failure cases. In some instances, generated images appeared partially corrupted, with clothing items being truncated or incomplete. In other cases, the model appeared to mix features from multiple fashion classes, resulting in hybrid images that did not correspond to any valid category in the dataset. These qualitative artifacts are consistent with the model's higher FID scores and suggest that the CLISTA-based detailed denoiser may face challenges in reliably reconstructing fine structural information during the reverse diffusion process.

Overall, these results demonstrate that lifting-based architectures are a promising direction for parameter-efficient generative modeling, particularly when combined with convolutional detailed denoisers. However, purely sparsity-driven detailed denoisers such as CLISTA may require further architectural refinement to achieve competitive generative quality in complex diffusion-based tasks.

> **Figure 5.1.** Fashion-MNIST samples generated using the trained UNet-Large 35M (100 samples shown).  *(figure omitted; see the PDF)*

> **Figure 5.2.** Fashion-MNIST samples generated using the trained UNet-Large 2M (100 samples shown).  *(figure omitted; see the PDF)*

> **Figure 5.3.** Fashion-MNIST samples generated using the trained TinyDiffusion (UNet detailed denoiser, 100 samples shown).  *(figure omitted; see the PDF)*

> **Figure 5.4.** Fashion-MNIST samples generated using the trained TinyDiffusion (CLISTA detailed denoiser, 100 samples shown).  *(figure omitted; see the PDF)*
