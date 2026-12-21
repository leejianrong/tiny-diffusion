# 2 Background

## 2.1 Background on Diffusion Models

Diffusion models are a type of generative model that relies on iteratively adding and removing noise to transform data between a structured state (e.g., images) and random noise [2]. They are inspired by physical diffusion processes, where particles spread from regions of high to low concentration. In the context of Denoising Diffusion Probabilistic Models (DDPMs), this process is mathematically formulated as a forward and reverse process.

> **Figure 2.1.** The forward diffusion process adds a small amount of noise iteratively to the original image  *(figure omitted; see the PDF)*

### 2.1.1 Forward (Noising) Process

The forward process progressively corrupts the data by adding Gaussian noise at each time step $t$, producing a sequence of noisy data points $\mathbf{x}_1, \mathbf{x}_2, \ldots, \mathbf{x}_T$. At the final time-step $T$, the data distribution approaches a known prior, typically a standard Gaussian.

The forward process is defined as a function $q$ which adds a small amount of Gaussian noise with variance $\beta_t$ to an image $\mathbf{x}_{t-1}$, generating a new image $\mathbf{x}_t$. When the function $q$ is repeatedly applied, the sequence of images gets progressively noisier, as illustrated in Figure 2.1.

Note that the input image $\mathbf{x}_{t-1}$ is scaled to ensure that the variance of the output image $\mathbf{x}_t$ remains constant over time. This way, when the original image $\mathbf{x}_0$ is normalized to have zero mean and unit variance, then $\mathbf{x}_T$ will approximate a standard Gaussian distribution for large values of $T$.

Mathematically, the forward process can be defined as:

$$q(\mathbf{x}_t | \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{1-\beta_t}\,\mathbf{x}_{t-1}, \beta_t \mathbf{I}), \tag{2.1}$$

where:

- $\mathbf{x}_t$ is the noisy version of the data at time-step $t$,
- $\beta_t \in (0,1)$ is a small time-dependent variance that controls the amount of noise added,
- $\mathcal{N}(\mu, \Sigma)$ denotes a Gaussian distribution with mean $\mu$ and covariance $\Sigma$.

Since the sum of two Gaussian distributions results in another Gaussian distribution, it is possible to compute multiple steps of the forward process at once, without having to apply $q$ iteratively.

Define $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{i=1}^{t} a_i$. It follows that:

$$\begin{aligned}
\mathbf{x}_t &= \sqrt{\alpha_t}\,\mathbf{x}_{t-1} + \sqrt{1-\alpha_t}\,\epsilon_{t-1} && (2.2)\\
&= \sqrt{\alpha_t \alpha_{t-1}}\,\mathbf{x}_{t-2} + \sqrt{1-\alpha_t \alpha_{t-1}}\,\epsilon && (2.3)\\
&= \ldots && (2.4)\\
&= \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon && (2.5)\\
&&& (2.6)
\end{aligned}$$

This allows us to skip from the original image $\mathbf{x}_0$ to any step of the forward diffusion process $\mathbf{x}_t$. Moreover, the diffusion schedule can be defined in terms of the $\bar{\alpha}_t$ values, instead of the original $\beta_t$ values. $\bar{\alpha}_t$ can be interpreted as the variance due to the signal, which is the original image $\mathbf{x}_0$, and $1 - \bar{\alpha}_t$ is the variance due to the noise $\epsilon$.

The forward process can be expressed directly in terms of the original data $\mathbf{x}_0$:

$$q(\mathbf{x}_t | \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0, (1-\bar{\alpha}_t)\mathbf{I}) \tag{2.7}$$

This formulation is useful as it allows direct sampling of $\mathbf{x}_t$ from $\mathbf{x}_0$ without iteratively computing $\mathbf{x}_1, \ldots, \mathbf{x}_{t-1}$.

### 2.1.2 Reverse (Denoising) Process

The reverse process seeks to undo the forward process by removing noise step-by-step, reconstructing $\mathbf{x}_0$ from $\mathbf{x}_T$. Unlike the forward process, the reverse transitions $p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t)$ are learned using a neural network, parameterized by $\theta$. The goal is for the model to approximate the reverse distribution $q(\mathbf{x}_{t-1}|\mathbf{x}_t)$. Assuming the model provides a good approximation, random noise can be sampled from $\mathcal{N}(0, \mathbf{I})$ and the reverse diffusion process can be applied iteratively to generate a new image. This is visualized in

The reverse process is modeled as:

$$p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \mu_\theta(\mathbf{x}_t, t), \sigma_t^2 \mathbf{I}) \tag{2.8}$$

> **Figure 2.2.** The reverse diffusion process tries to undo the noise produced by the forward diffusion process  *(figure omitted; see the PDF)*

where:

- $\mu_\theta(\mathbf{x}_t, t)$ is the predicted mean
- $\sigma_t^2$ is typically set to a fixed or learned variance

A neural network supplies the mean $\mu_\theta$. Closed-form variance $\sigma_t^2$ is fixed or learned. In practice, the network predicts a proxy variable that is then mapped to $\mu_\theta$. Three choices are common:

- $\epsilon$-prediction - The prediction target is $\hat{\epsilon}_\theta(x_t, t) \approx \epsilon$ (the added noise).
- $x_0$-prediction - The prediction target is $\hat{x}_{0,\theta}(x_t, t) \approx x_0$ (the clean image).
- $v$-prediction - The prediction target is $\hat{v}_\theta(x_t, t) \approx \alpha_t \epsilon - \sigma_t x_0$.

The $v$-parameterisation interpolates between the $\epsilon-$ and $x_0$- targets and improves numerical stability when training on high-resolution images.

### 2.1.3 Training Objective

The key idea in training is to match the learned reverse $p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t)$ to the true reverse distribution $q(\mathbf{x}_{t-1}|\mathbf{x}_t, \mathbf{x}_0)$. Using the variational framework, the objective is to maximize the evidence lower bound (ELBO) on the data log-likelihood:

$$\log p_\theta(\mathbf{x}_0) \leq \mathbb{E}_q\left[\log \frac{p_\theta(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T}|\mathbf{x}_0)}\right] \tag{2.9}$$

where $p_\theta(\mathbf{x}_{0:T}) = p_\theta(\mathbf{x}_T)\prod_{t=1}^{T} p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t)$

There are many similarities between the reverse diffusion process and the decoder of a variational autoencoder. In both cases, random noise is transformed into meaningful output using a neural network. Moreover, diffusion models are different from VAEs as the forward process for diffusion models is unparameterized, whereas the forward process for VAEs is part of the model and is learned.

Therefore, it is appropriate to employ the same loss function as VAEs. The original DDPM paper [2] shows that the loss function can be optimized by training a network to predict the noise $\epsilon$ that has been added to an image $\mathbf{x}_0$ at a particular timestep $t$. A more detailed discussion on training diffusion models can be found under Chapter 5.

### 2.1.4 Noise Scheduling

In the original DDPM paper [2], a linear diffusion schedule was chosen for $\beta_t$, from $\beta_1 = 0.0001$ to $\beta_T = 0.02$. This ensures that in the early stages of the noising process smaller steps are taken, and in the later stages larger steps are taken.

In a later paper [3], it was found that a cosine diffusion schedule outperformed the linear schedule of the original paper. A cosine schedule defines the following values of $\bar{\alpha}_t$:

$$\bar{\alpha}_t = \cos^2\left(\frac{t}{T}\cdot\frac{\pi}{2}\right) \tag{2.10}$$

The updated equation is as follows:

$$\mathbf{x}_t = \cos^2\left(\frac{t}{T}\cdot\frac{\pi}{2}\right)\mathbf{x}_0 + \sin^2\left(\frac{t}{T}\cdot\frac{\pi}{2}\right)\epsilon \tag{2.11}$$

In the paper, an offset term and scaling were added to prevent the noising steps from being too small at the beginning of the diffusion process.

> **Figure 2.3.** The signal and noise at each step of the noising process, for linear, cosine, and offset cosine diffusion schedules  *(figure omitted; see the PDF)*

## 2.2 Related Work

### 2.2.1 Diffusion Models

Despite diffusion models having impressive generative capabilities and state-of-the-art performance in producing high quality samples, they can be computationally expensive. The iterative nature of the denoising process requires many forward passes through the network, which can be prohibitive for real-time applications or resource-constrained environments. This computational bottleneck arises because standard implementations often require hundreds or even thousands of denoising steps to achieve optimal results, leading to significant latency and energy consumption.

To address these challenges, recent research has focused on optimizing the efficiency of diffusion models by improving their underlying architectures and reducing their computational complexity. In this project, we look to build upon these advancements by integrating WINNet, a lightweight denoising network. The goal of our approach is to retain the high generative quality of diffusion models while reducing inference time and resoruce demands, making them more practical for deployment in real-world scenarios.

### 2.2.2 Diffusion Model Acceleration

Given the computational challenges of diffusion models, researchers have focused extensively on accelerating the inference process to make them more efficient and scalable. Broadly, two primary approaches have been explored for diffusion acceleration: fast diffusion samplers and diffusion distillation. Both strategies aim to reduce the number of sampling steps required to achieve high quality outputs while minimizing the loss of generative performance.

#### Fast Diffusion Samplers

Fast diffusion samplers [4]–[8] aim to reduce the number of denoising steps needed to generate high-quality outputs from pre-trained diffusion models. Traditional diffusion models often require 1000 or more steps to gradually remove noise, but fast samplers seek to compress this process into a much smaller number of steps, typically ranging from 20 to 50 steps. These methods achieve acceleration by modifying the reverse diffusion process to take larger, more efficient steps while preserving sample fidelity.

Although fast samplers have proven to significantly speed up inference, they come with inherent trade-offs. Reducing the number of sampling steps too aggressively often leads to a catastrophic degradation in sample quality. The model may struggle to remove noise effectively, resulting in artifacts and lower perceptual quality in the generated outputs. As a result, researchers continue to explore ways to balance speed and performance, with ongoing efforts to develop more robust samplers that maintain the integrity of the generative process while minimizing number of steps.

#### Diffusion Distillation

Diffusion distillation represents another promising approach for accelerating inference, offering an alternative to traditional sampling methods. Inspired by knowledge distillation techniques [9]–[17], diffusion distillation reframes the problem by training a smaller, more efficient student model to mimic the behaviour of the original, larger diffusion model. The goal is to condense the multi-step learning denoising process of the teacher model into a single or few-step process in the student model, achieving significant speedup without compromising quality.

In early efforts, Luhman et al. [12] and DSNO [17] proposed a straightforward approach in which the denoising trajectories of the original model are precomputed and used to train the student model via a regression loss in pixel space. This method effectively transfers the knowledge of the teacher model to the student, enabling faster inference. However, a major drawback of this approach is the high computational cost associated with generating the full denoising trajectory for every training example, making it resource-intensive and potentially impractical for large-scale applications.

To overcome this limitation, several advanced techniques have been introduced. Progressive Distillation [13], [14] makes use of a hierarchical training scheme, and halves the number of steps in each iteration. The process gradually compresses the diffusion trajectory while maintaining accuracy, leading to an efficient yet high-fidelity model.

Moreover, Instaflow [11], [18] builds upon traditional distillation techniques by progressively learning more linearized diffusion trajectories. This allows the model to generalize better over larger step sizes, ensuring that one-step predictions remain accurate even with significant reductions in the number of required sampling steps.

Lastly, Consistency Distillation, TRACT, and BOOT [9], [10], [15] employ a self-consistency mechanism during training, where the student model is trained to match its own output across different timesteps along the ordinary differential equation trajectory. By enforcing self-consistency, these methods enhance the robustness of the distilled model and improve its ability to generalize across different noise levels and sampling schedules.

## 2.3 WINNet as a Denoiser

Image denoising aims to restore a clean image from an observed noisy image. WINNet combines the merits of wavelet-based approaches and learning based approaches. It uses the lifting-inspired invertible neural network (LINN) and sparsity-driven denoising networks together with a noise estimation network.

### 2.3.1 Lifting Inspired Invertible Neural Network

The network architecture of LINNs is inspired by the lifting scheme in wavelets. They are used to learn a non-linear redundant transform with perfect reconstruction property to facilitate noise removal.

The invertible neural network in LINN is based on the lifting scheme used in wavelet theory. The lifting scheme separates an input image into coarse and detail parts by predicting high-frequency content from low-frequency parts. LINN mimics this scheme and enables perfect reconstruction of the image, offering high interpretability and structural similarity to wavelet transforms.

The LINN performs a non-linear transformation that splits the image into a coarse channel and multiple details channels. This separation aims to isolate noise within the detail channels while preserving important image content in the coarse channel. A sequence of Predict and Update networks within LINN refines the coarse and detail channels iteratively. This refinement enhances separation, helping the model isolate noise from meaningful high-frequency content in the detail channels.

### 2.3.2 Blind Image Denoising

The denoising is handled by a sparsity-driven dnoising network in LINN. The noise is removed selectively from the detail channels, following principles from sparse coding. In the paper, the authors explore two methods for denoising: a soft-thresholding network, and learned iterative shrinkage-thresholding algorithm (LISTA). The soft-thresholding network applies a simple soft-thresholding operation, which can adap to various noise levels by adjusting the threshold value. On the other hand, LISTA is a more complex method that iteratively refines the detail channels. It enhances denoising by generating more accurate sparse codes.

Unlike traditional networks, LINN can adapt to unseen noise levels by adjusting the threshold in the denoising network, especially useful in scenarios where noise levels vary across inputs. This flexibility is crucial for real-world applications, as it improves generalization without retraining, allowing LINN to denoise images effectively even at noise levels outside the training range.
