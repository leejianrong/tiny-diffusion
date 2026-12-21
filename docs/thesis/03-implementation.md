# 3 Implementation

## 3.1 U-Net

### 3.1.1 Overview

The U-Net used was designed for score-based or diffusion models. It can be seen as an encoder-decoder with residual blocks, attention bottlenecks, and explicit timestep conditioning. Formally, the model realises a mapping

$$f_\theta : \mathbb{R}^{C\times H\times W} \times \{0, \ldots, T-1\} \rightarrow \mathbb{R}^{C'\times H\times W}$$

where $\{0, \ldots, T-1\}$ is the timestep $t$ and the output can represent either predicted noise $\hat{\epsilon}$, clean image $\hat{x}_0$, or v-parameterisation, depending on the training objective.

### 3.1.2 Encoder-Decoder Skeleton

Each downsampling step comprises of two residual blocks and one self-attention layer, followed by either a pixel-unshuffle and $1\times 1$ convolution or a $3\times 3$ convolution for the final stage. Each upsampling step mirrors its counterpart with the concatenation of two stored skip tensors and a nearest-neighbour upsample.

### 3.1.3 Skip Connections

The model uses concatenative skip connections typical of the original U-Net. After each of the two residual blocks in every encoder stage, the intermediate feature map is pushed onto a stack. The decoder pops those maps symmetrically and concatenates them along the channel axis before its own residual blocks. This mechanism preserves fine-grained locality lost in the downsampling operations and empirically improves likelihood and sample fidelity.

### 3.1.4 Sinusoidal Timestep Embeddings

Global conditioning on diffusion step $t$ is injected via a fully-connected two-layer multi-layer perceptron (MLP). The implementation allows for a positional embedding $\boldsymbol{\phi}(t)$ to be computed via three different methods: deterministically using sinusoids, with learned frequencies, or with random Fourier features fixed at initialisation. After the positional embedding $\boldsymbol{\phi}(t)$ is computed, it is passed through an MLP with SiLU activation. Every residual block receives a two-vector scale-and-shift signal obtained by splitting this embedding. Given activations $h \in \mathbb{R}^{C\times H\times W}$, conditioning is applied as

$$h \leftarrow (1 + s)h + b$$

before the non-linearity.

This FiLM-style modulation allows the same convolutional weights to handle all noise levels.

### 3.1.5 Attention Mechanism

Each stage in the U-Net adds a channel-only layer norm (RMSNorm) followed by multi-head self attention over flattened spatial tokens. Two variants were implemented - full (quadratic) attention, and linear attention. Full attention uses exact $O((HW)^2)$ softmax, whilst linear attention applies softmax before the dot-product, yielding $O(HW)$ memory.

In both cases, a small bank of learnable memory key-value tokens is added to the start, providing global context even at high resolutions. For all experiments, only the bottleneck stage uses quadratic attention, lower stages use the linear variant to cap cost.

## 3.2 Lifting Denoiser

### 3.2.1 Overview

The supervised denoising model implemented in this work is structured around a modular architecture that integrates signal decomposition, refinement, and noise removal. The design is motivated by the principle of separating the underlying clean signal from the noise through hierarchical representation and adaptive processing. The model comprises of three primary components: (1) a splitting/merging operator, (2) lifting steps for refinement, and (3) a specialised denoiser applied to the refined detail components.

### 3.2.2 Split/Merge Operator

The first stage of the architecture employs a splitting/merging operator to decompose the input image into its coarse and detailed components. This decomposition facilitates targeted processing of the image features at multiple scales, enabling efficient noise suppression while preserving structural information. Several variants of the splitting operator are utilized to assess their relative effectiveness, including the Discrete Cosine Transform (DCT), Haar wavelet transform, and learnable filter banks. The forward transform separates the image into coarse (low-frequency) and detailed (high-frequency) components, while the inverse transform recombines these components to reconstruct the denoised image after subsequent processing stages.

#### Discrete Cosine Transform DCT

A DCT split-merge operator was implemented, realising an invertible analysis/synthesis pair based on the 2D DCT. It acts as a filter bank that decomposes every spatial location of an image into low-frequency (coarse) and high-frequency (detail) channels. Since the frame is tight, the original image is recovered exactly when the two groups are combined.

For a square patch size $p \times p$ the 2D DCT basis functions are

$$\varphi_{u,v}(x,y) = \alpha_u \alpha_v \cos\left[\frac{\pi(2x+1)u}{2p}\right]\cos\left[\frac{\pi(2y+1)v}{2p}\right], \quad 0 \leq u,\, v < p$$

with normalization constants

$$\alpha_0 = \frac{1}{\sqrt{p}}, \quad \alpha_{u>0} = \sqrt{\frac{2}{p}}$$

Stacking the first $c \leq p^2$ basis functions into a filter bank yields $\{\varphi_k\}_{k=1}^{c}$. The basis functions are re-ordered so that the first $h$ filters corresponds to the lowest spatial frequencies. The analysis step applies each filter by grouped convolution:

$$f_k = \varphi_k * x, \quad k = 1, \ldots, c; \quad f \in \mathbb{R}^{B\times c\times H\times W}.$$

Splitting is a mere channel partition

$$x_{\text{coarse}} = f_{1:h}, \quad x_{\text{detail}} = f_{h+1:c},$$

so that the coarse part captures slowly-varying structure while the detail part encodes edges and textures. The implementation uses a stride of one and SAME padding. This matches the spatial resolution of the coefficients to that of the input image, and the operator realises a redundant sliding-window DCT rather than a disjoint block DCT.

Since the filter bank is a tight frame, its synthesis filters are identical to the analysis filters. Concatenating the refined coefficients $\hat{f} = [x_{\text{coarse}}, x_{\text{detail}}]$ and applying a transposed convolution produces the perfect reconstruction

$$\hat{x} = \sum_{k=1}^{c} \varphi_k^T * \hat{f}_k = x \quad (\text{when } \hat{f} = f)$$

Since the DCT basis is fixed, the analysis filters are registered as a PyTorch buffer, not a parameter. This ensures that gradients are not accumulated and the operator stays exactly invertible.

#### Decimated Haar Wavelet Transform

A one-level, orthonormal decimated Haar wavelet transform was implemented. Unlike the stationary wavelet transform, every spatial dimension is downsampled by a factor of 2 after filtering, so the total number of samples is preserved. This is known as critical sampling.

Consequently, the low-pass branch alone provides a coarser, half-resolution view of the image, while the three high-pass branches capture directional detail that allow for lossless reconstruction.

In the forward transform, the pixel values in the $2\times 2$ block are

$$\begin{aligned}
x_{00} &= x(2m, 2n),\\
x_{01} &= x(2m, 2n+1),\\
x_{10} &= x(2m+1, 2n),\\
x_{11} &= x(2m+1, 2n+1),
\end{aligned}$$

where $(m,n)$ indexes the down-sampled grid. For each input channel the orthonormal Haar transform computes

$$\begin{aligned}
\mathrm{LL}(m,n) &= \tfrac{1}{2}(x_{00} + x_{01} + x_{10} + x_{11}),\\
\mathrm{LH}(m,n) &= \tfrac{1}{2}(x_{00} - x_{01} + x_{10} - x_{11}),\\
\mathrm{HL}(m,n) &= \tfrac{1}{2}(x_{00} + x_{01} - x_{10} - x_{11}),\\
\mathrm{HH}(m,n) &= \tfrac{1}{2}(x_{00} - x_{01} - x_{10} + x_{11}).
\end{aligned} \tag{3.1}$$

where LL (average / low–low) is the coarse component, and LH, HL, HH are detail components emphasising horizontal, vertical and diagonal changes respectively.

Because the outputs are already at half resolution, no additional calls to convolutional layers are needed; the coefficients are obtained by simple tensor slicing and arithmetic, making the transform particularly fast.

$$x_{\text{coarse}} = \mathrm{LL} \in \mathbb{R}^{B\times C\times H/2\times W/2}, \qquad x_{\text{detail}} = [\mathrm{LH}, \mathrm{HL}, \mathrm{HH}] \in \mathbb{R}^{B\times 3C\times H/2\times W/2},$$

so the three detail bands are concatenated along the channel dimension.

Perfect reconstruction is obtained by inverting the equations in 3.1. Let $l = \mathrm{LL}(m,n)$, $h_h = \mathrm{LH}(m,n)$, $h_v = \mathrm{HL}(m,n)$, $h_d = \mathrm{HH}(m,n)$. The four original pixels are recovered via

$$\begin{aligned}
x_{00} &= \tfrac{1}{2}(l + h_h + h_v + h_d), & x_{01} &= \tfrac{1}{2}(l - h_h + h_v - h_d),\\
x_{10} &= \tfrac{1}{2}(l + h_h - h_v - h_d), & x_{11} &= \tfrac{1}{2}(l - h_h - h_v + h_d).
\end{aligned}$$

The inverse method computes these four values and combines them as full-resolution grid, guaranteeing near-perfect reconstruction with some floating-point error.

#### Stationary Haar Wavelet Transform

A multi-scale stationary Haar operator was implemented. It provides an invertible, shift-invariable wavelet frame based on the 2D Haar basis. In contrast to the block-wise DCT, it uses small $2\times 2$ filters that are dilated across several scales, yielding a redundant decomposition that preserves spatial resolution at every level.

For the Haar wavelet, one scaling filter $h$ (low-pass) and three wavelet filters $g^{LH}, g^{HL}, g^{HH}$ (high-pass) suffice:

$$h = \frac{1}{2}\begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}, \quad g^{\mathrm{LH}} = \frac{1}{2}\begin{bmatrix}1 & -1\\ 1 & -1\end{bmatrix}, \quad g^{\mathrm{HL}} = \frac{1}{2}\begin{bmatrix}1 & 1\\ -1 & -1\end{bmatrix}, \quad g^{\mathrm{HH}} = \frac{1}{2}\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix}$$

For single-scale analysis, given an image $x \in \mathbb{R}^{B\times C\times H\times W}$, these four parts are produced:

$$\begin{aligned}
\mathrm{LL}(m,n) &= (h * x)(m,n),\\
\mathrm{LH}(m,n) &= (g^{\mathrm{LH}} * x)(m,n),\\
\mathrm{HL}(m,n) &= (g^{\mathrm{HL}} * x)(m,n),\\
\mathrm{HH}(m,n) &= (g^{\mathrm{HH}} * x)(m,n),
\end{aligned}$$

where $*$ denotes 2D convolution with SAME padding.

To obtain the multi-scale shift-invariant wavelet frame, the filters are dilated:

$$h^j(x,y) = h\left(\frac{x}{2^{j-1}}, \frac{y}{2^{j-1}}\right), \quad j = 1, \ldots, J$$

At scale $j$, the current low-pass image $\mathrm{LL}^{j-1}$ is convolved with the four dilated filters to produce $\mathrm{LH}^{(j)}, \mathrm{HL}^{(j)}, \mathrm{HH}^{(j)}$. Then, $\mathrm{LL}^{(j)}$ becomes the current signal for the next iteration. Finally, all detail bands are collected, and the channel dimension is split into

$$x_{\text{coarse}} = \mathrm{LL}^J, \quad x_{\text{detail}} = \left\{\mathrm{LH}^j, \mathrm{LL}^j, \mathrm{LL}^j,\right\}_{j=1}^{J}$$

Because the Haar frame is orthogonal and tight, the synthesis filters equal the analysis filters up to transposition. Starting from $\mathrm{LL}^J$ and descending the pyramid,

$$\mathrm{LL}^{j-1} = h^{(j)T} * \mathrm{LL}^j + \sum_{bin\{\mathrm{LH,HL,HH}\}} g^{b,(j)T} * b^j$$

The inverse transform is implemented using transposed 2D convolutions with the same dilated kernels, guaranteeing exact reconstruction. All filters are registered as buffers, keeping the transform strictly invertible and gradient-free.

#### Learnable Filters

Finally, a learnable split-merge operator was implemented. It generalises the fixed-filter operators previously discussed by learning an over-complete analysis/synthesis frame from data while maintaining exact invertibility through weight tying. This flexibility allows the network to discover filters that are optimally tuned to natural-image statistics and to the downstream denoiser.

For an input image $x \in \mathbb{R}^{B\times C\times H\times W}$ the analysis stage is a grouped convolution

$$\mathbf{y} = \mathcal{A}x = \left[(w^{(1)} * x^{(1)}), \ldots, (w^{(F)} * x^{(C)})\right] \in \mathbb{R}^{B\times FC\times H\times W},$$

where $C$ is the number of input channels, $F$ is the number of filters per channel, $w^{(f)} \in \mathbb{R}^{k\times k}$ is the $k\times k$ learnable kernels, and $*$ is the 2D convolution with SAME padding.

The coefficient tensor is partitioned channel-wise

$$y = [y_{\text{coarse}},\, y_{\text{detail}}], \qquad \begin{aligned} y_{\text{coarse}} &= y_{1:hC},\\ y_{\text{detail}} &= y_{hC+1:FC}, \end{aligned}$$

where $h$ specifies how many filters per input channel define the coarse representation. In the default setting $h = 4$, so that the first four kernels initialised with the orthonormal Haar basis mimic the traditional LL/LH/HL/HH sub-bands, while the remaining $(F-4)$ kernels are free to specialise.

The synthesis stage uses a transposed convolution whose weights are tied to the analysis filters

$$\hat{x} = \mathcal{S}\left[y_{\text{coarse}}, y_{\text{detail}}\right] = \mathcal{A}^\top\left[y_{\text{coarse}}, y_{\text{detail}}\right],$$

ensuring that $\mathcal{S}\circ\mathcal{A} = I$ whenever the filter bank is tight. To encourage tightness during learning an orthogonality penalty:

$$\mathcal{L}_{\text{orth}} = \sum_{c=1}^{C} \|WW^\top - I_F\|_2^2, \quad W \in \mathbb{R}^{F\times k^2},$$

is added to the training loss.

The initialisation strategy involves a structured prior and orthogonal completion. The first four filters of every group are hard-wired to the Haar basis when $k = 2$. Then, the remaining filters are drawn from a random orthogonal matrix, providing a full-rank starting frame that avoids degenerate solutions. This hybrid scheme injects inductive bias, providing good early reconstructions while leaving ample capacity for adaptation during training.

### 3.2.3 Lifting Steps

Following the initial decomposition of the noisy input image into coarse and detailed components via the Split-Merge operator, refinement of these components is performed using lifting steps. The lifting framework enables progressive signal refinement through a series of reversible transformations, where coarse and detail signals are iteratively updated to enhance their representation while preserving invertibility. An overview of the forward and inverse transform of the split-merge operator with lifting steps is shown in Figures 3.1 and 3.2 respectively.

This section discusses two lifting step variants that have been implemented and evaluated in the denoising model: the PUNet and the RevNet lifting pair.

> **Figure 3.1.** The forward transform of the split-merge operator and lifting steps. In the context of the full lifting denoiser architecture, the detailed part is passed to the denoising network (e.g., CLISTA) after the lifting steps.  *(figure omitted; see the PDF)*

> **Figure 3.2.** The inverse transform of the split-merge operator and lifting steps. In the context of the full lifting denoiser architecture, the denoised detailed part is merged back with the coarse part.  *(figure omitted; see the PDF)*

#### Predict/Update Networks

The Predict/Update lifting scheme is inspired by the classical lifting scheme used in wavelet transforms, extended here with learnable networks conditioned on noise level. Let us denote the noisy input image as $\mathbf{y}$, which is decomposed into coarse $\mathbf{c}$ and detail $\mathbf{d}$ components through a split operation:

$$(\mathbf{c}, \mathbf{d}) = \mathrm{SplitMerge}(\mathbf{y}).$$

The goal of the lifting steps is to iteratively refine $\mathbf{c}$ and $\mathbf{d}$ through the application of predict and update operators.

In the forward transform, the predict step estimates the detail component from the coarse component:

$$\mathbf{d}' = \mathbf{d} - P_\theta(\mathbf{c}, \sigma),$$

where $P_\theta$ is a neural network parameterized by $\theta$, and conditioned on the noise level $\sigma$. The predict network seeks to capture the predictable structure of $\mathbf{d}$ from $\mathbf{c}$, leaving residual detail and noise.

Following the predict step, the update step refines the coarse component based on the updated detail:

$$\mathbf{c}' = \mathbf{c} + U_\phi(\mathbf{d}', \sigma),$$

where $U_\phi$ is another neural network parameterized by $\phi$, also conditioned on $\sigma$.

To condition both networks on the noise level, learnable soft-thresholding functions are introduced. These thresholds adaptively adjust the network's behavior in response to varying noise levels:

$$T(\sigma) = \alpha \cdot \log(1 + \beta\sigma),$$

where $\alpha$ and $\beta$ are learnable parameters. This allows the networks to modulate their predictions and updates, becoming more aggressive under high noise levels and more conservative under low noise conditions.

The invertibility of the lifting steps is preserved by applying the inverse operations during reconstruction:

$$\mathbf{c} = \mathbf{c}' - U_\phi(\mathbf{d}', \sigma), \quad \mathbf{d} = \mathbf{d}' + P_\theta(\mathbf{c}, \sigma).$$

By design, the PUNet enables the model to flexibly adapt to varying noise intensities while preserving stability and invertibility, thus facilitating efficient training and accurate denoising. The architecture of a single PUNet block is shown in Figure 3.3.

> **Figure 3.3.** Diagram showing the implementation of the PUNet block within the lifting steps.  *(figure omitted; see the PDF)*

#### RevNet Lifting Pair

As an alternative to the Predict/Update scheme, a reversible neural network (RevNet) lifting pair is implemented to further enhance the stability and expressiveness of the lifting transform. RevNets, originally introduced for invertible neural architectures, allow exact reconstruction of inputs through bijective transformations, which is advantageous for denoising tasks where preserving information is critical.

The RevNet lifting pair refines the coarse and detail components using coupled transformations defined as:

$$\begin{aligned}
\mathbf{d}' &= \mathbf{d} - F_\theta(\mathbf{c}, \sigma),\\
\mathbf{c}' &= \mathbf{c} + G_\phi(\mathbf{d}', \sigma),
\end{aligned}$$

where $F_\theta$ and $G_\phi$ are neural networks parameterized by $\theta$ and $\phi$, respectively. Unlike the PU-Net, these functions are implemented using FiLM layers to achieve conditioning on the noise level.

The FiLM conditioning modulates intermediate feature maps based on the noise level $\sigma$ via affine transformations:

$$\mathrm{FiLM}(h;\sigma) = \gamma(\sigma)\cdot h + \beta(\sigma),$$

where $\gamma(\sigma)$ and $\beta(\sigma)$ are learnable functions of $\sigma$. This allows the networks to dynamically adjust their behavior across varying noise regimes while maintaining stable gradients.

> **Figure 3.4.** Diagram showing the implementation of a RevNet block within the lifting steps.  *(figure omitted; see the PDF)*

The inverse RevNet lifting steps required for reconstruction are trivially computed due to the bijective nature of the transformations:

$$\begin{aligned}
\mathbf{c} &= \mathbf{c}' - G_\phi(\mathbf{d}', \sigma),\\
\mathbf{d} &= \mathbf{d}' + F_\theta(\mathbf{c}, \sigma).
\end{aligned}$$

The RevNet lifting pair offers several advantages, including exact invertibility, stable gradient propagation during training, and interpretable modulation of network behavior via FiLM conditioning. This makes RevNet-based lifting particularly suitable for denoising models that must preserve fine image details while removing noise effectively.

#### Spectral Norm Regularization

To improve the stability and generalization of the lifting step networks, both the Predict/Update networks and the RevNet lifting pairs are regularized using a spectral norm loss. Spectral norm regularization constraints the Lipschitz constant of the networks by penalizing the largest singular value of their weight matrices during training.

The spectral norm of a weight matrix $W$, denoted by $||W||_2$, is defined as its largest singular value:

$$||W||_2 = \sup_{x\neq 0} \frac{||W\mathbf{x}||_2}{||\mathbf{x}||_2}$$

Intuitively, this corresponds to the maximum scaling factor that the linear transformation $W$ can apply to any input vector $x$. A large spectral norm can lead to highly sensitive transformations, where small pertubations in the input may result in disproportionately large changes in the output. This sensitivity is particularly undesirable in denoising models, where robustness to noise and small perturbations are essential.

The spectral norm loss penalizes the network by encouraging the spectral norm of its linear layers to remain below a certain threshold. The regularization loss is defined as:

$$\mathcal{L}_{\text{spec}} = \sum_{l\in\mathcal{L}} \left(\max(||W_l||_2 - \tau, 0)\right)^2,$$

where $\mathcal{L}$ denotes the set of linear layers in the network, $W_l$ is the weight matrix of the $l$-th layer, and $\tau$ is a predefined spectral norm threshold that is typically set close to 1. This encourages each layer to have a controlled operator norm, ensuring the overall network remains within a bounded Lipschitz constant.

Applying spectral norm loss regularization offers several benefits for the lifting step networks. Firstly, it improves the stability of the network. The lifting steps involve iterative forward and inverse transforms. As such, maintaining controlled Lipschitz constants in the predict, update, and coupling functions prevents instabilities such as exploding or vanishing transformations during training and inference. Additionally, spectral norm regularization has been shown to reduce overfitting by preventing the network from becoming overly sensitive to high-frequency features or noise in the training data. This is particularly important for denoising tasks, where the network must generalize well across a wide range of noise realizations and levels. Lastly, spectral norm regularization helps with smooth conditioning on the noise level $\sigma$. Both the Predict/Update networks and RevNet lifting pairs condition their transformations on the noise level $\sigma$. Spectral norm regularization prevents these conditioning mechanisms from introducing instabilities when interpolating or extrapolating across noise levels.

To estimate $||W||_2$ efficiently during training, a power iteration method is employed, providing a fast and differentiable approximation of the largest singular value. This allows the spectral norm loss to be integrated into the training objective alongside the supervised denoising loss.

### 3.2.4 Detailed Denoiser

After refinement via lifting steps, the detailed component $\mathbf{d}'$ still contains residual noise that must be further attenuated before reconstruction. For this purpose, a convolutional learned iterative shrinkage-thresholding algorithm (CLISTA) denoiser is employed. The CLISTA network is designed to leverage sparsity priors within a learned dictionary framework, providing an efficient and adaptive denoising module tailored to the structure of the detailed signal.

The CLISTA denoiser is motivated by the classical convolutional Basis Pursuit Denoising (BPDN) problem, which seeks a sparse representation of the noisy detail signal $\mathbf{d}'$ in terms of an overcomplete convolutional dictionary:

$$\min_{\mathbf{z}} \frac{1}{2}\left\|\mathbf{d}' - W_s * \mathbf{z}\right\|_2^2 + \lambda\|\mathbf{z}\|_1,$$

where $W_s$ is the learned synthesis dictionary, $\mathbf{z}$ are the sparse feature maps, and $\lambda$ controls the sparsity penalty.

> **Figure 3.5.** The CLISTA denoising network, taken from the original WINNet paper [1].  *(figure omitted; see the PDF)*

Solving this optimization problem directly is computationally expensive. Instead, CLISTA approximates the solution using a learned unrolled iterative shrinkage-thresholding algorithm (ISTA), where each iteration is implemented as a trainable layer of a neural network.

The CLISTA network performs $T$ unrolled iterations of the following form:

$$\mathbf{z}^{(t+1)} = \mathcal{S}_{\lambda_t}\left(\mathbf{z}^{(t)} + W_a * \left(\mathbf{d}' - W_s * \mathbf{z}^{(t)}\right)\right),$$

where $W_a$ is the learned analysis convolutional dictionary, $\mathcal{S}_{\lambda_t}$ denotes a soft-thresholding operator with threshold $\lambda_t$, and $\lambda_t$ is learnable and conditioned on the noise level $\sigma$

The initial estimate $\mathbf{z}^{(0)}$ is typically initialized to zero.

After $T$ iterations, the final sparse codes $\mathbf{z}^{(T)}$ are projected back into the signal domain via the synthesis dictionary:

$$\hat{\mathbf{d}} = W_s * \mathbf{z}^{(T)},$$

yielding the denoised detail component $\hat{\mathbf{d}}$.

To adaptively modulate the sparsity thresholds across varying noise levels, the thresholds $\lambda_t$ at each iteration are conditioned on the noise level parameter $\sigma$. This allows the network to apply stronger shrinkage under high noise conditions and preserve more signal content when noise is low:

$$\lambda_t(\sigma) = \alpha_t\cdot\log(1 + \beta_t\sigma),$$

where $\alpha_t$ and $\beta_t$ are learnable parameters.

To stabilize the learned dictionaries and ensure consistent behaviour as $\sigma \to 0$, an orthogonality regularization is imposed between the analysis and synthesis dictionaries. The goal is to enforce approximate inverse relationships such that:

$$W_s * W_a \approx I,$$

where $I$ is the identity operator. This encourages the network to behave as an identity mapping in the absence of noise, thereby minimizing unnecessary signal distortion during denoising. The orthogonality loss is formulated as:

$$\mathcal{L}_{\text{ortho}} = \|W_s * W_a - I\|_F^2,$$

where $\|\cdot\|_F$ denotes the Frobenius norm.

The CLISTA denoiser offers several key benefits for this supervised denoising model. Firstly, the sparse prior encourages selective removal of noise while preserving fine structures in the detail component. Unlike fixed transforms, the convolutional dictionaries $W_a$ and $W_s$ are jointly optimized for the data distribution. Moreover, the soft-thresholds condition the model on the noise level, allowing it to dynamically adjust its denoising strength in response to varying noise levels.

> **Figure 3.6.** Overview of the full architecture for TinyDiffusion (lifting denoiser).  *(figure omitted; see the PDF)*

### 3.2.5 Conditioning on Noise Level

In diffusion models and their denoising counterparts, it is necessary to condition the model on some representation of the noise level, which can either be specified directly as a noise standard deviation $\sigma$, or indirectly via a diffusion timestep $t$. Conventionally, UNet-based diffusion models are conditioned on the discrete or continuous timestep $t$, whereas the Lifting Denoisers developed in this work were originally designed to operate directly with the noise level $\sigma$.

During the forward diffusion process, the relationship between the timestep $t$ and the noise level $\sigma$ is generally known via the noise schedule:

$$\sigma[t] = \sqrt{\bar{\alpha}_t},$$

or through other parameterizations depending on the specific diffusion framework (e.g. VP-SDE, VE-SDE, EDM, etc.). Thus, both forms of conditioning are equivalent in principle, but differ in their implementation and design philosophy.

In order to unify training procedures and facilitate fair comparisons between different model architectures, it is desirable to adopt a consistent conditioning interface where all models receive the timestep $t$ as input. This ensures compatibility with standard diffusion pipelines, simplifies the training and evaluation codebase, and makes it straightforward to directly compare UNets and Lifting Denoisers under identical training conditions.

However, because the Lifting Denoisers were originally constructed to operate with explicit $\sigma$-based conditioning, a backward-compatible solution was necessary. To achieve this, a lookup buffer is introduced that maps timesteps $t$ to their corresponding $\sigma[t]$ values:

$$\mathrm{Buffer} : t \mapsto \sigma[t].$$

At runtime, when a timestep $t$ is provided as the conditioning signal, the Lifting Denoiser queries the precomputed buffer to obtain $\sigma[t]$, which is then used for conditioning the internal modules such as the Predict/Update Nets (via learned soft-threshold functions), the RevNet Lifting Pair (via FiLM conditioning), and the CLISTA denoiser (via adaptive sparsity thresholds).

This strategy allows the Lifting Denoisers to preserve their original $\sigma$-based design while remaining compatible with diffusion model training protocols that operate on timesteps $t$. The buffer of $\sigma[t]$ values must be initialized before training begins, using the known noise schedule of the diffusion process.

Finally, the full network architecture for the lifting denoiser is shown in Figure 3.6. By adopting this unified conditioning framework, both UNet and Lifting Denoiser architectures can be trained and evaluated under a common interface, simplifying experimental workflows and enabling fair performance comparisons.
