# 1 Introduction

## 1.1 Motivation

Denoising diffusion probabilistic models (DDPMs) generate high-quality images but are large and challenging to train. They contain several million parameters, which require substantial computational resources for training and inference. This demand for high-performance computing clusters or cloud resources is costly and limits accessibility. Moreover, the iterative denoising process in diffusion models results in slower sampling times. Generating an image takes a long time due to the large number of parameters and time steps involved.

Moreover, wavelet lifting schemes and sparsity-promoting priors can be used to produce compact and interpretable image representations. Invertible neural networks extend these ideas by enabling lossless, memory-efficient transformations that preserve information flow during both training and inference. The wavelet-inspired invertible network (WINNet) [1] is a denoising model that combines a lifting-based multiresolution analysis, invertible coupling layers, and a sparsity-driven CLISTA.

This thesis explores the development of TinyDiffusion, a lightweight yet expressive diffusion model that draws on the methods and techniques used in WINNet. The hypothesis is that a TinyDiffusion can yield comparable performance to the standard UNet backbone used in the original DDPM paper [2], while offering significant reductions in parameter count, floating point operations (FLOPs), and wall-clock sampling time.

## 1.2 Objectives and Deliverables

The project pursues the following objectives:

- **Architectural design** - Formulate TinyDiffusion, a compact denoising network that (i) decomposes an input image into coarse and detail sub-bands via learned invertible lifting steps and (ii) denoises only the detail component with before perfect reconstruction.

- **Diffusion adaptation** - Extend the network to a full diffusion model by (i) re-parameterising the training objective to predict the clean signal $x_0$ instead of the noise term, (ii) injecting continuous time conditioning through the noise standard deviation $\sigma(t)$. and (iii) supporting deterministic DDIM sampling.

- **Experimental evaluation** - Train supervised denoisers and diffusion models on CIFAR-10 and benchmark them against size-matched and full-scale UNet baselines. Evaluation metrics for diffusion models include FID; metrics for supervised denoisers include PSNR, structural similarity (SSIM), and mean-squared error (MSE).

- **Open-source artefacts** - Release code, hyperparameter configurations, and pretrained checkpoints to facilitate reproducibility and future research. The code for this project can be found at `https://github.com/leejianrong/TinyDiffusion.git`

## 1.3 Thesis Outline

Chapter 2 surveys the theoretical foundations of diffusion models, acceleration techniques, and invertible lifting-based denoisers, situating the present work within the broader literature.

Chapter 3 describes the modifications required to adapt WINNet to the supervised denoising and diffusion tasks. It goes into detail on the architectural details of the proposed lifting denoiser.

Chapter 4 isolates the supervised denoising task, detailing data preparation, training procedure, baseline selection, and metric suite, followed by a quantitative and qualitative comparison between the proposed lifting denoiser and UNet variants.

Chapter 5 deals with the diffusion task, detailing training procedure and baseline selection, followed by a quantitative and qualitative comparison between TinyDiffusion and UNet variants.

Chapter 6 concludes with a summary of findings, limitations, and avenues for future research, including potential extensions to higher-resolution data and conditional generation scenarios.

Chapter 7 addresses the importance of effective communication in this project, and the environmental and social impact of the project.
