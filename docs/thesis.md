# Thesis: TinyDiffusion, Model-Inspired and Efficient Image Generation

Markdown conversion of the author's MEng report (Imperial College London, 2025; the title page says
"Interim Report"). The text and equations are transcribed from the PDF; figures are not included
(each is a placeholder with its caption), and the author's student number is omitted. The PDF is
the authoritative version. The transcription has not been fully proofread: report typos or
mismatches as issues.

**Licence.** The report is made available under Creative Commons Attribution Non-Commercial
No Derivatives, as its own copyright declaration says. The repository's MIT licence covers the code,
not these files.

Chapters:

0. [Front matter](thesis/00-front-matter.md)
1. [Introduction](thesis/01-introduction.md)
2. [Background](thesis/02-background.md)
3. [Implementation](thesis/03-implementation.md)
4. [Supervised denoising experiments](thesis/04-supervised-denoising.md)
5. [Diffusion experiments](thesis/05-diffusion-experiments.md)
6. [Future work](thesis/06-future-work.md)
7. [Reflections](thesis/07-reflections.md)
8. [Acknowledgement](thesis/08-acknowledgement.md)
9. [Conclusions](thesis/09-conclusions.md)
10. [Appendix](thesis/10-appendix.md) (qualitative image grids only; figures omitted)
11. [Bibliography](thesis/99-bibliography.md)

## Where the code has moved on

The report predates the operator fix (PR #19). The code the experiments ran on had split-merge
operators (`haar_redundant`, `learnable`, `dct`) that did not reconstruct exactly, see
[docs/splitmerge-invertibility.md](splitmerge-invertibility.md). The chapter 4 and 5 results involving those operators have not been re-run at thesis scale; a
small CPU rerun is in [docs/ablation_splitmerge.md](ablation_splitmerge.md).
Which tables and figures are affected: [thesis-audit.md](thesis-audit.md).

## Inconsistencies in the source, kept as written

- Table 5.2 gives 18 hours for TinyDiffusion (UNet) while section 5.5.2 says 6 hours.
- Section 5.2 says 3 coarse and 10 detail channels; chapter 4 uses 9 detail channels.
- Section 4.2.2 lists its models as having 4 RevNet lifting steps, the same as 4.2.3.
- The appendix has no captions; its 28 image grids are listed in PDF order under the A.1 headings.
