# Thesis: TinyDiffusion, Model-Inspired and Efficient Image Generation

Markdown conversion of the author's MEng report (Imperial College London, 2025; the title page says
"Interim Report"). The text and equations are transcribed from the PDF; figures are not included
(each is a placeholder with its caption), and the author's student number is omitted. The PDF is
the authoritative version. Checked against the PDF in December 2026: a word and number comparison
with the PDF text layer found no missing or added prose and every decimal number matches, and two
page-by-page read-throughs of the page images reported no transcription errors. Equations were
only checked by those read-throughs, not by a tool. Report typos or mismatches as issues.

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
- Section 4.5.5 puts the CLISTA detail denoiser at about 1M parameters and the UNet one at about
  3M. Table 4.1 shows 170k parameters for the CLISTA-only models and totals of 1.60M (CLISTA) vs
  3.88M (UNet), a difference of 2.28M.
- Section 4.5.1 and Table 4.1 use the same DCT rows, but the DCT patch size behind "144" and "9"
  detail channels is not stated anywhere in the report.
- Section 3.2.2 describes the learnable operator as an over-complete frame with Haar-initialised
  filters. The code (`CayleySplitMerge`) is a different operator, see the next section.

## Erratum (added with the repository, not part of the report)

- The DCT and stationary-Haar split-merge operators used for the chapter 4 and chapter 5 results
  did not reconstruct their input exactly, contrary to the text of section 3.2.2. Details:
  [splitmerge-invertibility.md](splitmerge-invertibility.md).
- Affected: Table 4.1 rows with DCT or Haar SWT, Figures 4.1 to 4.4, 4.8 and 4.9, and the two
  TinyDiffusion rows and columns of Tables 5.1 and 5.2 and Figures 5.3 and 5.4. Unaffected: the UNet
  baselines and the Haar DWT rows. Full table: [thesis-audit.md](thesis-audit.md).
- The reported numbers are measurements of the architecture as it was run. They have not been
  re-run at thesis scale. A CPU rerun with exact operators (Fashion-MNIST, 3 seeds) keeps the
  direction of the SWT claim at t=250 but shrinks the margin to about 2.2 dB, and plain Haar wins at
  t=0: [ablation_splitmerge.md](ablation_splitmerge.md).
- An earlier version of this repository's README quoted a gap of about 3 dB from the same ablation
  run with the old operators. That figure is withdrawn.
