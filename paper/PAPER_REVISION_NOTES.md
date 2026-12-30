# Paper revision overlay

The local improvement package contains the revised six-page IEEEtran manuscript at `paper/main.tex` and the compiled PDF at `paper/IEEE_Paper_Improved.pdf`. The existing repository manuscript has not been replaced on this branch because the GitHub connector supports UTF-8 text file writes but not binary PDF asset uploads. The complete local files remain in the downloadable `MAPRT_Local_Improvements.zip` supplied with this work.

## Targeted manuscript changes

1. Clarifies the row-orthogonal signaling assumption for the canonical matched-filter model and separates the finite-L i.i.d. Gaussian waveform conditioning discussion.
2. Explains the Gaussian-prior normalization penalty in the localization score.
3. Limits the robust beamforming claim to the finite candidate cells actually evaluated.
4. Rewrites the projected Block OMP score with post-projection residual, atom, and prior-weighted SNR definitions.
5. Identifies the reported simulation results as the quick profile and explicitly notes that the full multi-seed profile is not reported.

## Formatting

The local revision preserves the existing IEEEtran class and does not intentionally change the font, margins, section order, figure/table environments, or spacing declarations.

## Author action

Before merging or submitting, compile the local `paper/main.tex`, inspect the PDF against the current repository paper, confirm the OMP notation against the final implementation, and complete the multi-seed validation.
