# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Inverse Fourier transform (symmetrized)
# Rem: the deal with fftshift puts the zero frequencies at the center of the spectrum.
# Its purpose is to "look" better when displaying the spectrum

import numpy as np

def ITF(F):
   C = np.real(np.fft.ifftn(np.fft.ifftshift(F))) # Equivalent of Matlab's ifftn(...,'symmetric')
   return C
