# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Solve heat equation (for mesh density)

import numpy as np
from TF import TF
from ITF import ITF

def INVdiffusion(m,dx,dt,Grid):
   theta = np.zeros(np.shape(m))
   beta  = dx**2/(4*dt)
   theta = ITF( TF(m/dt) / (1/dt-beta*(Grid.K1**2+Grid.K2**2+Grid.K3**2)) )
   return theta
