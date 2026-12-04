# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Get smooth interface between matrix and inclusions

import numpy as np
from scipy.ndimage import gaussian_filter
from grad import grad

def interface(k,Grid):

   kfilt = gaussian_filter(k,3,mode='wrap',truncate=2.0) # Equivalent of Matlab's imgaussfilt(k,3,'Padding','circular')
   gkfilt = grad(kfilt,Grid)
   sg = np.sqrt(1+gkfilt[:,:,:,0]**2+gkfilt[:,:,:,1]**2+gkfilt[:,:,:,2]**2)
   return sg
