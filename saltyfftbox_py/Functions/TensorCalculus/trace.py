# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Trace operator
# Rem: this module shadows Python's standard "trace" module, as the Functions folders are put first in sys.path

import numpy as np

def trace(c):
   if len(np.shape(c))==4: # Voigt notation
      tr = c[:,:,:,0] + c[:,:,:,1] + c[:,:,:,2]
   elif len(np.shape(c))==5: # Matrix notation
      tr = c[:,:,:,0,0] + c[:,:,:,1,1] + c[:,:,:,2,2]
   return tr
