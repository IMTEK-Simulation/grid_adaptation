# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute inverse elastic consitutive relation

import numpy as np

def INVelasticity(l,m,s):
   dim = np.shape(s)
   e = np.zeros(dim)
   a=1/(2*m); b=l/(2*m*(3*l+2*m))
   Tr=s[:,:,:,0]+s[:,:,:,1]+s[:,:,:,2]
   e[:,:,:,0]=a*s[:,:,:,0]-b*Tr; e[:,:,:,1]=a*s[:,:,:,1]-b*Tr; e[:,:,:,2]=a*s[:,:,:,2]-b*Tr
   e[:,:,:,3]=a*s[:,:,:,3]; e[:,:,:,4]=a*s[:,:,:,4]; e[:,:,:,5]=a*s[:,:,:,5]
   return e
