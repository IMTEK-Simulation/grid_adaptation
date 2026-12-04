# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute regularized contact constitutive relation.
# There is a cubic stiffness on the negative part of the hydrostatic strain (beta)
# And elasticity everywhere else
# If l and m tend towards zero and beta towards infinity, the behavior tends towards perfect contact

import numpy as np
from trace import trace
from dev import dev

def regularized_contact(l,m,bet,en):

   dim = np.shape(en) # Get the matrices dimension
   N1 = dim[0]; N2 = dim[1]; N3 = dim[2]
   zz = np.zeros((N1,N2,N3))

   Treps = trace(en)
   Trp = np.maximum(zz,Treps) # Positive trace (pixels in traction)
   Trm = np.minimum(zz,Treps) # Negative trace (pixels in compression)
   K = l + 2*m/3       # This is the compressibility coefficient. In plane strain 2D its normally (l + 2*m/2). TODO: see how to pass that information

   ed   = dev(en) # Strain deviator

   sd = np.expand_dims(2*m,-1)*ed # Deviatoric stress
   sh = K*Treps + bet*Trm**3 # Hydrostatic stress.
   # sh = K*Treps/(1+Treps/eps0)

   # Populate total stress
   sign = np.zeros(dim)
   sign[:,:,:,0] = sh; sign[:,:,:,1] = sh; sign[:,:,:,2] = sh
   sign = sign + sd
   return sign
