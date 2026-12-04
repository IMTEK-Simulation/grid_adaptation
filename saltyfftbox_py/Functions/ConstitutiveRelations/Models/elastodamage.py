# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute elasto-damage constitutive relation.
# The Law is a micmac of stuff found in Ambati, M., Gerasimov, T., & De Lorenzis, L. (2015). A review on phase-field models of brittle fracture and a new fast hybrid formulation. Computational Mechanics, 55, 383-405.
# Gc: Damage parameter # TODO: what is its name?
# lendam: Damage characteristic length

import numpy as np
from trace import trace
from dev import dev

def elastodamage(l,m,Gc,lendam,en,dnm1):

   dim = np.shape(en) # Get the matrices dimension
   N1 = dim[0]; N2 = dim[1]; N3 = dim[2]
   zz = np.zeros((N1,N2,N3))

   Treps = trace(en)
   Trp = np.maximum(zz,Treps) # Positive trace (pixels in traction)
   Trm = np.minimum(zz,Treps) # Negative trace (pixels in compression)
   K = l + 2*m/3       # This is the compressibility coefficient. In plane strain 2D its normally (l + 2*m/2). TODO: see how to pass that information

   ed   = dev(en) # Strain deviator
   eeq2 = (ed[:,:,:,0]**2 + ed[:,:,:,1]**2 + ed[:,:,:,2]**2 +
          2*ed[:,:,:,3]**2 + 2*ed[:,:,:,4]**2 + 2*ed[:,:,:,5]**2) # This is (ed:ed)

   psip = .5*K*Trp**2 + m*eeq2 # TODO: factor 2?

   intqtt = 2*lendam/Gc * psip # This is an intermediate quantity. No idea if it has a physical sense. TODO: understand if Gc/lendam can be taken as a parameter in itself. TODO: read a book :P
   dloc = np.maximum( intqtt / (1+intqtt), dnm1 ) # Max because damage can only increase.
   dn = dloc # No convolution
   s2 = (1-dn)**2 # This is a factor to put before the stiffness

   sd = np.expand_dims(s2*(2*m),-1)*ed # Deviatoric stress
   sh = s2*K*Trp + K*Trm # Hydrostatic stress. Damage influences traction (and shear) but not compression

   # Populate total stress
   sign = np.zeros(dim)
   sign[:,:,:,0] = sh; sign[:,:,:,1] = sh; sign[:,:,:,2] = sh
   sign = sign + sd
   return sign,dn
