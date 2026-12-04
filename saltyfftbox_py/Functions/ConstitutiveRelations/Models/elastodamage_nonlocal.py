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
# The Law is a micmac of stuff found in Ambati, M., Gerasimov, T., & De Lorenzis, L. (2015). A review on phase-field models of brittle fracture and a new fast hybrid formulation. Computational Mechanics, 55, 383-405. The goal was to implement stuff in section 3.3

# Gc: Crack energy
# lendam: Damage characteristic length
# cmask: convolution normalization mask. Its value is 1 on points that are damagable and 0 everywhere else. This avoids boundary effects.
# Grid: computation grid for the smoothing step. # TODO: remove
# Remark: dnm1 is unused with this particuliar constitutive law
# cpt_secant: if true, the secant tangent law is computed

import numpy as np
from types import SimpleNamespace
from trace import trace
from dev import dev
from TF import TF
from ITF import ITF
from elasticity_km import elasticity_km

def elastodamage_nonlocal(const_law,en,Hpnm1,Grid,dnm1,cpt_secant=False):

   if hasattr(const_law,'restif'): # Unpack facultative residual stiffness
      kr = const_law.restif
   else:
      kr = 0

   # Unpack data
   elas   = const_law.elas; l = elas.lambda_; m = elas.mu
   Gc     = const_law.Gc
   lendam = const_law.lendam
   cmask  = const_law.cmask
   kernel = const_law.kernel

   dim = np.shape(en) # Get the matrices dimension
   N1 = dim[0]; N2 = dim[1]; N3 = dim[2]
   zz = np.zeros((N1,N2,N3))

   Treps = trace(en)
   Trp = np.maximum(zz,Treps) # Positive trace (pixels in traction)
   Trm = np.minimum(zz,Treps) # Negative trace (pixels in compression)
   K = l + 2*m/3       # This is the compressibility coefficient. Rem: In plane strain 2D it would be (l + 2*m/2).

   ed   = dev(en) # Strain deviator
   eeq2 = (ed[:,:,:,0]**2 + ed[:,:,:,1]**2 + ed[:,:,:,2]**2 +
          2*ed[:,:,:,3]**2 + 2*ed[:,:,:,4]**2 + 2*ed[:,:,:,5]**2) # This is (ed:ed)

   psip = .5*K*Trp**2 + m*eeq2

   Hpn = np.maximum(psip,Hpnm1) # max of the energy over time

   intqtt = 2*lendam * Hpn/Gc # This is an intermediate quantity. No idea if it has a physical sense.
   dloc = intqtt/(1+intqtt)

   Fmask = TF(cmask)         # Fourier mask
   Ficov = Fmask*kernel      # Multiplication in Fourier space
   intc = ITF(Ficov)         # Local integral of the convolution kernel

   maxc = np.max(intc)
   intc[intc<1e-6*maxc] = maxc  # Values that are too small (or negative) are put to max. This effectively disables the damage in those points.

   Fdl = TF(dloc)         #
   Fdn = Fdl*kernel       # Convolution.
   dn  = ITF(Fdn)         #
   dn = cmask*dn  # TODO: decide if that is necessary (ensure there is no damage outside of the mask)

   dn = dn/intc # Normalization
   #dn = np.maximum(dn,dnm1) # Max because damage can only increase. # TODO: remove bcause Hpn
   dn = np.minimum(dn,1) # Stability. TODO: is that necessary?
   dn = np.maximum(dn,0) # Stability. TODO: is that necessary?

   s2 = (1-dn)**2 # This is a factor to put before the stiffness. TODO: see if a residual stiffness is needed for convergence...
   s2 = s2 + kr  # Regularize damage variable (kr is supposed to be <<1)

   sd = np.expand_dims(s2*(2*m),-1)*ed # Deviatoric stress
   sh = s2*K*Trp + K*Trm # Hydrostatic stress. Damage influences traction (and shear) but not compression

   # Populate total stress
   sign = np.zeros(dim)
   sign[:,:,:,0] = sh; sign[:,:,:,1] = sh; sign[:,:,:,2] = sh
   sign = sign + sd

   # Secant law
   if cpt_secant:
      indTr = np.where(Treps.ravel(order='F')>0)[0] # Find voxels in traction (vector format for the find)

      mloc = m*s2                                    # Shear is impacted by damage.
      Kloc = np.ravel(K,order='F').copy()            # By default, K is not impacted...
      Kloc[indTr] = np.ravel(K,order='F')[indTr]*s2.ravel(order='F')[indTr] # ...except for traction
      Kloc = np.reshape(Kloc,(N1,N2,N3),order='F')   # Tensor format

      secant_law = SimpleNamespace()
      secant_law.kappa = Kloc; secant_law.mu = mloc
      secant_law.funct = elasticity_km
   else:
      secant_law = 0

   return sign,Hpn,dn,secant_law
