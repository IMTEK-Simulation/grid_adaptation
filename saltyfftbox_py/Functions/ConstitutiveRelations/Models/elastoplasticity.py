# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute elasto-plastic constitutive relation with radial return
# In this implementation, there is no hardening

# @input
#  l,m    : Lam\'e coefficients lambda and mu
#  y      : Yield stress
#  en     : strain at current increment
#  signm1 : stress at previous increment
#  enm1   : strain at previous increment
#  pnm1   : cumulted plasticity variable at previous increment
#
# @output
#  sign : stress at current increment
#  pn   : cumulated plasticity at current increment

import numpy as np
from trace import trace
from dev import dev

def elastoplasticity(l,m,y,en,signm1,enm1,pnm1):

   dim = np.shape(signm1)
   sign = np.zeros(dim)

   snm1 = signm1 + np.expand_dims(2*m,-1)*(en-enm1) # Initial guess for current stress (only deviatoric part)
   st = dev(snm1)

   sigeqt = np.sqrt((3/2)*( st[:,:,:,0]**2+st[:,:,:,1]**2+st[:,:,:,2]**2+2*(st[:,:,:,3]**2+st[:,:,:,4]**2+st[:,:,:,5]**2) )) # Equivalent stress: sqrt(3/2) * st:st

   ind = (sigeqt<y) # Boolean: true where sigeqt is lower than yield stress

   pn = pnm1*ind + (pnm1+(sigeqt-y)/(3*m))*(1-ind) # Compute plastic increment
   sn = st*ind[...,None] + (np.expand_dims(y/sigeqt,-1)*st)*(1-ind[...,None]) # update stress (radial return, still only the deviatoric part)

   Tr = trace(signm1)+(3*l+2*m)*trace(en-enm1) # Update with hydrostatic part (which has a full elastic response)
   sign[:,:,:,0]=(1/3)*Tr+sn[:,:,:,0]; sign[:,:,:,1]=(1/3)*Tr+sn[:,:,:,1]; sign[:,:,:,2]=(1/3)*Tr+sn[:,:,:,2] # Diagonal terms
   sign[:,:,:,3]=sn[:,:,:,3]; sign[:,:,:,4]=sn[:,:,:,4]; sign[:,:,:,5]=sn[:,:,:,5] # Non-diagonal terms : no effect of hydrostatic
   return sign,pn
