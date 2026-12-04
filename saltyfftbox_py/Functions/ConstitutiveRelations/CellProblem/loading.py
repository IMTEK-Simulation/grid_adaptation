# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute loading with imposed macroscopic stress direction

# This comes from the article :
# A numerical method for computing the overall response of nonlinear composites with complex microstructure
# From Moulinec and Suquet in 1998, Appendix B.

import numpy as np
from average import average
from INVelasticity import INVelasticity
from expand import expand

def loading(l0,m0,Sig0,ti,sig,eps,Grid):

   Sig0 = np.ravel(Sig0) # Matlab vector (linear indexing)

   DSig = np.ravel(average(INVelasticity(l0,m0,sig)-eps))
   Proj = DSig[0]*Sig0[0]+DSig[1]*Sig0[1]+DSig[2]*Sig0[2]+2*(DSig[3]*Sig0[3]+DSig[4]*Sig0[4]+DSig[5]*Sig0[5])
   num = ti+Proj

   C0invS0 = np.ravel(average(INVelasticity(l0,m0,expand(Sig0,Grid))))
   den = C0invS0[0]*Sig0[0]+C0invS0[1]*Sig0[1]+C0invS0[2]*Sig0[2]+2*(C0invS0[3]*Sig0[3]+C0invS0[4]*Sig0[4]+C0invS0[5]*Sig0[5])

   ki = num/den
   Epsi = ki*INVelasticity(l0,m0,expand(Sig0,Grid)) - expand(DSig,Grid)
   return Epsi,ki
