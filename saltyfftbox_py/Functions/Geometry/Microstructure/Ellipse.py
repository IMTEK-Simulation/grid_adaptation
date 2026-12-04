# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Ellipsoidal inclusion

# @input
#  X,Y : grid
#  a1, a2 : semi-axes of the ellipse
#  theta :
#
# @output
#  Incl : boolean matrix which is `true` inside the ellipse and false outside

import numpy as np

def Ellipse(X,Y,a1,a2,theta):
   Xc=0.; Yc=0. # Center of the ellipse
   Incl = ( ((((X-Xc)*np.cos(theta)+(Y-Yc)*np.sin(theta))/a1)**2 + (((X-Xc)*np.sin(theta)-(Y-Yc)*np.cos(theta))/a2)**2 ) <= 1  )
   return Incl
