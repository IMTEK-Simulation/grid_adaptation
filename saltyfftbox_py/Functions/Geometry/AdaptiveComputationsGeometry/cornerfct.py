# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Analytic monitor function defined through Gaussian distribution

# @inputs
#  X,Y : 2D grid
#  C1,C2 : Coordinates of the corners
#  d0 : characteristic length
#  ampl : maximal value of the function
#
# @output
#  d : monitor function (to be used as target density function)

import numpy as np

def cornerfct(X,Y,C1,C2,d0,ampl):

   d = 1.e5*np.ones(np.shape(X)) # Some big value that will be overwritten by the min. # TODO: use max(Xmax-Xmin,Ymax-Ymin)

   for j in range(len(C1)):
      dint = np.sqrt((X-C1[j])**2+(Y-C2[j])**2) # Distance to corner
      d = np.minimum(d,dint)

   d = ampl/(d0*np.sqrt(2*np.pi)) * np.exp(-(d/d0)**2/2) # Gaussian function
   return d
