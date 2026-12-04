# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Square centered (Obnosov)
#
# @input
#  X,Y : grid points coordinates
#
# @output
#  Incl : boolean matrix, true inside the squared inclusion

def Obnosov( X, Y ):
   Incl = 1.0*(X>=0.25)*(X<=0.75)*(Y>=0.25)*(Y<=0.75)
   return Incl
