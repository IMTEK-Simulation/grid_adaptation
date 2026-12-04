# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Periodic Interpolation of a field from a regular grid to a set of points
# (ex. an irregular grid)
# Intepolation handles periodicity

# @input
#  grid0 : regular grid (structure)
#  gridm : irregular grid (structure)
#  field0 : field to interpolate
#  bounds : rectangular bounds (structure)
#   xmin,xmax
#   ymin,ymax
#  hermite : if true, use Hermite interpolation. If false, use Lagrange

# @output
#  fieldm : interpolated field

import numpy as np
from TF import TF
from ITF import ITF

def pixelsInterpolation( grid0, gridm, field0, bounds, hermite=False ):

   deltax = bounds.xmax-bounds.xmin
   deltay = bounds.ymax-bounds.ymin
   xm = np.ravel(gridm.X,order='F'); ym = np.ravel(gridm.Y,order='F') # 1D array

   # Limits of the regular grid /!\ its slightly different to xmin, xmax et al.
   X0min = grid0.xmin; X0max = grid0.xmax
   Y0min = grid0.ymin; Y0max = grid0.ymax

   # For each point of gridm, get the 4 regular points around it. /!\ here indices are from 0 to N1-1
   pmx = np.floor( grid0.N1*(xm-X0min)/deltax ) # Previous point (x)
   ppx = pmx+1                                  # Next point (x)
   pmy = np.floor( grid0.N2*(ym-Y0min)/deltay ) # Previous point (y)
   ppy = pmy+1                                  # Next point (y)

   # Normalized coordinates in the rectangle
   ax = grid0.N1*(xm-X0min)/deltax - pmx
   ay = grid0.N2*(ym-Y0min)/deltay - pmy

   # At this stage, some indices are higher than N1 (or N2) or lower than 0
   # Now we have to handle periodicity
   # /!\ here indices are still from 0 to N1-1
   pmx = np.mod(pmx,grid0.N1); ppx = np.mod(ppx,grid0.N1)
   pmy = np.mod(pmy,grid0.N2); ppy = np.mod(ppy,grid0.N2)

   # Multi-Index of the corner points
   # (no +1 here because Python indices go from 0 to N1*N2-1)
   Imm = (pmx + grid0.N1*pmy).astype(int)
   Ipm = (ppx + grid0.N1*pmy).astype(int)
   Imp = (pmx + grid0.N1*ppy).astype(int)
   Ipp = (ppx + grid0.N1*ppy).astype(int)

   if hermite: # Hermite requires the gradient
      Field0   = TF(field0)
      Field0g1 = 1j*grid0.K1*Field0
      Field0g2 = 1j*grid0.K2*Field0
      Field012 = 1j*grid0.K2*Field0g1
      field0g1 = ITF(Field0g1) / (grid0.N1/deltax) # Divide by length of a pixel
      field0g2 = ITF(Field0g2) / (grid0.N2/deltay)
      field012 = ITF(Field012) / (grid0.N1*grid0.N2/deltax/deltay)

   # Perform interpolation itself
   field01 = np.ravel(field0,order='F')

   if hermite:
      H0x = 2*(ax+.5)*(1-ax)**2; H0y = 2*(ay+.5)*(1-ay)**2 # Left value
      H1x = ax*(1-ax)**2;        H1y = ay*(1-ay)**2        # Left derivative
      H2x = 2*(1.5-ax)*ax**2;    H2y = 2*(1.5-ay)*ay**2    # Right value
      H3x = (ax-1)*ax**2;        H3y = (ay-1)*ay**2        # Right derivative

      fieldg1 = np.ravel(field0g1,order='F'); fieldg2 = np.ravel(field0g2,order='F'); field12 = np.ravel(field012,order='F')

      fieldm1 = (H0x*H0y*field01[Imm] + H0x*H2y*field01[Imp] + H2x*H0y*field01[Ipm] + H2x*H2y*field01[Ipp] +
                 H1x*H0y*fieldg1[Imm] + H1x*H2y*fieldg1[Imp] + H3x*H0y*fieldg1[Ipm] + H3x*H2y*fieldg1[Ipp] +
                 H0x*H1y*fieldg2[Imm] + H0x*H3y*fieldg2[Imp] + H2x*H1y*fieldg2[Ipm] + H2x*H3y*fieldg2[Ipp] +
                 H1x*H1y*field12[Imm] + H1x*H3y*field12[Imp] + H3x*H1y*field12[Ipm] + H3x*H3y*field12[Ipp])
                # Rem: do we consider cross-gradient term?

   else: # Lagrange
      fieldm1 = (field01[Imm]*(1-ax)*(1-ay) + field01[Ipm]*ax*(1-ay) +
                 field01[Imp]*(1-ax)*ay + field01[Ipp]*ax*ay)

   # reshape only if grid is actually a grid
   # This allows to perform general interpolation by using an object with only X and Y attributes for gridm
   if hasattr(gridm,'N1'):
      fieldm = np.reshape(fieldm1,(gridm.N1,gridm.N2,1),order='F') # Trailing singleton dimension kept (Matlab [N1,N2] == [N1,N2,1])
   else:
      fieldm = fieldm1

   return fieldm
