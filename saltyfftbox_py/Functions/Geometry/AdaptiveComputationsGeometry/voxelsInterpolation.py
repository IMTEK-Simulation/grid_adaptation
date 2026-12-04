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
# This was separated from pixelsinterpolation to keep performance in 2D case.

# @input
#  grid0 : regular grid (structure)
#  gridm : irregular grid (structure)
#  field0 : field to interpolate
#  bounds : rectangular bounds (structure)
#   xmin,xmax
#   ymin,ymax
#  hermite : if true, use Hermite interpolation. If false, use Lagrange
#  hard   : if true, use Hard interpolation (IE closest point). If false, use Lagrange. TODO: integrate better

# @output
#  fieldm : interpolated field

import numpy as np
from TF import TF
from ITF import ITF

def voxelsInterpolation( grid0, gridm, field0, bounds, hermite=False, hard=False ):

   deltax = bounds.xmax-bounds.xmin
   deltay = bounds.ymax-bounds.ymin
   deltaz = bounds.zmax-bounds.zmin
   xm = np.ravel(gridm.X,order='F'); ym = np.ravel(gridm.Y,order='F'); zm = np.ravel(gridm.Z,order='F') # 1D array

   # Limits of the regular grid /!\ its slightly different to xmin, xmax et al.
   X0min = grid0.xmin; X0max = grid0.xmax
   Y0min = grid0.ymin; Y0max = grid0.ymax
   Z0min = grid0.zmin; Z0max = grid0.zmax

   # For each point of gridm, get the 4 regular points around it. /!\ here indices are from 0 to N1-1
   pmx = np.floor( grid0.N1*(xm-X0min)/deltax ) # Previous point (x)
   ppx = pmx+1                                  # Next point (x)
   pmy = np.floor( grid0.N2*(ym-Y0min)/deltay ) # Previous point (y)
   ppy = pmy+1                                  # Next point (y)
   pmz = np.floor( grid0.N3*(zm-Z0min)/deltaz ) # Previous point (z)
   ppz = pmz+1                                  # Next point (z)

   # Normalized coordinates in the rectangle
   ax = grid0.N1*(xm-X0min)/deltax - pmx
   ay = grid0.N2*(ym-Y0min)/deltay - pmy
   az = grid0.N3*(zm-Z0min)/deltaz - pmz

   # At this stage, some indices are higher than N1 (or N2) or lower than 0
   # Now we have to handle periodicity
   # /!\ here indices are still from 0 to N1-1
   pmx = np.mod(pmx,grid0.N1); ppx = np.mod(ppx,grid0.N1)
   pmy = np.mod(pmy,grid0.N2); ppy = np.mod(ppy,grid0.N2)
   pmz = np.mod(pmz,grid0.N3); ppz = np.mod(ppz,grid0.N3)

   # Multi-Index of the corner points
   # (no +1 here because Python indices go from 0 to N1*N2*N3-1)
   Immm = (pmx + grid0.N1*pmy + grid0.N1*grid0.N2*pmz).astype(int)
   Ipmm = (ppx + grid0.N1*pmy + grid0.N1*grid0.N2*pmz).astype(int)
   Impm = (pmx + grid0.N1*ppy + grid0.N1*grid0.N2*pmz).astype(int)
   Ippm = (ppx + grid0.N1*ppy + grid0.N1*grid0.N2*pmz).astype(int)
   Immp = (pmx + grid0.N1*pmy + grid0.N1*grid0.N2*ppz).astype(int)
   Ipmp = (ppx + grid0.N1*pmy + grid0.N1*grid0.N2*ppz).astype(int)
   Impp = (pmx + grid0.N1*ppy + grid0.N1*grid0.N2*ppz).astype(int)
   Ippp = (ppx + grid0.N1*ppy + grid0.N1*grid0.N2*ppz).astype(int)

   if hermite: # Hermite requires the gradient
      Field0   = TF(field0)
      Field0g1 = 1j*grid0.K1*Field0
      Field0g2 = 1j*grid0.K2*Field0
      Field0g3 = 1j*grid0.K3*Field0
      Field012 = 1j*grid0.K2*Field0g1
      Field013 = 1j*grid0.K3*Field0g1
      Field023 = 1j*grid0.K3*Field0g2
      Field123 = 1j*grid0.K3*Field012
      field0g1 = ITF(Field0g1) / (grid0.N1/deltax) # Divide by length of a pixel
      field0g2 = ITF(Field0g2) / (grid0.N2/deltay)
      field0g3 = ITF(Field0g3) / (grid0.N3/deltaz)
      field012 = ITF(Field012) / (grid0.N1*grid0.N2/deltax/deltay)
      field013 = ITF(Field013) / (grid0.N1*grid0.N3/deltax/deltaz)
      field023 = ITF(Field023) / (grid0.N2*grid0.N3/deltay/deltaz)
      field123 = ITF(Field123) / (grid0.N1*grid0.N2*grid0.N3/deltax/deltay/deltaz)

   # Perform interpolation itself
   field01 = np.ravel(field0,order='F')

   if hermite:
      H0x = 2*(ax+.5)*(1-ax)**2; H0y = 2*(ay+.5)*(1-ay)**2; H0z = 2*(az+.5)*(1-az)**2 # Left value
      H1x = ax*(1-ax)**2;        H1y = ay*(1-ay)**2;        H1z = az*(1-az)**2        # Left derivative
      H2x = 2*(1.5-ax)*ax**2;    H2y = 2*(1.5-ay)*ay**2;    H2z = 2*(1.5-az)*az**2    # Right value
      H3x = (ax-1)*ax**2;        H3y = (ay-1)*ay**2;        H3z = (az-1)*az**2        # Right derivative

      fieldg1 = np.ravel(field0g1,order='F'); fieldg2 = np.ravel(field0g2,order='F'); fieldg3 = np.ravel(field0g3,order='F')
      field12 = np.ravel(field012,order='F'); field13 = np.ravel(field013,order='F'); field23 = np.ravel(field023,order='F')
      fiel123 = np.ravel(field123,order='F')

      fieldm1 = (H0x*H0y*H0z*field01[Immm] + H0x*H2y*H0z*field01[Impm] + H2x*H0y*H0z*field01[Ipmm] + H2x*H2y*H0z*field01[Ippm] +
                 H0x*H0y*H2z*field01[Immp] + H0x*H2y*H2z*field01[Impp] + H2x*H0y*H2z*field01[Ipmp] + H2x*H2y*H2z*field01[Ippp] +
                 H1x*H0y*H0z*fieldg1[Immm] + H1x*H2y*H0z*fieldg1[Impm] + H3x*H0y*H0z*fieldg1[Ipmm] + H3x*H2y*H0z*fieldg1[Ippm] +
                 H1x*H0y*H2z*fieldg1[Immp] + H1x*H2y*H2z*fieldg1[Impp] + H3x*H0y*H2z*fieldg1[Ipmp] + H3x*H2y*H2z*fieldg1[Ippp] +
                 H0x*H1y*H0z*fieldg2[Immm] + H0x*H3y*H0z*fieldg2[Impm] + H2x*H1y*H0z*fieldg2[Ipmm] + H2x*H3y*H0z*fieldg2[Ippm] +
                 H0x*H1y*H2z*fieldg2[Immp] + H0x*H3y*H2z*fieldg2[Impp] + H2x*H1y*H2z*fieldg2[Ipmp] + H2x*H3y*H2z*fieldg2[Ippp] +
                 H1x*H1y*H0z*field12[Immm] + H1x*H3y*H0z*field12[Impm] + H3x*H1y*H0z*field12[Ipmm] + H3x*H3y*H0z*field12[Ippm] +
                 H1x*H1y*H2z*field12[Immp] + H1x*H3y*H2z*field12[Impp] + H3x*H1y*H2z*field12[Ipmp] + H3x*H3y*H2z*field12[Ippp] +
                 #
                 H0x*H0y*H1z*fieldg3[Immm] + H0x*H2y*H1z*fieldg3[Impm] + H2x*H0y*H1z*fieldg3[Ipmm] + H2x*H2y*H1z*fieldg3[Ippm] +
                 H0x*H0y*H3z*fieldg3[Immp] + H0x*H2y*H3z*fieldg3[Impp] + H2x*H0y*H3z*fieldg3[Ipmp] + H2x*H2y*H3z*fieldg3[Ippp] +
                 H1x*H0y*H1z*field13[Immm] + H1x*H2y*H1z*field13[Impm] + H3x*H0y*H1z*field13[Ipmm] + H3x*H2y*H1z*field13[Ippm] +
                 H1x*H0y*H3z*field13[Immp] + H1x*H2y*H3z*field13[Impp] + H3x*H0y*H3z*field13[Ipmp] + H3x*H2y*H3z*field13[Ippp] +
                 H0x*H1y*H1z*field23[Immm] + H0x*H3y*H1z*field23[Impm] + H2x*H1y*H1z*field23[Ipmm] + H2x*H3y*H1z*field23[Ippm] +
                 H0x*H1y*H3z*field23[Immp] + H0x*H3y*H3z*field23[Impp] + H2x*H1y*H3z*field23[Ipmp] + H2x*H3y*H3z*field23[Ippp] +
                 H1x*H1y*H1z*fiel123[Immm] + H1x*H3y*H1z*fiel123[Impm] + H3x*H1y*H1z*fiel123[Ipmm] + H3x*H3y*H1z*fiel123[Ippm] +
                 H1x*H1y*H3z*fiel123[Immp] + H1x*H3y*H3z*fiel123[Impp] + H3x*H1y*H3z*fiel123[Ipmp] + H3x*H3y*H3z*fiel123[Ippp])
                # Rem: is it right to consider cross-gradients terms?

   elif hard:
      fieldm1 = field01[Immm]

   else: # Lagrange
      fieldm1 = (field01[Immm]*(1-ax)*(1-ay)*(1-az) + field01[Ipmm]*ax*(1-ay)*(1-az) +
                 field01[Impm]*(1-ax)*ay*(1-az)     + field01[Ippm]*ax*ay*(1-az)     +
                 field01[Immp]*(1-ax)*(1-ay)*az     + field01[Ipmp]*ax*(1-ay)*az     +
                 field01[Impp]*(1-ax)*ay*az         + field01[Ippp]*ax*ay*az)

   fieldm = np.reshape(fieldm1,(gridm.N1,gridm.N2,gridm.N3),order='F')
   return fieldm
