# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Blur a target density function and apply movemesh to it.
# The algo finds by dichotomy the minimal blur factor to have proper convergence
# Note that it is not exactly dichotomy as actually using highly blurred computations as initialization allows to get better convergence

# @imput
 # grid0      : regular grid dataset /!\ As it, this only works for 2D grids
  # X,Y,Z                : points coordinates
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
 # densitable : target density function
 # TolMA      : Monge-Ampere equation target residual
 # deltaD     : stagnation criterion on the blur factor
 # blurf      : initia/target blur factor
 # amax       : maximal density
 # amin       : minimal density
 # nitpr      : nb of dichotomy iterations
 # bounds     : boundaries of the rectangular domain (structure)
  # xmin,ymin
  # xmax, max
 # waitB      : boolean. if true the waitbars will be displayed
 # hermite    : if true, use Hermite interpolation. Else, use Lagrange. Hermite usually works better with smooth fields

# @output
 # gridm : adaptive grid dataset
 # blurw : achieved blur level

# Note on hermite parameter:
# tl;dr: Attention, Hermite is not strictly superior to Lagrange.
# Hermite interpolation assumes derivability of the field, which may or not be true for densitable
# However, once the target density has been blurred, it becomes smooth.
# So you should use Hermite if you expect the convergence to require heavy blurring
# or if your densitable is smooth in the first place.
# If both those condition are false, Lagrange might achieve slightly better performances. Or not...
# TODO: all these affirmations require more systematic testing however

import warnings
import numpy as np
from fourierBlur import fourierBlur
from movemesh2 import movemesh2

def blurNMove(grid0,densitable,TolMA,deltaD,blurf,amax,amin,nitpr,bounds,waitB,hermite):

   bluri = blurf # itialize blur factor
   phi0 = np.zeros((grid0.N1,grid0.N2,grid0.N3)) # Initialize potential
   phi = phi0

   blurp = np.inf # This one stores the previous success
   nConsSuc = 0 # This stores the number of consecutive successes

   blurfailures = []      # All the computations that failed
   blursuccesse = []      # All the computations that worked.

   gridm = grid0 # Initialize morphed grid

   for iter in range(1,nitpr+1):

      print( 'Blur factor: ' + '%g' % bluri )

      # Filtering of the control function
      ControlFct0 = fourierBlur(densitable,bluri)

      # Scaling
      minV=np.min(ControlFct0); maxV=np.max(ControlFct0)
      ControlFct=amax*(ControlFct0-minV)/(maxV-minV) + amin*(ControlFct0-maxV)/(minV-maxV) # Scale
      ControlFct = ControlFct*(np.sum(1/ControlFct)/grid0.nelems) # Normalize
      target = ControlFct

      gridt,errlistMA,nitCGeff,steps,phi,stepmultt,err0 = movemesh2(grid0,target,phi0,TolMA,1,bounds,waitB,hermite) # (try to) Solve Monge-Ampere equation

      if errlistMA[-1]/err0 < TolMA: # Minimization is a success
         phi0 = phi # Prepare initialization of next iteration (if applicable)
         gridm = gridt # Update solution
         blursuccesse = blursuccesse + [bluri]
         blurfailures = [b for b in blurfailures if not (b>=bluri)] # All the biggest ones are no failures anymore
         nConsSuc = nConsSuc + 1
         if abs(bluri-blurf) < 1e-6: # We arrived at target blur factor
            break
         else:
            blurc = max(blurfailures) # Next candidate is the last failure
            if ((blurp-bluri) <= (bluri-blurc)) and (nConsSuc <= 10): # See if the next step is bigger than previous one. If we got 10 successes in a row, we try to increase the step
               blurc = 2*bluri-blurp # Keep a constant step
            blurp = bluri # Store previous one
            bluri = blurc # Update
      else: # Minimization failed: use bigger blur factor
         blurfailures = blurfailures + [bluri]
         nConsSuc = 0
         if len(blursuccesse) == 0:
            if bluri < .001: # If it was very small, just put it to 1
               bluri = 1
            else:
               bluri = 2*bluri # We dont know what blur level is right: Just randomly increase blur factor. TODO: prevent it to be too big
         else:
            bluro = bluri # Previous value
            bluri = .5*( max(blurfailures) + min(blursuccesse) ) # increase blur coefficient a bit
            if abs(bluro-bluri) < deltaD:  # delta is too small: break
               warnings.warn('Delta is too small. MA algorithm is feeling lazy. Bye!')
               break

   # Indicate which blur factor did work
   if len(blursuccesse) == 0:
      blurw = np.inf
   else:
      blurw = min(blursuccesse)

   return gridm,blurw,phi
