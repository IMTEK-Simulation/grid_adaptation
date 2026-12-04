# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# This function solves a 3D elasto-plasticity problem with:
# Isotropic elasticity
# No Hardening (just a Yield stress)
# Fixed-Point method
# Regular mesh

# Note: this function computes all time steps, but only returns last one. # TODO: more versatility
# There is a Time integration scheme in the function

# @imput
 # grid0   : regular grid dataset
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
 # epsM    : Mean strain tensor to impose (in Voigt notation)
 # lambda  : Lame coefficient (tensor because its inhomogeneous)
 # mu      : Lame coefficient
 # yield   : Yield stress
 # lambda0 : Virtual material coefficient (preconditionner)
 # mu0     : idem.
 # Tol     : stopping criterion
 # nit     : maximal number of iterations (alternative stopping criterion)
 # ntimes  : number of (pseudo-)time increments
 # waitB   : shall we display the waitbar? (here: progress printed in the console)

# @output
 # epsi    : strain
 # culp    : updated cumulated plasticity
 # sig     : updated stress
 # reslist : residual for each iteration

import numpy as np
from expand import expand
from div import div
from Gamma0 import Gamma0
from elastoplasticity import elastoplasticity

def elastoplasFP( grid0, epsM, lambda_, mu, yield_, lambda0, mu0, Tol, nit, ntimes, waitB ):

   epsM = np.asarray(epsM)

   # Initialization of stuff that will change with time
   cupl = np.zeros((grid0.N1,grid0.N2,grid0.N3)) # Initialize Cumulated plasticity (i'm pretty sure this is totally useless in the computation except we want to plot its value at the end)
   epsi = np.zeros((grid0.N1,grid0.N2,grid0.N3,6)) # Initialize strain
   sigi = np.zeros((grid0.N1,grid0.N2,grid0.N3,6)) # Initialize stress

   Eps = np.zeros((grid0.N1,grid0.N2,grid0.N3,6)) # This is the mean strain at previous iteration

   # TODO: most of the stuff in the 3 lines above is useless
   epsp = epsi; epspp = epsi # Previous and previous-previous values for epsi
   sigp = sigi  # Previous value for sigma
   cuplp = cupl # Previous value for cumulated plasticity

   for incr in range(1,ntimes+1): # Time loop

      EpsIncr = epsM * (incr/ntimes) # Mean strain at current increment
      Epsp = Eps # Store before modifying
      Eps = expand(EpsIncr,grid0) # Mean strain in tensor format

      eps0 = np.zeros((grid0.N1,grid0.N2,grid0.N3,6))#epsi # Initial guess for strain # TODO: use extrapolation

      epspp = epsp; epsp = epsi #
      sigp = sigi               # Store stuff. TODO: is it at the right place ?
      cuplp = cupl              #

      # Here we enter the fixed point itself
      epsi = eps0 # Initialisation
      sigi,cupl = elastoplasticity(lambda_,mu,yield_,Eps+epsi,sigp,Epsp+epsp,cuplp)

      reslist = np.ones(nit+1)  # error
      sigr,_ = elastoplasticity(lambda_,mu,yield_,Eps,sigp,Epsp+epsp,cuplp) # This is just for computing the reference residual. TODO: decide, maybe the reference should be the one with epsi or this one...
      Equil = div(sigr,grid0) # RHS.
      NormEquil = Equil[:,:,:,0]**2 + Equil[:,:,:,1]**2 + Equil[:,:,:,2]**2
      err = np.sqrt(np.sum(NormEquil)/(grid0.nelems))
      reslist[0] = err
      err0 = err
      j=0

      # Rem: Matlab waitbars are replaced by console output

      while err/err0>Tol:
         j = j+1

         epsi = epsi - Gamma0(lambda0,mu0,sigi,grid0)
         sigi,cupl = elastoplasticity(lambda_,mu,yield_,Eps+epsi,sigp,Epsp+epsp,cuplp)

         Equil = div(sigi,grid0)
         NormEquil = Equil[:,:,:,0]**2 + Equil[:,:,:,1]**2 + Equil[:,:,:,2]**2
         err = np.sqrt(np.sum(NormEquil)/(grid0.nelems))
         reslist[j-1] = err

         if j>=nit: break # Stopping criterion on Iterations number. Never trust the residual.

         if waitB: # Display waitbars (console version)
            c = err/(err0); d = np.log10(c)/np.log10(Tol)
            print('Iteration: '+str(j)+'/'+str(nit)+' ; Relative residual: '+'%g' % (err/err0), end='\r')

      if waitB: print() # Delete waitbars

      reslist = reslist[0:j] # TODO maybe: find a way to store all residual list.

   return epsi,cupl,reslist
