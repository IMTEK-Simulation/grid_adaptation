# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# This function solves a 3D elasto-damaging problem with:
# Isotropic elasticity
# Fixed-Point method
# Regular mesh

# Note: this function computes all time steps, but only returns last one. # TODO: more versatility
# There is a Time integration scheme in the function
# It is assumed that the time increments are all equal (it would probably be not that hard to change)

# For brittle damage, the cost function happends to be non differentiable, which I believe is the reason why linesearch appears to be useless...
# So instead, we use heavy ball. When convergence is easy, inertia is actually making convergence slower, but else, inertia should be activated.

# @imput
 # grid0        : regular grid dataset
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
 # epsM         : Mean strain tensor to impose (in Voigt notation)
 # const_law    : Constitutive law structure
  # elas   : Elasticity constitutive law structure (containing lambda, mu and an execution function)
  # Gc     : Cracking surfacic energy.
  # lendam : characteristic length for damage
  # cmask  : convolution normalization mask. this mask has value 1 at places where the material is damageable, and 0 elsewhere
  # kernel : Convolution kernel
 # lambda0      : Virtual material coefficient (preconditionner)
 # mu0          : idem.
 # Tol          : stopping criterion
 # nit          : maximal number of iterations (alternative stopping criterion)
 # ntimes       : number of (pseudo-)time increments
 # waitB        : shall we display the waitbar? (here: progress printed in the console)
 # CGPrecond    : integer. 0->no preconditioner; 1->elastic preconditioner; 2->secant preconditioner (1 makes the algorithm mathematcally equivalent to Newton-Krylov with elastic direction)
 # timeStepSave : List of time steps at which one saves the damage map (if overused, this might cause a HUGE performance loss)

# @output
 # epsi         : strain
 # sigi         : stress
 # dama         : damage state
 # sig          : updated stress
 # reslist      : residual for each iteration
 # damaAvHist   : Average damage history
 # sigAvHist    : Average stress history
 # storedEnergy : Total mechanical energy (elastic and anelastic)
 # lastres      : Final relative residual for each time step

import copy
import numpy as np
import scipy.io
from expand import expand
from div import div
from Gamma0 import Gamma0
from elasticityCG_internal import elasticityCG_internal

def elastodamaFP( grid0, epsM, const_law, lambda0, mu0, Tol, nit, ntimes, waitB, CGPrecond, timeStepSave ):

   epsM = np.asarray(epsM)
   getSecant = (CGPrecond==2) # This says if we want to get the behavior law to compute secant law. Only useful for secant preconditioner

   mass = .5 # Heavy ball mass. TODO: integrate better

   # Initialization of stuff that will change with time
   dama = np.zeros((grid0.N1,grid0.N2,grid0.N3)) # Initialize Damage
   epsi = np.zeros((grid0.N1,grid0.N2,grid0.N3,6)) # Initialize strain
   sigi = np.zeros((grid0.N1,grid0.N2,grid0.N3,6)) # Initialize stress

   Eps = np.zeros((grid0.N1,grid0.N2,grid0.N3,6)) # This is the mean strain at previous iteration

   # TODO: most of the stuff in the 5 lines above is useless
   epsp = epsi; epspp = epsi # Previous and previous-previous values for epsi
   sigp = sigi  # Previous value for sigma
   damap = dama # Previous value for damage
   Hpn   = np.zeros((grid0.N1,grid0.N2,grid0.N3)) # Initialize maximal energy over time
   Hpnm1 = Hpn

   damaAvHist   = np.zeros(ntimes) # This will store the history of average damage
   sigAvHist    = np.zeros((ntimes,6)) # History of the average stress
   lastres      = np.zeros(ntimes)
   storedEnergy = 0                    # Total mechanical energy (elastic or not)

   grid0 = copy.copy(grid0) # (Matlab structures are passed by value)
   grid0.J = 1 # This is needed in elastodamage_nonlocal because the constitutive law is non-local

   i = 1j # Rem: in the Matlab code, i is not defined in this function and is thus the imaginary unit

   for incr in range(1,ntimes+1): # Time loop

      EpsIncr = epsM * (incr/ntimes) # Mean strain at current increment
      Epsp = Eps # Store before modifying
      Eps = expand(EpsIncr,grid0) # Mean strain in tensor format

      epspp = epsp; epsp = epsi #
      sigp = sigi               # Store stuff. TODO: is it at the right place ?
      damap = dama              #
      Hpnm1 = Hpn               #

      if i==1: # Initial guess for strain with extrapolation (if applicable)
         eps0 = np.zeros((grid0.N1,grid0.N2,grid0.N3,6))
      elif i==2:
         eps0 = epsp
      else:
         eps0 = 2*epsp-epspp

      reslist = np.ones(nit+1)

      # Here we enter the fixed point itself
      epsi = eps0 # Initialisation
      sigi,Hpn,dama,secant_law = const_law.funct(const_law,Eps+epsi,Hpnm1,grid0,damap,getSecant)
      Equil = div(sigi,grid0)
      NormEquil = Equil[:,:,:,0]**2 + Equil[:,:,:,1]**2 + Equil[:,:,:,2]**2
      err = np.sqrt(np.sum(NormEquil)/(grid0.nelems))
      reslist[0] = err

      sigr,_,_,_ = const_law.funct(const_law,Eps,Hpnm1,grid0,damap) # Right Hand Side (to normalize)
      Equil = div(sigr,grid0) # RHS.
      NormEquil = Equil[:,:,:,0]**2 + Equil[:,:,:,1]**2 + Equil[:,:,:,2]**2
      err0 = np.sqrt(np.sum(NormEquil)/(grid0.nelems))

      j=0; k=0

      # Rem: Matlab waitbars are replaced by console output

      while err/err0>Tol:
         k = k+1

         GS = Gamma0(lambda0,mu0,sigi,grid0)

         if CGPrecond==1:
            GSp,resli = elasticityCG_internal( grid0, GS, const_law.elas, lambda0, mu0, 1e-1, nit, 0 ) # Elastic preconditioner (~Newton-Krylov)
            j = j + np.max(np.shape(resli))
         elif CGPrecond==2:
            GSp,resli = elasticityCG_internal( grid0, GS, secant_law, lambda0, mu0, 1e-1, nit, 0 ) # Secant preconditioner (~Newton-Krylov)
            j = j + np.max(np.shape(resli)) # Nb of iterations (take into account Conjuged Gradient iterations)
         else:
            GSp = GS # No preconditionner
            j = j+1 # Increment nb of iterations

         if k>1:
            deps = epsi-epskm1 # Inertia term (Heavy ball)
         else:
            deps = 0

         epskm1 = epsi # Store previous value
         epsi = epsi - (1-mass)*GSp + mass*deps
         sigi,Hpn,dama,secant_law = const_law.funct(const_law,Eps+epsi,Hpnm1,grid0,damap,getSecant)
         Equil = div(sigi,grid0)
         NormEquil = Equil[:,:,:,0]**2 + Equil[:,:,:,1]**2 + Equil[:,:,:,2]**2
         err = np.sqrt(np.sum(NormEquil)/(grid0.nelems))

         reslist[k] = err

         if j>=nit: break # Stopping criterion on Iterations number. Never trust the residual.

         if waitB: # Display waitbars (console version)
            c = err/(err0); d = np.log10(c)/np.log10(Tol)
            print('Iteration: '+str(j)+'/'+str(nit)+' ; Relative residual: '+'%g' % (err/err0), end='\r')

      if err/reslist[0] > 1: # Solution found is worse than initial guess: fall back to it.
         epsi = eps0
         sigi,Hpn,dama,secant_law = const_law.funct(const_law,Eps+epsi,Hpnm1,grid0,damap,getSecant)
         reslist[k-1] = err0
         print('Fall back to initial guess at time step '+str(incr))

      # Increment stored energy by trapezoidal rule
      locProd = .5*(sigi+sigp)*(Eps+epsi-(Epsp+epsp))
      locEnergy = (locProd[:,:,:,0] + locProd[:,:,:,1] + locProd[:,:,:,2]
                  + 2*locProd[:,:,:,3] + 2*locProd[:,:,:,4] + 2*locProd[:,:,:,5])
      storedEnergy = storedEnergy + np.sum(locEnergy)/grid0.nelems

      damaAvHist[incr-1]  = np.sum(dama)/grid0.nelems # Average damage
      sigAvHist[incr-1,:] = np.sum(sigi,axis=(0,1,2))/grid0.nelems # Average stress

      if waitB:
         print() # Delete waitbars
      print( 'time (strain) increment '+str(incr)+'/'+str(ntimes)+' done in '+str(k)+' steps.' ) # Display no of time increment

      reslist = reslist[0:k+1] # TODO maybe: find a way to store all residual list.
      lastres[incr-1] = reslist[k]/err0

      if incr in np.atleast_1d(timeStepSave): # Save data
         scipy.io.savemat("elastodamaFP_t"+str(incr)+".mat",{"dama":dama})

   return epsi,sigi,dama,reslist,damaAvHist,sigAvHist,storedEnergy,lastres
