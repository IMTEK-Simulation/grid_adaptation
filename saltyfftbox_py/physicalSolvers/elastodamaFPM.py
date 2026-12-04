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
# Morphed mesh

# Note: this function computes all time steps, but only returns last one. # TODO: more versatility
# There is a Time integration scheme in the function

# @imput
 # gridM        : irregular grid dataset
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
  # F                    : Transformation matrix (the mesh is morphed)
  # J                    : Transformation Jacobian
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
 # sigt         : stress
 # dama         : damage state
 # sig          : updated stress
 # reslist      : residual for each iteration
 # damaAvHist   : Average damage history
 # sigAvHist    : Average stress history
 # storedEnergy : Total mechanical energy (elastic and anelastic)
 # lastres      : Final relative residual for each time step

import numpy as np
import scipy.io
from expand import expand
from div import div
from Gamma0nonsym import Gamma0nonsym
from virtualelastodamage_nonlocal import virtualelastodamage_nonlocal
from symvectorform import symvectorform
from rprodFinv import rprodFinv
from elasticityCGM_internal import elasticityCGM_internal

def elastodamaFPM( gridM, epsM, const_law, lambda0, mu0, Tol, nit, ntimes, waitB, CGPrecond, timeStepSave ):

   epsM = np.asarray(epsM)
   getSecant = (CGPrecond==2) # This says if we want to get the behavior law to compute secant law. Only useful for secant preconditioner

   mass = .5 # Heavy ball mass. TODO: integrate better

   ZeroFulGrad = np.zeros((gridM.N1,gridM.N2,gridM.N3,3,3))

   # Initialization of stuff that will change with time
   dama = np.zeros((gridM.N1,gridM.N2,gridM.N3)) # Initialize Damage
   grai = ZeroFulGrad # Initialize nonsymmetric gradient of U
   sigi = ZeroFulGrad # Initialize stress

   Eps = np.zeros((gridM.N1,gridM.N2,gridM.N3,6)) # This is the mean strain at previous iteration

   # TODO: most of the stuff in the 5 lines above is useless
   grap = grai; grapp = grai # Previous and previous-previous values for grai
   sigp = sigi  # Previous value for sigma
   damap = dama; damapp = damap # Previous value for damage
   Hpn   = np.zeros((gridM.N1,gridM.N2,gridM.N3)) # Initialize maximal energy over time
   Hpnm1 = Hpn

   damaAvHist   = np.zeros(ntimes) # This will store the history of average damage
   sigAvHist    = np.zeros((ntimes,6)) # History of the average stress
   lastres      = np.zeros(ntimes)
   storedEnergy = 0                    # Total mechanical energy (elastic or not)

   i = 1j # Rem: in the Matlab code, i is not defined in this function and is thus the imaginary unit

   for incr in range(1,ntimes+1): # Time loop

      EpsIncr = epsM * (incr/ntimes) # Mean strain at current increment
      Epsp = Eps # Store before modifying
      Eps = expand(EpsIncr,gridM) # Mean strain in tensor format

      grapp = grap; grap = grai    #
      sigp = sigi                  # Store stuff. TODO: is it at the right place ?
      damapp = damap; damap = dama #
      Hpnm1 = Hpn                  #

      if i==1: # Initial guess for strain with extrapolation (if applicable)
         gra0 = ZeroFulGrad
      elif i==2:
         gra0 = grap
      else:
         gra0 = 2*grap-grapp

      reslist = np.ones(nit+1)  # error

      # Here we enter the fixed point itself
      grai = gra0 # Initialisation
      sigi,Hpn,dama,secant_law = virtualelastodamage_nonlocal(const_law,Eps,grai,Hpnm1,gridM,damap,getSecant)
      Equil = div(sigi,gridM)
      NormEquil = Equil[:,:,:,0]**2 + Equil[:,:,:,1]**2 + Equil[:,:,:,2]**2
      err = np.sqrt(np.sum(NormEquil)/(gridM.nelems))
      reslist[0] = err

      sigr,_,_,_ = virtualelastodamage_nonlocal(const_law,Eps,ZeroFulGrad,Hpnm1,gridM,damap) # RHS (for reference)
      Equil = div(sigr,gridM) # RHS.
      NormEquil = Equil[:,:,:,0]**2 + Equil[:,:,:,1]**2 + Equil[:,:,:,2]**2
      err0 = np.sqrt(np.sum(NormEquil)/(gridM.nelems))

      j=0; k=0

      # Rem: Matlab waitbars are replaced by console output

      while err/err0>Tol:
         k = k+1

         GS = Gamma0nonsym(lambda0,mu0,sigi,gridM)

         if CGPrecond==1:
            GSp,resli = elasticityCGM_internal( gridM, GS, const_law.elas, lambda0, mu0, 1e-1, nit, 0 ) # Elastic preconditioner (~Newton-Krylov)
            j = j + np.max(np.shape(resli))
         elif CGPrecond==2:
            GSp,resli = elasticityCGM_internal( gridM, GS, secant_law, lambda0, mu0, 1e-1, nit, 0 ) # Secant preconditioner (~Newton-Krylov)
            j = j + np.max(np.shape(resli)) # Nb of iterations (take into account Conjuged Gradient iterations)
         else:
            GSp = GS # No preconditionner
            j = j+1 # Increment nb of iterations

         if k>1:
            deps = grai-grakm1 # Inertia term (Heavy ball)
         else:
            deps = 0

         grakm1 = grai # Store previous value
         grai = grai - (1-mass)*GSp + mass*deps
         sigi,Hpn,dama,secant_law = virtualelastodamage_nonlocal(const_law,Eps,grai,Hpnm1,gridM,damap,getSecant)

         Equil = div(sigi,gridM)
         NormEquil = Equil[:,:,:,0]**2 + Equil[:,:,:,1]**2 + Equil[:,:,:,2]**2
         err = np.sqrt(np.sum(NormEquil)/(gridM.nelems))

         reslist[k] = err

         if j>=nit: break # Stopping criterion on Iterations number. Never trust the residual.

         if waitB: # Display waitbars (console version)
            c = err/(err0); d = np.log10(c)/np.log10(Tol)
            print('Iteration: '+str(j)+'/'+str(nit)+' ; Relative residual: '+'%g' % (err/err0), end='\r')

      epsi  = symvectorform(rprodFinv(grai,gridM.F,gridM.J)) # TODO: options to store that...
      epsp  = symvectorform(rprodFinv(grap,gridM.F,gridM.J)) # TODO: actually it could be copied from epsi at the beginning of the step...
      sigt,_,_,_  = const_law.funct(const_law,Eps+epsi,Hpnm1,gridM,damap) # Compute True stress (while sigi is a virtual stress)
      sigtp,_,_,_ = const_law.funct(const_law,Epsp+epsp,Hpnm1,gridM,damapp) # TODO: copy from sigt at beginning of increment

      # Increment stored energy by trapezoidal rule
      locProd = .5*(sigt+sigtp)*(Eps+epsi-(Epsp+epsp))
      locEnergy = (locProd[:,:,:,0] + locProd[:,:,:,1] + locProd[:,:,:,2]
                  + 2*locProd[:,:,:,3] + 2*locProd[:,:,:,4] + 2*locProd[:,:,:,5])
      storedEnergy = storedEnergy + np.sum(locEnergy.ravel(order='F')*gridM.J.ravel(order='F'))/gridM.nelems

      damaAvHist[incr-1]  = np.sum(dama.ravel(order='F')*gridM.J.ravel(order='F'))/gridM.nelems # Average damage

      for d in range(np.shape(sigt)[3]):
         sigAvHist[incr-1,d] = np.sum(sigt[:,:,:,d].ravel(order='F')*gridM.J.ravel(order='F'))/gridM.nelems # Average stress.

      if waitB:
         print() # Delete waitbars
      print( 'time (strain) increment '+str(incr)+'/'+str(ntimes)+' done in '+str(k)+' steps.' ) # Display no of time increment

      reslist = reslist[0:k+1] # TODO maybe: find a way to store all residual list.
      lastres[incr-1] = reslist[k]/err0

      if incr in np.atleast_1d(timeStepSave): # Save data
         scipy.io.savemat("elastodamaFPM_t"+str(incr)+".mat",{"dama":dama})

   return epsi,sigt,dama,reslist,damaAvHist,sigAvHist,storedEnergy,lastres
