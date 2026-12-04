# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# This function computes net forces and torques of a volumic vector field

# tx = sum fx
# ty = sum fy
# tz = sum fz
# rx = sum y*fz-z*fy
# ry = sum z*fx-x*fz
# rz = sum x*fy-y*fx

# @input
 # f           : vector field
 # Grid        : Grid in question
 # indices     : indices at which the sum is done (default: all). 0-based (column-major) indices in Python
 # equilibrate : if true, computes a force f0 that macroscopically equilibrates f
 # torque      : if true, computes both net forces and torques. If false, only computes forces (default : true)
 # ponderate   : if true, uses Jacobian to ponderate stuff

# @output
 # m  : vector [rx,ry,rz,tx,ty,tz] : forces + torques
 # f0 : smallest vector such that f+f0 has zero net forces (if equilibrate==True)

# f0 is obtained through an orthogonal projection into the plane P*f0=-P*f:
# if P is such that m = P*f, then f0 = - P'*inv(P*P')*P*f
# Note that P is not build explicitely, contrary to PPt := P*P'

import numpy as np

def netForce( f, Grid, indices=None, equilibrate=False, torque=True, ponderate=True ):

   if indices is None:
      indices = np.arange(Grid.nelems) # Default: all components

   if hasattr(Grid,'J'):
      Jlist = np.ravel(Grid.J,order='F')
   else:
      ponderate = False

   # Extract data
   fx = f[:,:,:,0]; fx = fx.ravel(order='F')
   fy = f[:,:,:,1]; fy = fy.ravel(order='F')
   fz = f[:,:,:,2]; fz = fz.ravel(order='F')

   # Useful vectors
   if ponderate:
      ono = np.zeros(Grid.nelems)
      ono[indices] = Jlist[indices]  # Summation on all components

      if torque:
         Vx  = np.zeros(Grid.nelems)
         Vy  = np.zeros(Grid.nelems)
         Vz  = np.zeros(Grid.nelems)
         Vx0 = np.ravel(Grid.X,order='F'); Vx[indices] = Vx0[indices]*Jlist[indices]
         Vy0 = np.ravel(Grid.Y,order='F'); Vy[indices] = Vy0[indices]*Jlist[indices]
         Vz0 = np.ravel(Grid.Z,order='F'); Vz[indices] = Vz0[indices]*Jlist[indices]
   else:
      ono = np.zeros(Grid.nelems)
      ono[indices] = 1  # Summation on all components

      if torque:
         Vx  = np.zeros(Grid.nelems)
         Vy  = np.zeros(Grid.nelems)
         Vz  = np.zeros(Grid.nelems)
         Vx0 = np.ravel(Grid.X,order='F'); Vx[indices] = Vx0[indices]
         Vy0 = np.ravel(Grid.Y,order='F'); Vy[indices] = Vy0[indices]
         Vz0 = np.ravel(Grid.Z,order='F'); Vz[indices] = Vz0[indices]

   # Populate net forces vector
   if torque:
      m = np.zeros(6)
   else:
      m = np.zeros(3)

   m[0] = ono@fx         #
   m[1] = ono@fy         # Net forces
   m[2] = ono@fz         #

   if torque:
      m[3] = Vy@fz - Vz@fy #
      m[4] = Vz@fx - Vx@fz # Net torques
      m[5] = Vx@fy - Vy@fx #

   if not equilibrate:
      f0 = 0 # Just a placeholder
      return m,f0

   # Compute f0
   if torque:
      PPt = np.array([[ ono@ono , 0        , 0         , 0             , ono@Vz        , -ono@Vy       ],
                      [ 0       , ono@ono  , 0         , -ono@Vz       , 0             ,  ono@Vx       ],
                      [ 0       , 0        , ono@ono   ,  ono@Vy       , -ono@Vx       , 0             ],
                      [ 0       , -ono@Vz  , ono@Vy    , Vy@Vy+Vz@Vz   , -Vx@Vy        , -Vx@Vz        ],
                      [ ono@Vz  , 0        ,  -ono@Vx  , -Vx@Vy        , Vx@Vx+Vz@Vz   , -Vy@Vz        ],
                      [ -ono@Vy , ono@Vx   , 0         , -Vx@Vz        , -Vy@Vz        , Vx@Vx+Vy@Vy   ]])
   else:
      PPt = np.array([[ ono@ono , 0        , 0        ],
                      [ 0       , ono@ono  , 0        ],
                      [ 0       , 0        , ono@ono  ]])

   lam = -np.linalg.solve(PPt,m)

   # f0 = P'*lam
   f0  = np.zeros((Grid.N1,Grid.N2,Grid.N3,3))
   f0x = lam[0]*ono
   f0y = lam[1]*ono
   f0z = lam[2]*ono

   if torque:
      f0x = f0x + lam[4]*Vz - lam[5]*Vy
      f0y = f0x - lam[3]*Vz + lam[5]*Vx
      f0z = f0x + lam[3]*Vy - lam[4]*Vx

   f0[:,:,:,0] = np.reshape(f0x,(Grid.N1,Grid.N2,Grid.N3),order='F')
   f0[:,:,:,1] = np.reshape(f0y,(Grid.N1,Grid.N2,Grid.N3),order='F')
   f0[:,:,:,2] = np.reshape(f0z,(Grid.N1,Grid.N2,Grid.N3),order='F')

   return m,f0
