# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

###############################################
###############################################
#           3D conductivity problem           #
#     from Moulinec, Suquet, CMAME 1998       #
###############################################
###############################################
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions/'): sys.path.insert(0,_root) # addpath(genpath('./Functions/'))
from generateGrid import generateGrid
from Spheres import Spheres
from Obnosov import Obnosov
from expand import expand
from conductivity import conductivity
from normC0 import normC0
from fixedpoint import fixedpoint
from CGspC0 import CGspC0
from PropEff import PropEff

##
######################## Problem data #########################

# Contrast with conductivity kmat=1. and kincl=z
z=np.array([10.])
#z=np.array([2,5,10,50,100,200,500,1000])
#z=np.flip(1/z)

# Tensor component notation : 1 2 3
# Loading
EpsVal=[1., 0., 0.]

# Cell size
H1=1; H2=1; H3=1

# Odd number of pixels along direction 1
N1=2**(7)+1 #(N2=N1)
# Third direction
N3=1

# Stopping criterion (to be normalized by loading norm)
Tol=1.e-6


##
######################## Mesh ########################

N2=N1*int(np.floor(H2/H1)); N2=2*int(np.floor(N2/2))+1 # to get an odd number
grid0 = generateGrid( N1, N2, N3, H1, H2, H3, 0 )

##
########################  Material  ########################

# Loop over the contrast
kEffWv=np.zeros(len(z)); kEffsigv=np.zeros(len(z))

for res in range(len(z)):

   kincl=z[res]
   kmat=1.

   # Circular inclusions
   R=[0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125]
   C1=[0.8*H1/10, 2.9*H1/10, 2.8*H1/10, 5.5*H1/10, 6.*H1/10, 8.2*H1/10, 9.5*H1/10]
   C2=[0.65*H2/10, 3.5*H2/10, 7.5*H2/10, 0.25*H2/10, 5.*H2/10, 7.5*H2/10, 4*H2/10]
   Incl,_=Spheres(R,C1,C2,grid0.X,grid0.Y)

   # # Obnosov
   # Incl=Obnosov(X,Y)

   k=kincl*Incl+kmat*(1-Incl)

   ##
   ######################## Cell problems solution computation ########################

   Eps = expand(EpsVal,grid0)

   # Reference conductivity
   k0=(np.max(k)+np.min(k))/2

   ##
   ######################## Compute problem solution ########################

   # Build constitutive law object
   const_law = SimpleNamespace()
   const_law.k = k; const_law.funct = conductivity
   const_law0 = SimpleNamespace()
   const_law0.k = k0; const_law0.funct = conductivity

   # The error is here normalized relatively to the loading C0 weighted norm
   NC0Eps=normC0(0,k0,Eps)

   # epsf,sig,errlist=fixedpoint(const_law,0,k0,Eps,Tol*NC0Eps,grid0)
   # errlist=errlist/NC0Eps
   epsf,sig,errlist = CGspC0(const_law,const_law0,Eps,Tol,grid0)
   eps=Eps+epsf

   # Effective property
   kEffWv[res],kEffsigv[res] = PropEff(eps,Eps,const_law)

##
######################## Figures ########################

from matplotlib_colormap import *
dmap=ListedColormap(inferno_data)
PlotPlane=0
plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

plt.figure(1); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],k[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title('Microstructure'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(2); plt.clf()
plt.semilogy(np.arange(1,len(errlist)+1),errlist,linewidth=1.5); plt.xlim([1, len(errlist)]); plt.title('Error: residual')

plt.figure(11); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],eps[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.title('$e_{1}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(12); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],eps[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.title('$e_{2}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(13); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],eps[:,:,PlotPlane,2],shading='auto',cmap=dmap); plt.title('$e_{3}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.show()
