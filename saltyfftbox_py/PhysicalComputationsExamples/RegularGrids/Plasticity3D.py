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
#          3D Elastic-plastic problem         #
#     from Moulinec, Suquet, CMAME 1998       #
###############################################
###############################################
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

for _root, _dirs, _files in os.walk('./Functions/'): sys.path.insert(0,_root) # addpath(genpath('./Functions/'))
from generateGrid import generateGrid
from Spheres import Spheres
from expand import expand
from average import average
from normC0 import normC0
from extrapolate import extrapolate
from elastoplasticity import elastoplasticity
from elastic_defo import elastic_defo
from Gamma0 import Gamma0
from div import div
from dev import dev

##
######################## Problem data #########################

# Materials
Eincl=400.; nuincl=0.3; yieldincl=1.e10 # Purely elastic inclusions
Emat=60.;  numat=0.2; yieldmat=20.e-3 # Perfectly elastoplastic matrix

# Tensor component notation : 11 22 33 12 13 23
# Loading
EpsVal=(5e-3)*np.array([1., -1., 0., 0., 0., 0.])
Nt=100 # number of time steps

# Cell size
H1=1; H2=1; H3=1

# Odd number of pixels along direction 1
N1=2**7+1 #(N2=N1)
# Third direction
N3=1

# Stopping criterion (to be normalized by loading norm) : fixed point
Tol=1.e-2

# Graphical outputs
graph=True

##
######################## Mesh ########################

N2=N1*int(np.floor(H2/H1)); N2=2*int(np.floor(N2/2))+1 # to get an odd number
grid0 = generateGrid( N1, N2, N3, H1, H2, H3, 0 )

##
########################  Material ########################

# Circular inclusions
R=[0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125]
C1=[0.8*H1/10, 2.9*H1/10, 2.8*H1/10, 5.5*H1/10, 6.*H1/10, 8.2*H1/10, 9.5*H1/10]
C2=[0.65*H2/10, 3.5*H2/10, 7.5*H2/10, 0.25*H2/10, 5.*H2/10, 7.5*H2/10, 4*H2/10]
Incl,_=Spheres(R,C1,C2,grid0.X,grid0.Y)

E=Eincl*Incl+Emat*(1-Incl)
nu=nuincl*Incl+numat*(1-Incl)
yield_=yieldincl*Incl+yieldmat*(1-Incl)

# Elasticity parameters
lambda_=E*nu/((1+nu)*(1-2*nu))
mu = E/(2*(1+nu))

##
######################## Cell problems solution computation ########################

Eps=expand(EpsVal,grid0)

# Reference elasticity
lambda0=(np.max(lambda_)+np.min(lambda_))/2
mu0=(np.max(mu)+np.min(mu))/2

##
######################## Iterative scheme ########################

# The error is here normalized relatively to the loading
NC0Eps=normC0(lambda0,mu0,Eps)

time=np.linspace(1/Nt,1,Nt-1)
ntime = len(time)

# Stress-strain curve
response=np.zeros((len(time),2))

# Initialisation outer loop
epsnm1=np.zeros((N1,N2,N3,6)); signm1=np.zeros((N1,N2,N3,6))      #
pnm1=np.zeros((N1,N2,N3))                                         # Values at previous increment
epsnm1p=np.zeros((N1,N2,N3,6))                                    #

pgloblist = np.zeros(ntime) # Global plasticity variable
Wplast    = np.zeros(ntime) # Instantaneous Plastic dissipation
Eplast    = np.zeros(ntime) # Plastic dissipated energy (integral of Wplast over time)
Eelas     = np.zeros(ntime) # Elastic energy

errlist=np.ones(1000); j=0

for n in range(1,len(time)+1): # Main time loop

   ###### Basic Scheme : fixed point ######

   # Initialisation inner loop
   if n==1:
      epsn=Eps*time[0]
      dt = time[0]
   elif n==2:
      epsn=extrapolate(epsnm1,epsnm2,time[1],time[0],0.)
      dt = time[1]-time[0]
   else:
      epsn=extrapolate(epsnm1,epsnm2,time[n-1],time[n-2],time[n-3])
      dt = time[n-1]-time[n-2]

   sign,pn=elastoplasticity(lambda_,mu,yield_,epsn,signm1,epsnm1,pnm1)

   Eresp=average(epsn); Sresp=average(sign)
   response[n-1,:]=[Eresp[0,0],Sresp[0,0]]

   # error
   Equil=div(sign,grid0)
   err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
   #err=1.e6/NC0Eps

   # Iterate
   while err>Tol:
      j=j+1

      GradJ=Gamma0(lambda0,mu0,sign,grid0)
      epsn=epsn-expand(average(epsn),grid0)+Eps*time[n-1]-GradJ
      sign,pn=elastoplasticity(lambda_,mu,yield_,epsn,signm1,epsnm1,pnm1)

      Equil=div(sign,grid0)
      err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
      #err=(np.sqrt(np.sum(GradJ[:,:,:,0]**2+GradJ[:,:,:,1]**2+GradJ[:,:,:,2]**2+GradJ[:,:,:,3]**2+GradJ[:,:,:,4]**2+GradJ[:,:,:,5]**2)/(N1*N2*N3)))/np.linalg.norm(EpsVal)
      #err=normC0(lambda0,mu0,GradJ)/NC0Eps
      if j > len(errlist): errlist = np.concatenate((errlist,np.zeros(j-len(errlist)))) # Matlab arrays grow automatically
      errlist[j-1]=err

   # Compute interesting scalars
   epsne = elastic_defo(lambda_,mu,sign)  # Elastic deformation
   epsnp = epsn - epsne # Plastic deformation
   depsnp = (epsnp-epsnm1p)/dt # Plastic deformation velocity

   pgloblist[n-1] = np.sum(pn)/(N1*N2*N3)
   Eelas[n-1] = np.sum( epsne[:,:,:,0]*sign[:,:,:,0] + epsne[:,:,:,1]*sign[:,:,:,1] + epsne[:,:,:,2]*sign[:,:,:,2] +
                2*epsne[:,:,:,3]*sign[:,:,:,3] + 2*epsne[:,:,:,4]*sign[:,:,:,4] + 2*epsne[:,:,:,5]*sign[:,:,:,5] )/(N1*N2*N3)
   Wplast[n-1] = np.sum( depsnp[:,:,:,0]*sign[:,:,:,0] + depsnp[:,:,:,1]*sign[:,:,:,1] + depsnp[:,:,:,2]*sign[:,:,:,2] +
                 2*depsnp[:,:,:,3]*sign[:,:,:,3] + 2*depsnp[:,:,:,4]*sign[:,:,:,4] + 2*depsnp[:,:,:,5]*sign[:,:,:,5] )/(N1*N2*N3)
   if n>=2:
      Eplast[n-1] = Eplast[n-2] + dt*Wplast[n-1]
   else:
      Eplast[n-1] = dt*Wplast[n-1]

   # Increment n-1 and n-2
   epsnm1p = epsnp
   epsnm2=epsnm1  # epsilon_{n-1}
   epsnm1=epsn; signm1=sign; pnm1=pn

   errlist=errlist[0:j]

epsdn=dev(epsn)
epseqn=np.sqrt((2/3)*( epsdn[:,:,:,0]**2+epsdn[:,:,:,1]**2+epsdn[:,:,:,2]**2+2*(epsdn[:,:,:,3]**2+epsdn[:,:,:,4]**2+epsdn[:,:,:,5]**2) ))


##
######################## Figures ########################

if graph==True:
   from matplotlib_colormap import inferno_data
   dmap=ListedColormap(inferno_data)
   PlotPlane=0
   plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

   plt.figure(1); plt.clf()
   plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],E[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title('Microstructure'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   plt.figure(2); plt.clf()
   plt.semilogy(np.arange(1,len(errlist)+1),errlist,linewidth=1.5); plt.xlim([1, len(errlist)]); plt.title('Error: residual')

   plt.figure(3); plt.clf()
   plt.plot(response[:,0],response[:,1],linewidth=1.5); plt.title('Macroscopic response')
   plt.xlabel(r'$\langle\varepsilon_{11}\rangle$'); plt.ylabel(r'$\langle\sigma_{11}\rangle$')

   plt.figure(11); plt.clf()
   plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsn[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{11}$'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   plt.figure(12); plt.clf()
   plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsn[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{22}$'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   plt.figure(13); plt.clf()
   plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsn[:,:,PlotPlane,3],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{12}$'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   plt.figure(14); plt.clf()
   plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epseqn[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_\mathrm{eq}$'); plt.colorbar()
   plt.axis('equal')
   plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   plt.figure(15); plt.clf()
   plt.plot(time,pgloblist,linewidth=1.5)
   plt.title('Total plasticity')

   plt.figure(16); plt.clf()
   plt.plot(time,Wplast,linewidth=1.5)
   plt.title('Dissipated power W_p')

   plt.figure(17); plt.clf()
   plt.plot(time,Eelas,linewidth=1.5)
   plt.plot(time,Eplast,linewidth=1.5)
   plt.legend(['E_e','E_p'])
   plt.title('Energies')

   plt.show()
