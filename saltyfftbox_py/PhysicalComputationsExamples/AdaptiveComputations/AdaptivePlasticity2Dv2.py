# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

##########################################################
##########################################################
#               3D Elastic-plastic problem               #
#            from Moulinec, Suquet, CMAME 1998           #
#      Moving Mesh method : solving Monge-Ampere eq.     #
#     using the method from Loeper & Rapetti CRM 2005    #
##########################################################
##########################################################
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import gaussian_filter
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions/'): sys.path.insert(0,_root) # addpath(genpath('./Functions/'))
from generateGrid import generateGrid
from Spheres import Spheres
from expand import expand
from average import average
from normC0 import normC0
from extrapolate import extrapolate
from elastoplasticity import elastoplasticity
from elastic_defo import elastic_defo
from div import div
from virtualelastoplasticity import virtualelastoplasticity
from Gamma0 import Gamma0
from Gamma0nonsym import Gamma0nonsym
from dev import dev
from movemesh2 import movemesh2
from pixelsInterpolation import pixelsInterpolation
from symvectorform import symvectorform
from rprodFinv import rprodFinv
from rprodF import rprodF
from matplotlib_colormap import *

##
######################################################################
############################ Problem data ############################
######################################################################

# Configuration
Eincl=400.; nuincl=0.3; yieldincl=1.e10 # Purely elastic inclusions
Emat=60.;  numat=0.2; yieldmat=20.e-3 # Perfectly elastoplastic matrix

# Tensor component notation : 11 22 33 12 13 23
# Loading
EpsVal=(5.e-3)*np.array([1., -1., 0., 0., 0., 0.])
Nt=100 # number of time steps

# Monitor function
amin=1; amax=10.  # Typical scaling : amax=10 for solution-based control

# Odd number of pixels along direction 1
N1=2**(7)+1 #(N2=N1)

# Cell size
H1=1; H2=1

# Stopping criterion (to be normalized by loading norm): fixed point
Tol=1.e-2

# Structure that encapsulates the rectangular geometry
bounds = SimpleNamespace()
bounds.xmin = -.5; bounds.xmax = H1-.5 #
bounds.ymin = -.5; bounds.ymax = H2-.5 #

######################################################################
######################################################################
######################################################################

# Third direction
H3=1; N3=1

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

errlist=np.ones(1000000); j=0

for n in range(1,len(time)+1):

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

    sign,pn = elastoplasticity(lambda_,mu,yield_,epsn,signm1,epsnm1,pnm1)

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
      epsn = epsn - expand(average(epsn),grid0) + Eps*time[n-1] - GradJ
      sign,pn=elastoplasticity(lambda_,mu,yield_,epsn,signm1,epsnm1,pnm1)

      Equil=div(sign,grid0)
      err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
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

# Equivalent strain
epsdn=dev(epsn)
epseqn=np.sqrt((2/3)*( epsdn[:,:,:,0]**2+epsdn[:,:,:,1]**2+epsdn[:,:,:,2]**2+2*(epsdn[:,:,:,3]**2+epsdn[:,:,:,4]**2+epsdn[:,:,:,5]**2) ))

# Fluctuating part of the strain
epsf=epsn-Eps

##
######################## Definition of target density ########################

# Definition using the periodic fluctuation part of the field only
Normepseqn=np.sqrt(1+epseqn[:,:,:]**2)
Normepseqnfilt = gaussian_filter(Normepseqn,4,mode='wrap',truncate=2.0) # imgaussfilt(Normepseqn,4,'Padding','circular')

##
######################## Figures ########################

# Figures
dmap=ListedColormap(inferno_data)
PlotPlane=0
plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

plt.figure(1); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],E[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title('Microstructure'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(11); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsf[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{11}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(12); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsf[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{22}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(13); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsf[:,:,PlotPlane,3],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{12}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(14); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],np.log(epseqn[:,:,PlotPlane]),shading='auto',cmap=dmap); plt.colorbar()
#plt.title(r'$\varepsilon_\mathrm{eq}$')
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(15); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],Normepseqnfilt[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title('Norm of equivalent strain (fluctuation)'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

##
######################## Mesh density function ########################

# Def of control function (to be the target density after possible
# smoothing, scaling and normalization)

ControlFct=Normepseqnfilt

# Scaling and normalization
minV=np.min(ControlFct); maxV=np.max(ControlFct)
ControlFct=amax*(ControlFct-minV)/(maxV-minV) + amin*(ControlFct-maxV)/(minV-maxV)

ControlFct=ControlFct*(np.sum(1/ControlFct)/(N1*N2*N3))
#target = griddedInterpolant(X,Y,ControlFct)
target = ControlFct

plt.figure(25); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],target[:,:,PlotPlane],shading='auto',cmap=dmap)
plt.axis('equal'); plt.title('Target density'); plt.colorbar()
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

##
######################## Move Mesh ########################
phi0 = np.zeros((N1,N2,N3)) # Initialize potential
gridm,errlistMA,nitCGeff,steps,_,_,_ = movemesh2( grid0,target,phi0,1e-6,1,bounds,True,True ) # Solve Monge-Ampère equation

# ##
# # Sanity check
# x=X; y=Y
# F=np.zeros(np.shape(F))
# F[:,:,:,0]=1.; F[:,:,:,1]=1.; F[:,:,:,2]=0.
# J=np.ones(np.shape(J))

targetm = pixelsInterpolation( grid0, gridm, target, bounds )

##
# Figures

plt.figure(6); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],targetm[:,:,PlotPlane],shading='auto',cmap=dmap)
#plt.title('Target density function on physical grid')
plt.colorbar()
plt.axis('equal'); plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

plt.figure(60); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],np.log(gridm.J[:,:,PlotPlane]),shading='auto',cmap=dmap)
plt.title('Computed Jacobian on physical grid (log scale)')
plt.colorbar()
plt.axis('equal'); plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

plt.figure(7); plt.clf()
plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],E[:,:,0],shading='auto',cmap='bone_r')
plt.plot(gridm.X[:,:,0],gridm.Y[:,:,0],color='#4DBEEE',linewidth=1.5)
plt.plot(gridm.X[:,:,0].T,gridm.Y[:,:,0].T,color='#D95319',linewidth=1.5)
plt.axis('equal'); plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])
#plt.title('Adapted grid using Monge-Ampere equation')

##
######################## Virtual fields ########################

# Map and transform the constitutive law
Inclm,_=Spheres(R,C1,C2,gridm.X,gridm.Y)

Ev=Eincl*Inclm+Emat*(1-Inclm)
nuv=nuincl*Inclm+numat*(1-Inclm)
yieldv=yieldincl*Inclm+yieldmat*(1-Inclm)

# Elasticity parameters
lambdav=Ev*nuv/((1+nuv)*(1-2*nuv))
muv = Ev/(2*(1+nuv))

# Virtual reference elasticity
#lambda0v=(np.max(lambdav)+np.min(lambdav))/2
#mu0v=(np.max(muv)+np.min(muv))/2

lambda0v=0. # as suggested by Hervé

# Reference shear modulus (nothing proven here and may not work !!!)
eigmin=1.e10*np.ones((N1,N2,N3)); eigmax=1.e-10*np.ones((N1,N2,N3))
for i1 in range(N1):
    for i2 in range(N2):
        for i3 in range(N3):
            Finvlocal=np.array([[gridm.F[i1,i2,i3,1], -gridm.F[i1,i2,i3,2]], [-gridm.F[i1,i2,i3,2], gridm.F[i1,i2,i3,0]]])/gridm.J[i1,i2,i3]
            eiglocal=np.linalg.eigvalsh(2*muv[i1,i2,0]*gridm.J[i1,i2,i3]*Finvlocal@Finvlocal)
            eigmin[i1,i2,i3]=min(eigmin[i1,i2,i3],np.min(eiglocal)); eigmax[i1,i2,i3]=max(eigmax[i1,i2,i3],np.max(eiglocal))

mu0v=(np.min(eigmin)+np.max(eigmax))/2

##
######################## Compute problem solution on adapted grid ########################

# Stress-strain curve
responseAdapt=np.zeros((len(time),2))

# Initialisation outer loop
GradUCnm1=np.zeros((N1,N2,N3,3,3)); Sigtnm1=np.zeros((N1,N2,N3,3,3))
Ptnm1=np.zeros((N1,N2,N3))
epsnm1pAdapt=np.zeros((N1,N2,N3,3,3))
#epsnm1pAdapt=np.zeros((N1,N2,N3,6))

pglobAdaptlist = np.zeros(ntime) # Global plasticity variable
WplastAdapt    = np.zeros(ntime) # Instantaneous Plastic dissipation
EplastAdapt    = np.zeros(ntime) # Plastic dissipated energy (integral of Wplast over time)
EelasAdapt     = np.zeros(ntime) # Elastic energy

errlistAdapt=np.ones(1000000); j=0

for n in range(1,len(time)+1):

   ###### Basic Scheme : fixed point ######

   # Initialisation inner loop
    if n==1:
        GradUCn=np.zeros((N1,N2,N3,3,3))
        Epsn=Eps*time[0]
        Epsnm1=np.zeros((N1,N2,N3,6))
        dt = time[0]
    elif n==2:
        GradUCn=extrapolate(GradUCnm1,GradUCnm2,time[1],time[0],0.)
        Epsn=Eps*time[n-1]
        Epsnm1=Eps*time[n-2]
        dt = time[1]-time[0]
    else:
        GradUCn=extrapolate(GradUCnm1,GradUCnm2,time[n-1],time[n-2],time[n-3])
        Epsn=Eps*time[n-1]
        Epsnm1=Eps*time[n-2]
        dt = time[n-1]-time[n-2]

    Sigtn,Ptn=virtualelastoplasticity(lambdav,muv,yieldv,Epsn,GradUCn,Sigtnm1,Epsnm1,GradUCnm1,Ptnm1,gridm)

    ECresp = average(Epsn); SCresp = average(rprodF(Sigtn,gridm.F))
    responseAdapt[n-1,:]=[ECresp[0,0],SCresp[0,0]]

    # error
    Equil=div(Sigtn,gridm)
    err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
    #err=1.e6/NC0Eps

    # Iterate
    while err>Tol:
        j=j+1

        GradJt=Gamma0nonsym(lambda0v,mu0v,Sigtn,gridm)
        GradUCn=GradUCn-GradJt
        Sigtn,Ptn=virtualelastoplasticity(lambdav,muv,yieldv,Epsn,GradUCn,Sigtnm1,Epsnm1,GradUCnm1,Ptnm1,gridm)

        Equil=div(Sigtn,gridm)
        err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
        #err=normC0(lambda0v,mu0v,symvectorform(GradJt))/NC0Eps
        if j > len(errlistAdapt): errlistAdapt = np.concatenate((errlistAdapt,np.zeros(j-len(errlistAdapt)))) # Matlab arrays grow automatically
        errlistAdapt[j-1]=err

#         # Compute interesting scalars
#     (the computation of the elastic/plastic energies on the adapted grid is commented out in the original Matlab code)
    pglobAdaptlist[n-1] = np.sum(Ptn*gridm.J)/(N1*N2*N3)
#     if n>=2:
#         EplastAdapt[n-1] = EplastAdapt[n-2] + dt*WplastAdapt[n-1]
#     else:
#         EplastAdapt[n-1] = dt*WplastAdapt[n-1]


    # Increment n-1 and n-2
#     epsnm1pAdapt=epsnpAdapt
    GradUCnm2=GradUCnm1
    GradUCnm1=GradUCn; Sigtnm1=Sigtn; Ptnm1=Ptn

    errlistAdapt=errlistAdapt[0:j]

# Solution on Omega_C transported back on physical domain Omega_P and
# symmetrized
epsfPn=symvectorform(rprodFinv(GradUCn,gridm.F,gridm.J))
epsPn=Epsn+epsfPn

# Equivalent strain
epsPdn=dev(epsPn)
epsPeqn=np.sqrt((2/3)*( epsPdn[:,:,:,0]**2+epsPdn[:,:,:,1]**2+epsPdn[:,:,:,2]**2+2*(epsPdn[:,:,:,3]**2+epsPdn[:,:,:,4]**2+epsPdn[:,:,:,5]**2) ))

##
# Figures

f2=plt.figure(2,figsize=(9,5.5)); plt.clf()
plt.loglog(np.arange(1,len(errlistMA)+1),errlistMA,color=[0.4660, 0.6740, 0.1880],linewidth=1.5)
plt.loglog(np.arange(1,len(errlist)+1),errlist,'--',color=[1., 0., 0.],linewidth=1.5)
plt.loglog(np.arange(1,len(errlistAdapt)+1),errlistAdapt,'-',color=[0., 0., 1.],linewidth=1.5)
plt.xlim([1, max([len(errlist),len(errlistMA),len(errlistAdapt)])])
plt.ylim([np.min(np.concatenate((errlist,errlistMA,errlistAdapt))), np.max(np.concatenate((errlist,errlistMA,errlistAdapt)))])
#plt.ylim([2.8e-6, np.max(np.concatenate((errlist,errlistMA,errlistAdapt)))])
plt.xlabel('n'); plt.ylabel('Iteration error')
#plt.legend(['Monge-Ampere eq.','','Regular grid','','Adapted grid'])
plt.legend(['Monge-Ampere eq.','Regular grid Fig. 16(a)','Adapted grid Fig. 25(c)'],loc='lower right')
plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

plt.figure(3); plt.clf()
#plt.plot(responseRef[:,0],responseRef[:,1],linewidth=1.5)
plt.plot(response[:,0],response[:,1],'--',color=[1., 0., 0.],linewidth=1.5)
plt.plot(responseAdapt[:,0],responseAdapt[:,1],'-',color=[0., 0., 1.],linewidth=1.5)
# plt.semilogy(response[:,0],abs((response[:,1]-responseRef[:,1])/responseRef[:,1]),linewidth=1.5)
# plt.semilogy(responseAdapt[:,0],abs((responseAdapt[:,1]-responseRef[:,1])/responseRef[:,1]),linewidth=1.5)

plt.title('Macroscopic response')
#plt.legend(['Reference','Original grid','Adapted grid'])
plt.xlabel(r'$\langle\varepsilon_{11}\rangle$'); plt.ylabel(r'$\langle\sigma_{11}\rangle$')

plt.figure(101); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],epsfPn[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{11}$ with mapping'); plt.colorbar()
plt.axis('equal')
plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

plt.figure(102); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],epsfPn[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{22}$ with mapping'); plt.colorbar()
plt.axis('equal')
plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

plt.figure(103); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],epsfPn[:,:,PlotPlane,3],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{12}$ with mapping'); plt.colorbar()
plt.axis('equal')
plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

plt.figure(104); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],np.log(epsPeqn[:,:,PlotPlane]),shading='auto',cmap=dmap); plt.colorbar()
#plt.title(r'$\varepsilon_\mathrm{eq}$ with mapping')
plt.axis('equal')
plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])



plt.figure(1000); plt.clf()
plt.plot(time,pgloblist,'--',color=[1., 0., 0.],linewidth=1.5)
plt.plot(time,pglobAdaptlist,'-',color=[0., 0., 1.],linewidth=1.5)
plt.title('Total plasticity')

# plt.figure(1001); plt.clf()
# plt.plot(time,Wplast,'--',color=[1., 0., 0.],linewidth=1.5)
# plt.plot(time,WplastAdapt,'-',color=[0., 0., 1.],linewidth=1.5)
# plt.title('Dissipated power W_p')
#
# plt.figure(1002); plt.clf()
# plt.plot(time,Eelas,'--',color=[1., 0., 0.],linewidth=1.5)
# plt.plot(time,Eplast,'--',color=[1., 0.5, 0.5],linewidth=1.5)
# plt.plot(time,EelasAdapt,'-',color=[0., 0., 1.],linewidth=1.5)
# plt.plot(time,EplastAdapt,'-',color=[0.5, 0.5, 1.],linewidth=1.5)
# plt.legend(['E_e','E_p','_nolegend_','_nolegend_'])
# plt.title('Energies')

plt.show()
