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
#      Moving Mesh method : solving Monge-Ampere eq.     #
#     using the method from Loeper & Rapetti CRM 2005    #
#         Test on the sphere material distribution       #
#       using the solution to define target density      #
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
from Obnosov import Obnosov
from expand import expand
from conductivity import conductivity
from normC0 import normC0
from fixedpoint import fixedpoint
from CGspC0 import CGspC0
from PropEff import PropEff
from dist2Spheres import dist2Spheres
from interface import interface
from cornerfct import cornerfct
from movemesh2 import movemesh2
from pixelsInterpolation import pixelsInterpolation
from virtualconductivity_tensor import virtualconductivity_tensor
from matplotlib_colormap import *

##
######################################################################
############################ Problem data ############################
######################################################################

# !! We can loop over the contrast OR the discretization !!

# Configuration
config='obnosov' # 'obnosov' or 'spheres'
z=np.array([10.]) # contrast with conductivity kmat=1. and kincl=z
# z=np.array([2,5,10,50,100,200,500,1000])
# z=np.concatenate((np.flip(1/z),z))

# Tensor component notation : 1 2 3
# Loading
EpsVal=[1., 0., 0.]

# Monitor function
monitor='interface' # 'solution' ; 'dist2Spheres' ; 'interface' ; 'cornerfct'
amin=1; amax=8.  # Typical scaling : amax=20 for solution-based control and in [5;10] else (for the fcts considered)

# Graphical outputs
graph=True

# Resolution of the grid for convergence analysis
#N1vect=2**np.arange(6,11)+1
N1vect = 2**np.arange(6,9)+1
print('N1vect =',N1vect)
#N1vect=np.array([2**(7)+1])

# Cell size
H1=1; H2=1

# Structure that encapsulates the rectangular geometry
bounds = SimpleNamespace()
bounds.xmin = -.5; bounds.xmax = H1-.5 #
bounds.ymin = -.5; bounds.ymax = H2-.5 #

# Stopping criterion (to be normalized by loading norm) : fixed point or CG, Monge-Ampère quasi-Newton, CG in Monge-Ampère
Tol=1.e-6

##
######################################################################
######################################################################
######################################################################

if len(z)>1:
    nbres=len(z) # contrast loop
elif len(N1vect)>1:
    nbres=len(N1vect) # discretization loop
else:
    nbres=1

kEffWv=np.zeros(nbres); kEffsigv=np.zeros(nbres)
kEffWAdaptCv=np.zeros(nbres); kEffsigAdaptCv=np.zeros(nbres)
kEffWAdaptPv=np.zeros(nbres); kEffsigAdaptPv=np.zeros(nbres)
NbIter=np.zeros(nbres); NbIterAdapt=np.zeros(nbres)

plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

# External loop on investigated contrast OR discretizations
for res in range(nbres):

   # Odd number of pixels along direction 1
   if len(N1vect)>1:
       N1=int(N1vect[res]) #(N2=N1)
   elif len(z)>=1:
       N1=int(N1vect[0]) #(N2=N1)

   # Third direction
   H3=1; N3=1 # For the time being this has to be 1, i.e. the computation is 2D

   ##
   ######################## Mesh ########################

   N2=N1*int(np.floor(H2/H1)); N2=2*int(np.floor(N2/2))+1 # to get an odd number
   grid0 = generateGrid( N1, N2, N3, H1, H2, H3, 0 )

   ##
   ########################  Material ########################

   # Material contrast
   if len(z)>1:
      kincl=z[res]
   elif len(N1vect)>=1:
      kincl=z[0]
   kmat=1.

   if config=='spheres':
      # Circular inclusions
      R=[0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125]
      C1=[0.8*H1/10, 2.9*H1/10, 2.8*H1/10, 5.5*H1/10, 6.*H1/10, 8.2*H1/10, 9.5*H1/10]
      C2=[0.65*H2/10, 3.5*H2/10, 7.5*H2/10, 0.25*H2/10, 5.*H2/10, 7.5*H2/10, 4*H2/10]
      Incl,_=Spheres(R,C1,C2,grid0.X,grid0.Y)
   elif config=='obnosov':
      # Obnosov
      Incl=Obnosov(grid0.X,grid0.Y)
      # # Exact effective conductivity
      # z=kincl/kmat
      # kEffEx=np.sqrt((1+3*z)/(3+z))

   k=kincl*Incl+kmat*(1-Incl)

   ##
   ######################## Cell problems solution computation ########################

   Eps=expand(EpsVal,grid0)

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
   epsf,sig,errlist=CGspC0(const_law,const_law0,Eps,Tol,grid0)
   eps=Eps+epsf

   # Effective property
   kEffWv[res],kEffsigv[res]=PropEff(eps,Eps,const_law)

   ##
   ######################## Definition of target density ########################

   # Definition using the periodic fluctuation part of the field only
   Normgrad=np.sqrt(1+epsf[:,:,:,0]**2+epsf[:,:,:,1]**2+epsf[:,:,:,2]**2)
   Normgradfilt = gaussian_filter(Normgrad,2,mode='wrap',truncate=2.0) # imgaussfilt(Normgrad,2,'Padding','circular')

   # Figures
   dmap=ListedColormap(inferno_data)
   PlotPlane=0

   if graph==True:
      plt.figure(1); plt.clf()
      plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],k[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title('Microstructure'); plt.colorbar()
      plt.axis('equal')
      plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

      plt.figure(11); plt.clf()
      plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsf[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.colorbar()
      #plt.title('$e_{1}$')
      plt.axis('equal')
      plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

      plt.figure(12); plt.clf()
      plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsf[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.colorbar()
      plt.title('$e_{2}$')
      plt.axis('equal')
      plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

      plt.figure(2); plt.clf()
      plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],Normgrad[:,:,PlotPlane],shading='auto',cmap=dmap)
      #plt.title('Norm of gradient of solution (fluctuation)'); plt.colorbar()
      plt.axis('equal')
      plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   ##
   ######################## Mesh density function ########################

   # Def of control function (to be the target density after possible
   # smoothing, scaling and normalization)

   if monitor=='solution':
      ControlFct=Normgradfilt
   elif monitor=='dist2Spheres':
      ControlFct=1/dist2Spheres(R,C1,C2,X,Y)
   elif monitor=='interface':
      ControlFct=interface(k,grid0)
   elif monitor=='cornerfct':
      ControlFct=cornerfct(X,Y,[0.25, 0.25, 0.75, 0.75],[0.25, 0.75, 0.25, 0.75],0.075,6.e-2)

   # # Diffusion to smooth out the control function
   # dx=d1; M=20
   # beta=M*dx**2
   # ControlFctDiff=ITF(TF(ControlFct)/(1+beta*(K1**2+K2**2+K3**2)))
   # ControlFct=ControlFctDiff

   # Scaling and normalization
   minV=np.min(ControlFct); maxV=np.max(ControlFct)
   ControlFct=amax*(ControlFct-minV)/(maxV-minV) + amin*(ControlFct-maxV)/(minV-maxV)

   ControlFct=ControlFct*(np.sum(1/ControlFct)/(N1*N2*N3))
   #target = griddedInterpolant(X,Y,ControlFct)
   target = ControlFct

   if graph==True:
      plt.figure(4); plt.clf()
      plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],target[:,:,PlotPlane],shading='auto',cmap=dmap)
      plt.axis('equal'); plt.colorbar(); plt.title('Target density')
      plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   ##
   ######################## Move Mesh ########################
   phi0 = np.zeros((N1,N2,N3)) # Initialize potential
   gridm,errlistMA,nitCGeff,steps,_,_,_ = movemesh2( grid0,target,phi0,1e-6,1,bounds,True,True ) # Solve Monge-Ampère equation
   #x,y,F,J=analyticalmap(X,Y,2,1.95) # Use analytical transformation

   # ##
   # # Sanity check
   # x=X; y=Y
   # F=np.zeros(np.shape(F))
   # F[:,:,:,0]=1.; F[:,:,:,1]=1.; F[:,:,:,2]=0.
   # J=np.ones(np.shape(J))

   targetm = pixelsInterpolation( grid0, gridm, target, bounds )

   ##
   # Figures

   if graph==True:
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
      plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],k[:,:,0],shading='auto',cmap='bone_r')
      # On fine grids draw only every s-th grid line (at most ~65 per direction),
      # otherwise the plot is unreadable and very slow (esp. in Octave)
      s=max(1,int(np.ceil(N1/65)))
      plt.plot(gridm.X[:,0::s,0],gridm.Y[:,0::s,0],color='#4DBEEE',linewidth=1.5)
      plt.plot(gridm.X[0::s,:,0].T,gridm.Y[0::s,:,0].T,color='#D95319',linewidth=1.5)
      plt.axis('equal'); plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])
      plt.title('Adapted grid, N=%d (every %d-th line)' % (N1,s))

   ##
   ######################## Virtual fields ########################

   # Virtual fields
   Epsv=np.zeros(np.shape(Eps))
   Epsv[:,:,:,0] = gridm.F[:,:,:,0]*Eps[:,:,:,0] + gridm.F[:,:,:,2]*Eps[:,:,:,1]
   Epsv[:,:,:,1] = gridm.F[:,:,:,2]*Eps[:,:,:,0] + gridm.F[:,:,:,1]*Eps[:,:,:,1]

   # Map and transform the conductivity
   if config=='spheres':
      Inclm,_=Spheres(R,C1,C2,gridm.X,gridm.Y)
   elif config=='obnosov':
      Inclm=Obnosov(gridm.X,gridm.Y)

   km=kincl*Inclm+kmat*(1-Inclm)

   kv = virtualconductivity_tensor(km,gridm)

   # Reference conductivity
   eigmin=1.e10*np.ones((N1,N2,N3)); eigmax=1.e-10*np.ones((N1,N2,N3))
   for i1 in range(N1):
      for i2 in range(N2):
         for i3 in range(N3):
            klocal=np.array([[kv[i1,i2,i3,0], kv[i1,i2,i3,2]], [kv[i1,i2,i3,2], kv[i1,i2,i3,1]]])
            eiglocal=np.linalg.eigvalsh(klocal)
            eigmin[i1,i2,i3]=min(eigmin[i1,i2,i3],np.min(eiglocal)); eigmax[i1,i2,i3]=max(eigmax[i1,i2,i3],np.max(eiglocal))
   kv0=(np.min(eigmin)+np.max(eigmax))/2

   ######################## Compute problem solution on adapted grid ########################

   const_law = SimpleNamespace()
   const_law.k = kv; const_law.funct = conductivity
   const_law0 = SimpleNamespace()
   const_law0.k = kv0; const_law0.funct = conductivity

   # The error is here normalized relatively to the loading

   # epsfC,sigC,errlistAdapt=fixedpoint(const_law,0,kv0,Epsv,Tol*NC0Eps,gridm)
   # errlistAdapt=errlistAdapt/NC0Eps
   epsfC,sigC,errlistAdapt = CGspC0(const_law,const_law0,Epsv,Tol,gridm)
   epsC = Epsv+epsfC

   ##
   # Transport and effective properties

   # Effective property in computational domain Omega_C
   WeffC=np.sum(epsC[:,:,:,0]*sigC[:,:,:,0] + epsC[:,:,:,1]*sigC[:,:,:,1] + epsC[:,:,:,2]*sigC[:,:,:,2])
   kEffWAdaptCv[res]=WeffC/np.sum(Eps[:,:,:,0]*Eps[:,:,:,0])

   # stress field-based definition in computational domain Omega_C
   FsigC=np.zeros(np.shape(sigC))
   FsigC[:,:,:,0] = gridm.F[:,:,:,0]*sigC[:,:,:,0] + gridm.F[:,:,:,2]*sigC[:,:,:,1]
   FsigC[:,:,:,1] = gridm.F[:,:,:,2]*sigC[:,:,:,0] + gridm.F[:,:,:,1]*sigC[:,:,:,1]
   kEffsigAdaptCv[res]= np.sum(FsigC)/np.sum(Eps[:,:,:,0])

   # Solution on Omega_C transported back on physical domain Omega_P
   epsfP=np.zeros(np.shape(epsfC))
   epsfP[:,:,:,0] = (gridm.F[:,:,:,1]*epsfC[:,:,:,0]-gridm.F[:,:,:,2]*epsfC[:,:,:,1])/gridm.J[:,:,:]
   epsfP[:,:,:,1] = (-gridm.F[:,:,:,2]*epsfC[:,:,:,0]+gridm.F[:,:,:,0]*epsfC[:,:,:,1])/gridm.J[:,:,:]

   # Effective property in physical domain Omega_P
   kEffWAdaptPv[res],kEffsigAdaptPv[res]=PropEff(epsfP+Eps,Eps,const_law)

   # Display computed effective properties (= A11, loading EpsVal along x)
   print('\n[%d/%d] N=%d, z=%g' % (res+1,nbres,N1,kincl))
   print('  Regular grid : kEffW=%.10f  kEffsig=%.10f  (%d CG it.)' % (kEffWv[res],kEffsigv[res],len(errlist)))
   print('  Adapted (C)  : kEffW=%.10f  kEffsig=%.10f  (%d CG it.)' % (kEffWAdaptCv[res],kEffsigAdaptCv[res],len(errlistAdapt)))
   print('  Adapted (P)  : kEffW=%.10f  kEffsig=%.10f' % (kEffWAdaptPv[res],kEffsigAdaptPv[res]))
   if config=='obnosov' and kmat==1:
      kEffObn=np.sqrt((1+3*kincl)/(3+kincl)) # exact effective conductivity (Obnosov)
      print('  Exact (Obnosov) = %.10f -> rel. error regular %.3e, adapted %.3e' % (kEffObn,
         abs(kEffWv[res]-kEffObn)/kEffObn,abs(kEffWAdaptCv[res]-kEffObn)/kEffObn))
   if graph==True: plt.pause(0.001) # drawnow

   ##
   # Figures

   if graph==True:
      f5=plt.figure(5,figsize=(9,5.5)); plt.clf()
      plt.loglog(np.arange(1,len(errlistMA)+1),errlistMA,color=[0.4660, 0.6740, 0.1880],linewidth=1.5)
      plt.loglog(np.arange(1,len(errlist)+1),errlist,'--',color=[1., 0.6, 0.6],linewidth=1.5)
      #plt.loglog(errlistCG,'--',color=[1., 0., 0.],linewidth=1.5)
      plt.loglog(np.arange(1,len(errlistAdapt)+1),errlistAdapt,'-',color=[0.6, 0.6, 1.],linewidth=1.5)
      #plt.loglog(errlistAdaptCG,'-',color=[0., 0., 1.],linewidth=1.5)
      plt.xlim([1, max([len(errlist),len(errlistMA),len(errlistAdapt)])])
      #plt.ylim([np.min(np.concatenate((errlist,errlistMA,errlistAdapt))), np.max(np.concatenate((errlist,errlistMA,errlistAdapt)))])
      plt.ylim([Tol, np.max(np.concatenate((errlist,errlistMA,errlistAdapt)))])
      #plt.title('Errors in iterative schemes')
      plt.xlabel('n'); plt.ylabel('Iteration error')
      #plt.legend(['Monge-Ampere eq.','','Regular grid Fig. 16(a)','','Adapted grid Fig. 16(b)'])
      plt.legend(['Monge-Ampere','Regular grid','Adapted grid'])
      plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

      plt.figure(201); plt.clf()
      plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],kv[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.colorbar()
      #plt.title('Virtual microstructure: k_{11}')
      plt.axis('equal')
      plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

      plt.figure(202); plt.clf()
      plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],kv[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.colorbar()
      #plt.title('Virtual microstructure: k_{22}')
      plt.axis('equal')
      plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

      plt.figure(203); plt.clf()
      plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],kv[:,:,PlotPlane,2],shading='auto',cmap=dmap); plt.colorbar()
      #plt.title('Virtual microstructure: k_{12}')
      plt.axis('equal')
      plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

      plt.figure(101); plt.clf()
      plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],epsfP[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.colorbar()
      #plt.title('$e_{1}$ with mapping')
      plt.axis('equal')
      plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

      plt.figure(102); plt.clf()
      plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],epsfP[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.colorbar()
      plt.title('$e_{2}$ with mapping')
      plt.axis('equal')
      plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

   NbIter[res]=len(errlist)
   NbIterAdapt[res]=len(errlistAdapt)

##
# Convergence analysis relatively to the discretization

if len(z)>1:

       ### Reference effective properties (energy-based using CG)
   if config=='spheres':
      # Random circular inclusions:  N1=2^12+1, kmat=1, kincl=z=[2,5,10,50,100,200,500,1000] :
      # CG (submitted version)
      #     kEffEx=np.array([0.484379216980567,0.485215188698056,0.487627433173602,0.491570399458132,0.499346821668568,0.558431000335246,0.625761518381679,0.794310514421671,
      #             1.259421785801639,1.601067643978481,1.796666062354197,2.013460731426403,2.046054629441752,2.062998572660552,2.073507795263203,2.077175824079260])
      # CG with correction of error computation
      kEffEx=np.array([0.484379216968811,0.485215188689692,0.487627433167766,0.491570399455402,0.499346821666281,0.558431000333893,0.625761518381460,0.794310514421565,
              1.259421785801426,1.601067643978451,1.796666062354166,2.013460731448602,2.046054629531116,2.062998572917115,2.073507796332085,2.077175827518265])
   elif config=='obnosov':
      # Obnosov:  N1=2^12+1, kmat=1, kincl=z=[2,5,10,50,100,200,500,1000] :
      # CG (submitted version)
      #     kEffEx=np.array([0.578274408928638,0.579042235382860,0.581335547558105,0.585127116295359,0.592600015136421,0.647714579561974,0.707226993453771,0.845223734349074,
      #             1.183118693148019,1.413973178706597,1.543889903911230,1.687478863424746,1.709030349403824,1.720176934332068,1.726989740851878,1.729282819036094])
      # CG with correction of error computation
      kEffEx=np.array([0.578274408911090,0.579042235375040,0.581335547552040,0.585127116293068,0.592600015133566,0.647714579561514,0.707226993453277,0.845223734348435,
              1.183118693147998,1.413973178706571,1.543889903911201,1.687478863440483,1.709030349524000,1.720176934681675,1.726989741778178,1.729282823368099])

   f999=plt.figure(999,figsize=(9,5.5)); plt.clf()
   plt.loglog(z[0:8],abs(kEffEx[0:8]-kEffWv[0:8])/kEffEx[0:8],'r--o',linewidth=1.5)
   plt.loglog(z[8:16],abs(kEffEx[8:16]-kEffWv[8:16])/kEffEx[8:16],'r--o',linewidth=1.5)

   # plt.loglog(z[0:8],abs(kEffEx[0:8]-kEffWAdaptCv[0:8])/kEffEx[0:8],'b-d',linewidth=1.5)
   # plt.loglog(z[8:16],abs(kEffEx[8:16]-kEffWAdaptCv[8:16])/kEffEx[8:16],'b-d',linewidth=1.5)

   # Current run (monitor function selected above)
   plt.loglog(z[0:8],abs(kEffEx[0:8]-kEffWAdaptCv[0:8])/kEffEx[0:8],'b-d',linewidth=1.5)
   plt.loglog(z[8:16],abs(kEffEx[8:16]-kEffWAdaptCv[8:16])/kEffEx[8:16],'b-d',linewidth=1.5)

   # Comparison of monitor functions used for the article: requires the
   # results of separate runs saved as kEffWAdaptCvCorners/Solution/Interface
   # plt.loglog(z[0:8],abs(kEffEx[0:8]-kEffWAdaptCvCorners[0:8])/kEffEx[0:8],'-d',color=[0., 0., 1.],linewidth=1.5)
   # plt.loglog(z[8:16],abs(kEffEx[8:16]-kEffWAdaptCvCorners[8:16])/kEffEx[8:16],'-d',color=[0., 0., 1.],linewidth=1.5)
   # plt.loglog(z[0:8],abs(kEffEx[0:8]-kEffWAdaptCvSolution[0:8])/kEffEx[0:8],'-d',color=[0.75, 0.75, 1.],linewidth=1.5)
   # plt.loglog(z[8:16],abs(kEffEx[8:16]-kEffWAdaptCvSolution[8:16])/kEffEx[8:16],'-d',color=[0.75, 0.75, 1.],linewidth=1.5)
   # plt.loglog(z[0:8],abs(kEffEx[0:8]-kEffWAdaptCvInterface[0:8])/kEffEx[0:8],'-d',color=[0.5, 0.5, 1.],linewidth=1.5)
   # plt.loglog(z[8:16],abs(kEffEx[8:16]-kEffWAdaptCvInterface[8:16])/kEffEx[8:16],'-d',color=[0.5, 0.5, 1.],linewidth=1.5)

   #  plt.loglog(z[0:8],abs(kEffEx[0:8]-kEffWAdaptCvDistance[0:8])/kEffEx[0:8],'-d',color=[0.5, 0.5, 1.],linewidth=1.5)
   #  plt.loglog(z[8:16],abs(kEffEx[8:16]-kEffWAdaptCvDistance[8:16])/kEffEx[8:16],'-d',color=[0.5, 0.5, 1.],linewidth=1.5)

   plt.legend(['Regular grid','_nolegend_','Adapted grid'],loc='lower right'); plt.xlabel('z'); plt.ylabel('Relative error')
   plt.xticks(z); plt.xlim([np.min(z), np.max(z)]); plt.ylim([2e-5, 3.e-2])
   plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')


   f9999=plt.figure(9999,figsize=(9,5.5)); plt.clf()

   # plt.semilogx(z[0:8],NbIterAdapt[0:8]/NbIter[0:8],'b-d',linewidth=1.5)
   # plt.semilogx(z[8:16],NbIterAdapt[8:16]/NbIter[8:16],'b-d',linewidth=1.5)

   # Current run
   plt.semilogx(z[0:8],NbIterAdapt[0:8]/NbIter[0:8],'b-d',linewidth=1.5)
   plt.semilogx(z[8:16],NbIterAdapt[8:16]/NbIter[8:16],'b-d',linewidth=1.5)

   # Comparison of monitor functions (requires separately saved runs, see above)
   # plt.semilogx(z[0:8],NbIterAdaptCorners[0:8]/NbIter[0:8],'-d',color=[0., 0., 1.],linewidth=1.5)
   # plt.semilogx(z[8:16],NbIterAdaptCorners[8:16]/NbIter[8:16],'-d',color=[0., 0., 1.],linewidth=1.5)
   # plt.semilogx(z[0:8],NbIterAdaptSolution[0:8]/NbIter[0:8],'-d',color=[0.75, 0.75, 1.],linewidth=1.5)
   # plt.semilogx(z[8:16],NbIterAdaptSolution[8:16]/NbIter[8:16],'-d',color=[0.75, 0.75, 1.],linewidth=1.5)
   # plt.semilogx(z[0:8],NbIterAdaptInterface[0:8]/NbIter[0:8],'-d',color=[0.5, 0.5, 1.],linewidth=1.5)
   # plt.semilogx(z[8:16],NbIterAdaptInterface[8:16]/NbIter[8:16],'-d',color=[0.5, 0.5, 1.],linewidth=1.5)

   # plt.semilogx(z[0:8],NbIterAdaptDistance[0:8]/NbIter[0:8],'-d',color=[0.5, 0.5, 1.],linewidth=1.5)
   # plt.semilogx(z[8:16],NbIterAdaptDistance[8:16]/NbIter[8:16],'-d',color=[0.5, 0.5, 1.],linewidth=1.5)

   #plt.legend(['Regular grid','_nolegend_','Adapted grid'],loc='lower right')
   plt.xlabel('z'); plt.ylabel('Iteration number ratio')
   plt.xticks(z); plt.xlim([np.min(z), np.max(z)]) #plt.ylim([2e-5, 3.e-2])
   plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

elif len(N1vect)>1:

   ### Reference effective properties (energy-based)
   if config=='spheres':
       # Random circular inclusions: kmat=1, kincl=10, N1=2^12+1 :
       # kEffEx=1.796666062352937 # fixed-point
       # kEffEx=1.796666062354197 # CG (submitted version)
       kEffEx=1.796666062354166 # CG with correction of error computation
   elif config=='obnosov':
       # Obnosov: kmat=1, kincl=10, N1=2^12+1 :
       # kEffEx=1.543889903909820 # fixed-point
       # kEffEx=1.543889903911230 # CG (submitted version)
       kEffEx=1.543889903911201 # CG with correction of error computation

   f999=plt.figure(999,figsize=(9,5.5)); plt.clf()
   plt.semilogy(np.log2(N1vect-1)+1,abs(kEffEx-kEffWv)/kEffEx,'r--o',linewidth=1.5)
   plt.semilogy(np.log2(N1vect-1)+1,abs(kEffEx-kEffWAdaptCv)/kEffEx,'b-d',linewidth=1.5)
   #  plt.semilogy(np.log2(N1vect-1)+1,abs(kEffEx-kEffWAdaptCvCorners)/kEffEx,'-d',color=[0., 0., 1.],linewidth=1.5)
   #  plt.semilogy(np.log2(N1vect-1)+1,abs(kEffEx-kEffWAdaptCvSolution)/kEffEx,'-d',color=[0., 0., 1.],linewidth=1.5)
   #  plt.semilogy(np.log2(N1vect-1)+1,abs(kEffEx-kEffWAdaptCvInterface)/kEffEx,'-d',color=[0.75, 0.75, 1.],linewidth=1.5)
   #  plt.semilogy(np.log2(N1vect-1)+1,abs(kEffEx-kEffWAdaptCvDistance)/kEffEx,'-d',color=[0.5, 0.5, 1.],linewidth=1.5)
   # plt.semilogy(N1vect,abs(kEffEx-kEffsigAdaptCv)/kEffEx,linewidth=1.5)
   # plt.semilogy(N1vect,abs(kEffEx-kEffWAdaptPv)/kEffEx,linewidth=1.5)
   # plt.semilogy(N1vect,abs(kEffEx-kEffsigAdaptPv)/kEffEx,linewidth=1.5)
   # plt.legend(['W MS','W Adapt C','sig Adapt C','W Adapt P','sig Adapt P'])
   plt.legend(['Regular grid','Adapted grid']); plt.xlabel('N'); plt.ylabel('Relative error')
   plt.xticks(np.log2(N1vect-1)+1); plt.xlim([np.min(np.log2(N1vect-1)+1), np.max(np.log2(N1vect-1)+1)])
   Xticklabels = ['$2^{%d}+1$' % v for v in np.round(np.log2(N1vect))]
   plt.gca().set_xticklabels(Xticklabels)
   plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')


   f9999=plt.figure(9999,figsize=(9,5.5)); plt.clf()

   #plt.semilogy(np.log2(N1vect-1)+1,NbIterAdapt/NbIter,'b-d',linewidth=1.5)

   # Current run
   plt.semilogy(np.log2(N1vect-1)+1,NbIterAdapt/NbIter,'b-d',linewidth=1.5)
   # Comparison of monitor functions (requires separately saved runs)
   # plt.semilogy(np.log2(N1vect-1)+1,NbIterAdaptCorners/NbIter,'-d',color=[0., 0., 1.],linewidth=1.5)
   # plt.semilogy(np.log2(N1vect-1)+1,NbIterAdaptSolution/NbIter,'-d',color=[0.75, 0.75, 1.],linewidth=1.5)
   # plt.semilogy(np.log2(N1vect-1)+1,NbIterAdaptInterface/NbIter,'-d',color=[0.5, 0.5, 1.],linewidth=1.5)
   # plt.semilogy(np.log2(N1vect-1)+1,NbIterAdaptDistance/NbIter,'-d',color=[0., 0., 1.],linewidth=1.5)

   #plt.legend(['Regular grid','_nolegend_','Adapted grid'],loc='lower right')
   plt.xlabel('N'); plt.ylabel('Iteration number ratio')
   plt.xticks(np.log2(N1vect-1)+1); plt.xlim([np.min(np.log2(N1vect-1)+1), np.max(np.log2(N1vect-1)+1)])
   Xticklabels = ['$2^{%d}+1$' % v for v in np.round(np.log2(N1vect))]

   plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

plt.show()
