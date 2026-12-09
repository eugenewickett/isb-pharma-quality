# Simulation of equilibria under revised retailer utility with per-unit (not fixed) penalty
# 30-NOV-26

# supVec = (w_i, Lambda_i)
# retVec = (q_1, q_2)
# envirDict = {b, cS, L, H}
# supPen, retPen are entered individually

import numpy as np
import matplotlib
import matplotlib.patches as mpatches
import textwrap
from scipy.optimize import fsolve
from matplotlib.widgets import Slider
import scipy.optimize as scipyOpt
from matplotlib.widgets import RadioButtons
from numpy.core.multiarray import ndarray

# matplotlib.use('qt5agg',force=True)  # pycharm backend doesn't support interactive plots, so we use qt here
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)
plt.rcParams["font.family"] = "serif"

def Sup1Util(supVec, retVec, envirDict, supPen):
    # Returns supplier 1 utility
    # Get quality investment cost
    if supVec[1] == envirDict['H']: # Yes qual investment
        cS = envirDict['cS']
    elif supVec[1] == envirDict['L']:  # No qual investment
        cS = 0
    else:
        print('INVALID SUPPLIER QUALITY LEVEL')
        exit()
    q = retVec[0] # S1
    return q*(supVec[0]-cS) - (1-supVec[1])*supPen

def Sup2Util(supVec, retVec, envirDict, supPen):
    # Returns supplier 2 utility
    # Get quality investment cost
    if supVec[1] == envirDict['H']: # Yes qual investment
        cS = envirDict['cS']
    elif supVec[1] == envirDict['L']:  # No qual investment
        cS = 0
    else:
        print('INVALID SUPPLIER QUALITY LEVEL')
        exit()
    q = retVec[1]  # S2
    return q*(supVec[0]-cS) - (1-supVec[1])*supPen

def invDemPrice(qi, qj, b):
    return 1 - qi - b*qj

def qOpt(sup1Vec, sup2Vec, b, retPen):
    # Returns optimal order quantities from S1 and S2
    x1 = 1 - sup1Vec[0] - retPen * (1 - sup1Vec[1])
    x2 = 1 - sup2Vec[0] - retPen * (1 - sup2Vec[1])
    # dual sourcing condition
    if x1 > b*x2 and x2 > b*x1: # dual source
        q1 = (x1 - b * x2) / (2 * (1 - (b ** 2)))
        q2 = (x2 - b * x1) / (2 * (1 - (b ** 2)))
    elif x1 > 0 and x2 <= b*x1: # single source from S1
        q1 = x1 / 2
        q2 = 0
    elif x2 > 0 and x1 <= b*x2: # single source from S2
        q1 = 0
        q2 = x2 / 2
    else:
        q1, q2 = 0, 0
    return q1, q2

def RetUtil(sup1Vec, sup2Vec, envirDict, retPen):
    # Returns retailer's utility under dual sourcing
    w1, w2, qual1, qual2 = sup1Vec[0], sup2Vec[0], sup1Vec[1], sup2Vec[1]
    b = envirDict['b']
    q1, q2 = qOpt(sup1Vec, sup2Vec, b, retPen)
    prof1 = q1 * (invDemPrice(q1, q2, b) - w1 - retPen*(1-sup1Vec[1]))
    prof2 = q2 * (invDemPrice(q2, q1, b) - w2 - retPen*(1-sup1Vec[1]))
    return prof1 + prof2, q1, q2

# COPIED FROM PARSHURAM'S CODE
def pricing(a1, a2, b, cS):
    """Pricing equilibrium for net intercepts (a1, a2). Returns margins m, quantities q, gross profits P."""
    if a1 < a2:                                  # relabel so the first argument is the stronger supplier
        m, q, P = pricing(a2, a1, b)
        return m[::-1], q[::-1], P[::-1]
    beta = 2 - b**2
    if a1 <= 0:                                  # (N) no trade
        return (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
    if a2 <= b*a1/2:                             # (M) monopoly
        return (a1/2, 0.0), (a1/4, 0.0), (a1**2/8, 0.0)
    if a2 <= b*a1/beta:                          # (X) limit pricing, weaker supplier prices at cost
        m1 = a1 - a2/b; q1 = a2/(2*b)
        return (m1, 0.0), (q1, 0.0), (m1*q1, 0.0)
    N1, N2 = beta*a1 - b*a2, beta*a2 - b*a1      # (D) dual sourcing
    m = (N1/(4 - b**2), N2/(4 - b**2))
    q = (N1/(2*(1 - b**2)*(4 - b**2)), N2/(2*(1 - b**2)*(4 - b**2)))
    # EOW ADD
    # Return S1, S2 prices instead
    return m[0], m[1] + cS

##############################
# PRIMARY SIMULATION BLOCK
##############################
pixWidth = 0.01  # Gap between X,Y pixels
Xmax, Ymax = 0.7, 0.3
Xmin, Ymin = 0.0, 0.0

wWidth = 0.005  # Gap between possible wholesale prices
wVec = np.arange(wWidth, 0.8, wWidth)  # Assume there are no on-path prices beyond 0.8

envirDict = {'b': 0.8, 'cS': 0.2, 'L':0.8, 'H':1.0}

Xvec, Yvec = np.arange(Xmin, Xmax+pixWidth, pixWidth), np.arange(Ymin, Ymax+pixWidth, pixWidth)

# Initialize return matrices
LLmat = np.full((Xvec.shape[0], Yvec.shape[0]), np.nan)
LHmat, HHmat = LLmat.copy(), LLmat.copy()

for Xind, Xcurr in enumerate(Xvec):
    aL, aH = 1 - Xcurr * (1 - envirDict['L']), 1 - envirDict['cS']  # Grab a_i values for pricing
    w1_LH_On, w2_LH_On = pricing(aL, aH, envirDict['b'], envirDict['cS'])  # Get on-path LH prices here
    for Yind, Ycurr in enumerate(Yvec):
        print('Evaluating X='+str(Xcurr)+', Y=' + str(Ycurr)+'...')
        for w1On in wVec:
            for w2On in wVec:
                # Check each quality profile
                ### LL ###
                isEquil = True
                sup1VecOn, sup2VecOn = [w1On, envirDict['L']], [w2On, envirDict['L']]
                # Check retailer on-path decision is dual
                retUtilOn, q1On, q2On = RetUtil(sup1VecOn, sup2VecOn, envirDict, Xcurr)
                qVecOn = [q1On, q2On]
                if q1On <= 0 or q2On <= 0:  # Dual sourcing violated
                    isEquil = False
                # If valid, check supplier off-path moves
                # S1 first
                if isEquil:
                    sup1UtilOn = Sup1Util(sup1VecOn, qVecOn, envirDict, Ycurr)
                    for w1Off in wVec:
                        if w1Off != w1On and isEquil:
                            # Check L first
                            sup1VecOffL = [w1Off, envirDict['L']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOffL, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffL, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup1VecOffH = [w1Off, envirDict['H']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOffH, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffH, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                # S2 second
                if isEquil:
                    sup2UtilOn = Sup2Util(sup2VecOn, qVecOn, envirDict, Ycurr)
                    for w2Off in wVec:
                        if w2Off != w2On and isEquil:
                            # Check L first
                            sup2VecOffL = [w2Off, envirDict['L']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOn, sup2VecOffL, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffL, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup2VecOffH = [w2Off, envirDict['H']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOn, sup2VecOffH, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffH, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                # If isEquil is still valid, then sum the wholesale prices and add to the LLmat
                if isEquil:
                    LLmat[Xind, Yind] = w1On + w2On
                    print('LL eq found at X='+str(Xcurr)+', Y='+str(Ycurr)+'; w1='+str(w1On)+', w2='+str(w2On))
                ### LH ###
                if w2On > envirDict['cS']:
                    isEquil = True
                else:
                    isEquil = False
                sup1VecOn, sup2VecOn = [w1On, envirDict['L']], [w2On, envirDict['H']]
                # Check retailer on-path decision is dual
                retUtilOn, q1On, q2On = RetUtil(sup1VecOn, sup2VecOn, envirDict, Xcurr)
                qVecOn = [q1On, q2On]
                if q1On <= 0 or q2On <= 0:  # Dual sourcing violated
                    isEquil = False
                # If valid, check supplier off-path moves
                # S1 first
                if isEquil:
                    sup1UtilOn = Sup1Util(sup1VecOn, qVecOn, envirDict, Ycurr)
                    for w1Off in wVec:
                        if w1Off != w1On and isEquil:
                            # Check L first
                            sup1VecOffL = [w1Off, envirDict['L']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOffL, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffL, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup1VecOffH = [w1Off, envirDict['H']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOffH, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffH, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                # S2 second
                if isEquil:
                    sup2UtilOn = Sup2Util(sup2VecOn, qVecOn, envirDict, Ycurr)
                    for w2Off in wVec:
                        if w2Off != w2On and isEquil:
                            # Check L first
                            sup2VecOffL = [w2Off, envirDict['L']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOn, sup2VecOffL, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffL, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup2VecOffH = [w2Off, envirDict['H']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOn, sup2VecOffH, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffH, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                # If isEquil is still valid, then sum the wholesale prices and add to the LHmat
                if isEquil:
                    LHmat[Xind, Yind] = w1On + w2On
                    print('LH eq found at X=' + str(Xcurr) + ', Y=' + str(Ycurr) + '; w1=' + str(
                        w1On) + ', w2=' + str(w2On))
                ### HH ###
                if w1On > envirDict['cS'] and w2On > envirDict['cS']:
                    isEquil = True
                else:
                    isEquil = False
                sup1VecOn, sup2VecOn = [w1On, envirDict['H']], [w2On, envirDict['H']]
                # Check retailer on-path decision is dual
                retUtilOn, q1On, q2On = RetUtil(sup1VecOn, sup2VecOn, envirDict, Xcurr)
                qVecOn = [q1On, q2On]
                if q1On <= 0 or q2On <= 0:  # Dual sourcing violated
                    isEquil = False
                # If valid, check supplier off-path moves
                # S1 first
                if isEquil:
                    sup1UtilOn = Sup1Util(sup1VecOn, qVecOn, envirDict, Ycurr)
                    for w1Off in wVec:
                        if w1Off != w1On and isEquil:
                            # Check L first
                            sup1VecOffL = [w1Off, envirDict['L']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOffL, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffL, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup1VecOffH = [w1Off, envirDict['H']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOffH, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffH, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                # S2 second
                if isEquil:
                    sup2UtilOn = Sup2Util(sup2VecOn, qVecOn, envirDict, Ycurr)
                    for w2Off in wVec:
                        if w2Off != w2On and isEquil:
                            # Check L first
                            sup2VecOffL = [w2Off, envirDict['L']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOn, sup2VecOffL, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffL, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup2VecOffH = [w2Off, envirDict['H']]
                            # Check retailer off-path decision
                            retUtilOff, q1Off, q2Off = RetUtil(sup1VecOn, sup2VecOffH, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffH, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                # If isEquil is still valid, then sum the wholesale prices and add to the HHmat
                if isEquil:
                    HHmat[Xind, Yind] = w1On + w2On
                    print('HH eq found at X=' + str(Xcurr) + ', Y=' + str(Ycurr) + '; w1=' + str(
                        w1On) + ', w2=' + str(w2On))
        # Check derived on-path LH prices from Parsh file
        isEquil = True
        sup1VecOn, sup2VecOn = [w1_LH_On, envirDict['L']], [w2_LH_On, envirDict['H']]
        retUtilOn, q1On, q2On = RetUtil(sup1VecOn, sup2VecOn, envirDict, Xcurr)
        qVecOn = [q1On, q2On]
        if q1On <= 0 or q2On <= 0:  # Dual sourcing violated
            isEquil = False
        # If valid, check supplier off-path moves
        # S1 first
        if isEquil:
            sup1UtilOn = Sup1Util(sup1VecOn, qVecOn, envirDict, Ycurr)
            for w1Off in wVec:
                if w1Off != w1_LH_On and isEquil:
                    # Check L first
                    sup1VecOffL = [w1Off, envirDict['L']]
                    # Check retailer off-path decision
                    retUtilOff, q1Off, q2Off = RetUtil(sup1VecOffL, sup2VecOn, envirDict, Xcurr)
                    qVecOff = [q1Off, q2Off]
                    sup1UtilOff = Sup1Util(sup1VecOffL, qVecOff, envirDict, Ycurr)
                    if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                        isEquil = False
                    # Check H second
                    sup1VecOffH = [w1Off, envirDict['H']]
                    # Check retailer off-path decision
                    retUtilOff, q1Off, q2Off = RetUtil(sup1VecOffH, sup2VecOn, envirDict, Xcurr)
                    qVecOff = [q1Off, q2Off]
                    sup1UtilOff = Sup1Util(sup1VecOffH, qVecOff, envirDict, Ycurr)
                    if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                        isEquil = False
        # S2 second
        if isEquil:
            sup2UtilOn = Sup2Util(sup2VecOn, qVecOn, envirDict, Ycurr)
            for w2Off in wVec:
                if w2Off != w2_LH_On and isEquil:
                    # Check L first
                    sup2VecOffL = [w2Off, envirDict['L']]
                    # Check retailer off-path decision
                    retUtilOff, q1Off, q2Off = RetUtil(sup1VecOn, sup2VecOffL, envirDict, Xcurr)
                    qVecOff = [q1Off, q2Off]
                    sup2UtilOff = Sup2Util(sup2VecOffL, qVecOff, envirDict, Ycurr)
                    if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                        isEquil = False
                    # Check H second
                    sup2VecOffH = [w2Off, envirDict['H']]
                    # Check retailer off-path decision
                    retUtilOff, q1Off, q2Off = RetUtil(sup1VecOn, sup2VecOffH, envirDict, Xcurr)
                    qVecOff = [q1Off, q2Off]
                    sup2UtilOff = Sup2Util(sup2VecOffH, qVecOff, envirDict, Ycurr)
                    if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                        isEquil = False
        # If isEquil is still valid, then sum the wholesale prices and add to the LHmat
        if isEquil:
            LHmat[Xind, Yind] = w1_LH_On + w2_LH_On
            print('LH eq found at X=' + str(Xcurr) + ', Y=' + str(Ycurr) + '; w1=' + str(
                w1_LH_On) + ', w2=' + str(w2_LH_On))

# Save matrices
# np.save('LLmat_30NOV.npy', LLmat)
# np.save('LHmat_30NOV.npy', LHmat)
# np.save('HHmat_30NOV.npy', HHmat)

# Plot
b, cS, L, H = envirDict['b'], envirDict['cS'], envirDict['L'], envirDict['H']
alval = 0.9
fig = plt.figure()
fig.suptitle(r'$b=$'+str(b)+', '+r'$c_S=$'+str(cS)+', '+r'$L=$'+str(L),
             fontsize=18, fontweight='bold')
ax = fig.add_subplot(111)

eqcolors = ['red',  'blue',  'green']
labels = ['LLFOC',   'LHFOC',  'HHFOC']

matList = [LLmat, LHmat,HHmat]
imlist = []
for xind, x in enumerate(matList):
    mycmap = matplotlib.colors.ListedColormap(['white', eqcolors[xind]], name='from_list', N=None)
    im = ax.imshow(x.T, vmin=-1, vmax=0.8, aspect='auto',
                            extent=(0, Xmax, 0, Ymax),
                            origin="lower", cmap=mycmap, alpha=alval)
    imlist.append(im)

# Fill in any non-equilibria regions
# Cthdist, Cbedist = (Ctheta_max)/numpts, (Cbeta_max)/numpts
# for i in range(CthetaVec.shape[0]):
#     for j in range(CbetaVec.shape[0]):
#         if np.nansum(eqMats[:, i, j])==0:  # No equilibria here
#             ax.add_patch(matplotlib.patches.Rectangle((CthetaVec[i],CbetaVec[j]),Cthdist,Cbedist,
#                hatch='/////////',fill=False,linewidth=0,snap=False))

legwidth = 20
wraplabels = ['\n'.join(textwrap.wrap(labels[i], width=legwidth)) for i in range(len(labels))]
patches = [mpatches.Patch(color=eqcolors[i], label=wraplabels[i], alpha=alval) for i in range(len(eqcolors))]
          # +[mpatches.Patch(hatch=r'/////////',fill=False,linewidth=0,snap=False,label='1-sup. eq.')]

# put those patched as legend-handles into the legend
ax.legend(handles=patches, bbox_to_anchor=(1.3, 1.0), loc='upper right', borderaxespad=0.1, fontsize=8)
ax.set_xbound(0, Xmax)
ax.set_ybound(0, Ymax)
ax.set_box_aspect(1)
plt.xlabel(r'$X$', fontsize=14)
plt.ylabel(r'$Y$', fontsize=14, rotation=0, labelpad=14)
plt.show()















##############################
# REPEAT WITHOUT SINGLE-SOURCING OPTIONS
##############################
def GetRetOptDecisNoSingSource(sup1Vec, sup2Vec, envirDict, retPen):
    # Returns retailer's best sourcing decision, one of 'Dual', or 'None',
    #       as well as the order quantities
    dualUtil, q1Dual, q2Dual = RetUtilDual(sup1Vec, sup2Vec, envirDict, retPen)
    #sing1Util, q1Sing1, q2Sing1 = RetUtilSingSup1(sup1Vec, sup2Vec, envirDict, retPen)
    #sing2Util, q1Sing2, q2Sing2 = RetUtilSingSup2(sup1Vec, sup2Vec, envirDict, retPen)
    # maxRetUtil = max([dualUtil,sing1Util,sing2Util])
    maxRetUtil = dualUtil
    if maxRetUtil < 0:  # All sourcing yields negative utility
        retPol = 'None'
        q1, q2 = 0, 0
    elif dualUtil == maxRetUtil:  # Dual sourcing
        retPol = 'Dual'
        q1, q2 = q1Dual, q2Dual
    # elif sing1Util == maxRetUtil:  # Single sourcing from S1
    #     retPol = 'Sing1'
    #     q1, q2 = q1Sing1, q2Sing1
    # elif sing2Util == maxRetUtil:  # Single sourcing from S1
    #     retPol = 'Sing2'
    #     q1, q2 = q1Sing2, q2Sing2
    return retPol, q1, q2


pixWidth = 0.02  # Gap between X,Y pixels
Xmax, Ymax = 0.54, 0.18

wWidth = 0.005  # Gap between possible wholesale prices
wVec = np.arange(wWidth, 0.8, wWidth)  # Assume there are no on-path prices beyond 0.8

envirDict = {'b': 0.7, 'cS': 0.15, 'L':0.8, 'H':1.0}

Xvec, Yvec = np.arange(0, Xmax+pixWidth, pixWidth), np.arange(0, Ymax+pixWidth, pixWidth)

# Initialize return matrices
LLmat = np.full((Xvec.shape[0], Yvec.shape[0]), np.nan)
LHmat, HHmat = LLmat.copy(), LLmat.copy()

for Xind, Xcurr in enumerate(Xvec):
    for Yind, Ycurr in enumerate(Yvec):
        print('Evaluating X='+str(Xcurr)+', Y=' + str(Ycurr)+'...')
        for w1On in wVec:
            for w2On in wVec:
                # Check each quality profile
                ### LL ###
                isEquil = True
                sup1VecOn, sup2VecOn = [w1On, envirDict['L']], [w2On, envirDict['L']]
                # Check retailer on-path decision is dual
                sourcePol, q1On, q2On = GetRetOptDecisNoSingSource(sup1VecOn, sup2VecOn, envirDict, Xcurr)
                qVecOn = [q1On, q2On]
                if not sourcePol == 'Dual':
                    isEquil = False
                # If valid, check supplier off-path moves
                # S1 first
                if isEquil:
                    sup1UtilOn = Sup1Util(sup1VecOn, qVecOn, envirDict, Ycurr)
                    for w1Off in wVec:
                        if w1Off != w1On and isEquil:
                            # Check L first
                            sup1VecOffL = [w1Off, envirDict['L']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecis(sup1VecOffL, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffL, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup1VecOffH = [w1Off, envirDict['H']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecis(sup1VecOffH, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffH, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                # S2 second
                if isEquil:
                    sup2UtilOn = Sup2Util(sup2VecOn, qVecOn, envirDict, Ycurr)
                    for w2Off in wVec:
                        if w2Off != w2On and isEquil:
                            # Check L first
                            sup2VecOffL = [w2Off, envirDict['L']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecis(sup1VecOn, sup2VecOffL, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffL, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup2VecOffH = [w2Off, envirDict['H']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecis(sup1VecOn, sup2VecOffH, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffH, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                # If isEquil is still valid, then sum the wholesale prices and add to the LLmat
                if isEquil:
                    LLmat[Xind, Yind] = w1On + w2On
                    print('LL eq found at X='+str(Xcurr)+', Y='+str(Ycurr)+'; w1='+str(w1On)+', w2='+str(w2On))
                ### LH ###
                if w2On > envirDict['cS']:
                    isEquil = True
                else:
                    isEquil = False
                sup1VecOn, sup2VecOn = [w1On, envirDict['L']], [w2On, envirDict['H']]
                # Check retailer on-path decision is dual
                sourcePol, q1On, q2On = GetRetOptDecisNoSingSource(sup1VecOn, sup2VecOn, envirDict, Xcurr)
                qVecOn = [q1On, q2On]
                if not sourcePol == 'Dual':
                    isEquil = False
                # If valid, check supplier off-path moves
                # S1 first
                if isEquil:
                    sup1UtilOn = Sup1Util(sup1VecOn, qVecOn, envirDict, Ycurr)
                    for w1Off in wVec:
                        if w1Off != w1On and isEquil:
                            # Check L first
                            sup1VecOffL = [w1Off, envirDict['L']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecis(sup1VecOffL, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffL, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup1VecOffH = [w1Off, envirDict['H']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecis(sup1VecOffH, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffH, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                # S2 second
                if isEquil:
                    sup2UtilOn = Sup2Util(sup2VecOn, qVecOn, envirDict, Ycurr)
                    for w2Off in wVec:
                        if w2Off != w2On and isEquil:
                            # Check L first
                            sup2VecOffL = [w2Off, envirDict['L']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecis(sup1VecOn, sup2VecOffL, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffL, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup2VecOffH = [w2Off, envirDict['H']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecis(sup1VecOn, sup2VecOffH, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffH, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                # If isEquil is still valid, then sum the wholesale prices and add to the LHmat
                if isEquil:
                    LHmat[Xind, Yind] = w1On + w2On
                    print('LH eq found at X=' + str(Xcurr) + ', Y=' + str(Ycurr) + '; w1=' + str(
                        w1On) + ', w2=' + str(w2On))
                ### HH ###
                if w1On > envirDict['cS'] and w2On > envirDict['cS']:
                    isEquil = True
                else:
                    isEquil = False
                sup1VecOn, sup2VecOn = [w1On, envirDict['H']], [w2On, envirDict['H']]
                # Check retailer on-path decision is dual
                sourcePol, q1On, q2On = GetRetOptDecisNoSingSource(sup1VecOn, sup2VecOn, envirDict, Xcurr)
                qVecOn = [q1On, q2On]
                if not sourcePol == 'Dual':
                    isEquil = False
                # If valid, check supplier off-path moves
                # S1 first
                if isEquil:
                    sup1UtilOn = Sup1Util(sup1VecOn, qVecOn, envirDict, Ycurr)
                    for w1Off in wVec:
                        if w1Off != w1On and isEquil:
                            # Check L first
                            sup1VecOffL = [w1Off, envirDict['L']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecisNoSingSource(sup1VecOffL, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffL, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup1VecOffH = [w1Off, envirDict['H']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecisNoSingSource(sup1VecOffH, sup2VecOn, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup1UtilOff = Sup1Util(sup1VecOffH, qVecOff, envirDict, Ycurr)
                            if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                isEquil = False
                # S2 second
                if isEquil:
                    sup2UtilOn = Sup2Util(sup2VecOn, qVecOn, envirDict, Ycurr)
                    for w2Off in wVec:
                        if w2Off != w2On and isEquil:
                            # Check L first
                            sup2VecOffL = [w2Off, envirDict['L']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecisNoSingSource(sup1VecOn, sup2VecOffL, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffL, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                            # Check H second
                            sup2VecOffH = [w2Off, envirDict['H']]
                            # Check retailer off-path decision
                            sourcePolOff, q1Off, q2Off = GetRetOptDecisNoSingSource(sup1VecOn, sup2VecOffH, envirDict, Xcurr)
                            qVecOff = [q1Off, q2Off]
                            sup2UtilOff = Sup2Util(sup2VecOffH, qVecOff, envirDict, Ycurr)
                            if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                isEquil = False
                # If isEquil is still valid, then sum the wholesale prices and add to the HHmat
                if isEquil:
                    HHmat[Xind, Yind] = w1On + w2On
                    print('HH eq found at X=' + str(Xcurr) + ', Y=' + str(Ycurr) + '; w1=' + str(
                        w1On) + ', w2=' + str(w2On))

    # np.save('LLmatNoSing.npy', LLmat)
    # np.save('LHmatNoSing.npy', LHmat)
    # np.save('HHmatNoSing.npy', HHmat)

# Plot
b, cS, L, H = envirDict['b'], envirDict['cS'], envirDict['L'], envirDict['H']
alval = 0.9
fig = plt.figure()
fig.suptitle(r'$b=$'+str(b)+', '+r'$c_S=$'+str(cS)+', '+r'$L=$'+str(L),
             fontsize=18, fontweight='bold')
ax = fig.add_subplot(111)

eqcolors = ['red',  'blue',  'green']
labels = ['LLFOC',   'LHFOC',  'HHFOC']

matList = [LLmat, LHmat,HHmat]
imlist = []
for xind, x in enumerate(matList):
    mycmap = matplotlib.colors.ListedColormap(['white', eqcolors[xind]], name='from_list', N=None)
    im = ax.imshow(x.T, vmin=-1, vmax=0.8, aspect='auto',
                            extent=(0, Xmax, 0, Ymax),
                            origin="lower", cmap=mycmap, alpha=alval)
    imlist.append(im)

# Fill in any non-equilibria regions
# Cthdist, Cbedist = (Ctheta_max)/numpts, (Cbeta_max)/numpts
# for i in range(CthetaVec.shape[0]):
#     for j in range(CbetaVec.shape[0]):
#         if np.nansum(eqMats[:, i, j])==0:  # No equilibria here
#             ax.add_patch(matplotlib.patches.Rectangle((CthetaVec[i],CbetaVec[j]),Cthdist,Cbedist,
#                hatch='/////////',fill=False,linewidth=0,snap=False))

legwidth = 20
wraplabels = ['\n'.join(textwrap.wrap(labels[i], width=legwidth)) for i in range(len(labels))]
patches = [mpatches.Patch(color=eqcolors[i], label=wraplabels[i], alpha=alval) for i in range(len(eqcolors))]
          # +[mpatches.Patch(hatch=r'/////////',fill=False,linewidth=0,snap=False,label='1-sup. eq.')]

# put those patched as legend-handles into the legend
ax.legend(handles=patches, bbox_to_anchor=(1.3, 1.0), loc='upper right', borderaxespad=0.1, fontsize=8)
ax.set_xbound(0, Xmax)
ax.set_ybound(0, Ymax)
ax.set_box_aspect(1)
plt.xlabel(r'$X$', fontsize=14)
plt.ylabel(r'$Y$', fontsize=14, rotation=0, labelpad=14)
plt.show()

######################
# 5-OCT MIXED-STRATEGY EQUILIBRIA SIMULATION
# Suppliers choose mu_i, which is probability between choosing L and H (higher mu_i is higher prob of H) and pay
# a proportion of c_S
######################

def Sup1UtilMixed(supVec, retVec, envirDict, supPen):
    # Returns supplier 1 utility under mixed-strategies
    # Get quality investment cost
    expQualLevel = supVec[1]*envirDict['H'] + (1-supVec[1])*envirDict['L']
    q = retVec[0] # S1
    return q*(supVec[0]-supVec[1]*envirDict['cS']) - (1-expQualLevel)*supPen

def Sup2UtilMixed(supVec, retVec, envirDict, supPen):
    # Returns supplier 2 utility under mixed-strategies
    # Get quality investment cost
    expQualLevel = supVec[1]*envirDict['H'] + (1-supVec[1])*envirDict['L']
    q = retVec[1]  # S2
    return q*(supVec[0]-supVec[1]*envirDict['cS']) - (1-expQualLevel)*supPen

def RetUtilDualMixed(sup1Vec, sup2Vec, envirDict, retPen):
    # Returns retailer's utility under dual sourcing
    w1, w2, mu1, mu2 = sup1Vec[0], sup2Vec[0], sup1Vec[1], sup2Vec[1]
    b, H, L = envirDict['b'], envirDict['H'], envirDict['L']
    q1, q2 = q1Opt(w1, w2, b), q2Opt(w1, w2, b)
    prof1, prof2 = q1 * (invDemPrice(q1, q2, b) - w1), q2 * (invDemPrice(q2, q1, b) - w2)
    probNoDetect = (mu1*H + (1-mu1)*L)*(mu2*H + (1-mu2)*L)
    insppen = retPen * (1 - probNoDetect)
    return prof1 + prof2 - insppen, q1, q2

def RetUtilSingSup1Mixed(sup1Vec, sup2Vec, envirDict, retPen):
    # Returns retailer's utility under single sourcing from Supplier 1
    w1, w2, mu1, mu2 = sup1Vec[0], sup2Vec[0], sup1Vec[1], sup2Vec[1]
    b, H, L = 0, envirDict['H'], envirDict['L']
    q1, q2 = q1Opt(w1, w2, b), 0
    prof1 = q1 * (invDemPrice(q1, q2, b) - w1)
    insppen = retPen * (1 - (mu1*H + (1-mu1)*L))
    return prof1 - insppen, q1, q2

def RetUtilSingSup2Mixed(sup1Vec, sup2Vec, envirDict, retPen):
    # Returns retailer's utility under single sourcing from Supplier 2
    w1, w2, mu1, mu2 = sup1Vec[0], sup2Vec[0], sup1Vec[1], sup2Vec[1]
    b, H, L = 0, envirDict['H'], envirDict['L']
    q1, q2 = 0, q2Opt(w1, w2, b)
    prof2 = q2 * (invDemPrice(q2, q1, b) - w2)
    insppen = retPen * (1 - (mu2*H + (1-mu2)*L))
    return prof2 - insppen, q1, q2

def GetRetOptDecisMixed(sup1Vec, sup2Vec, envirDict, retPen):
    # Returns retailer's best sourcing decision, one of 'Dual', 'Sing1', 'Sing2', or 'None',
    #       as well as the order quantities
    dualUtil, q1Dual, q2Dual = RetUtilDualMixed(sup1Vec, sup2Vec, envirDict, retPen)
    sing1Util, q1Sing1, q2Sing1 = RetUtilSingSup1Mixed(sup1Vec, sup2Vec, envirDict, retPen)
    sing2Util, q1Sing2, q2Sing2 = RetUtilSingSup2Mixed(sup1Vec, sup2Vec, envirDict, retPen)
    maxRetUtil = max([dualUtil,sing1Util,sing2Util])
    if maxRetUtil < 0:  # All sourcing yields negative utility
        retPol = 'None'
        q1, q2 = 0, 0
    elif dualUtil == maxRetUtil:  # Dual sourcing
        retPol = 'Dual'
        q1, q2 = q1Dual, q2Dual
    elif sing1Util == maxRetUtil:  # Single sourcing from S1
        retPol = 'Sing1'
        q1, q2 = q1Sing1, q2Sing1
    elif sing2Util == maxRetUtil:  # Single sourcing from S1
        retPol = 'Sing2'
        q1, q2 = q1Sing2, q2Sing2
    return retPol, q1, q2

##############################
# PRIMARY SIMULATION BLOCK
##############################
pixWidth = 0.1  # Gap between X,Y pixels
Xmax, Ymax = 0.54, 0.18

wWidth = 0.01  # Gap between possible wholesale prices
wVec = np.arange(wWidth, 0.4, wWidth)  # Assume there are no on-path prices beyond 0.8

muWidth = 0.05  # Gap between possible mu levels
muVec = np.arange(0.0, 1.0+muWidth, muWidth)

envirDict = {'b': 0.7, 'cS': 0.15, 'L':0.8, 'H':1.0}

Xvec, Yvec = np.arange(0, Xmax+pixWidth, pixWidth), np.arange(0, Ymax+pixWidth, pixWidth)

# Initialize return matrices
EQmatPrices = np.full((Xvec.shape[0], Yvec.shape[0]), np.nan)
EQmatMus = EQmatPrices.copy()

for Xind, Xcurr in enumerate(Xvec):
    for Yind, Ycurr in enumerate(Yvec):
        print('Evaluating X='+str(Xcurr)+', Y=' + str(Ycurr)+'...')
        for w1On in wVec:
            print('Evaluating w1On=' + str(w1On) + '...')
            for w2On in wVec:
                for mu1On in muVec:
                    for mu2On in muVec:
                        isEquil = True
                        sup1VecOn, sup2VecOn = [w1On, mu1On], [w2On, mu2On]
                        # Check retailer on-path decision is dual
                        sourcePol, q1On, q2On = GetRetOptDecisMixed(sup1VecOn, sup2VecOn, envirDict, Xcurr)
                        qVecOn = [q1On, q2On]
                        if not sourcePol == 'Dual':
                            isEquil = False
                        # If valid, check ALL sets of supplier off-path moves
                        # S1 first
                        if isEquil:
                            sup1UtilOn = Sup1UtilMixed(sup1VecOn, qVecOn, envirDict, Ycurr)
                            for w1Off in wVec:
                                for mu1Off in wVec:
                                    if (w1Off != w1On or mu1Off != mu1On) and isEquil:
                                        sup1VecOff = [w1Off, mu1Off]
                                        # Check retailer off-path decision
                                        sourcePolOff, q1Off, q2Off = GetRetOptDecisMixed(sup1VecOff, sup2VecOn, envirDict, Xcurr)
                                        qVecOff = [q1Off, q2Off]
                                        sup1UtilOff = Sup1UtilMixed(sup1VecOff, qVecOff, envirDict, Ycurr)
                                        if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                            isEquil = False
                        # S2 second
                        if isEquil:
                            sup2UtilOn = Sup2UtilMixed(sup2VecOn, qVecOn, envirDict, Ycurr)
                            for w2Off in wVec:
                                for mu2Off in wVec:
                                    if (w2Off != w2On or mu2Off != mu2On) and isEquil:
                                        sup2VecOff = [w2Off, mu2Off]
                                        # Check retailer off-path decision
                                        sourcePolOff, q1Off, q2Off = GetRetOptDecisMixed(sup1VecOn, sup2VecOff, envirDict, Xcurr)
                                        qVecOff = [q1Off, q2Off]
                                        sup2UtilOff = Sup2UtilMixed(sup2VecOff, qVecOff, envirDict, Ycurr)
                                        if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                            isEquil = False
                        # If isEquil is still valid, sum the wholesale prices and mu values and add to the matrices
                        if isEquil:
                            EQmatPrices[Xind, Yind] = w1On + w2On
                            EQmatMus[Xind, Yind] = mu1On + mu2On
                            print('Eq found at X='+str(Xcurr)+', Y='+str(Ycurr)+'; w1='+str(w1On)+', w2='+str(w2On)
                                  +'; mu1='+str(mu1On)+', mu2='+str(mu2On))
                            np.save('EQmatPrices.npy', EQmatPrices)
                            np.save('EQmatMus.npy', EQmatMus)

# Plot prices
b, cS, L, H = envirDict['b'], envirDict['cS'], envirDict['L'], envirDict['H']
alval = 0.9

fig = plt.figure()
fig.suptitle(r'$b=$'+str(b)+', '+r'$c_S=$'+str(cS)+', '+r'$L=$'+str(L),
             fontsize=18, fontweight='bold')
ax = fig.add_subplot(111)

eqcolors = ['red',  'blue',  'green']
labels = ['LLFOC',   'LHFOC',  'HHFOC']

matList = [EQmatPrices]
imlist = []
mycmap = matplotlib.colors.ListedColormap(['white', eqcolors[0]], name='from_list', N=None)
im = ax.imshow(EQmatPrices.T, vmin=0.0, vmax=0.8, aspect='auto',
                        extent=(0, Xvec.max(), 0, Yvec.max()),
                        origin="lower", cmap=mycmap, alpha=alval)
imlist.append(im)

# Fill in any non-equilibria regions
# Cthdist, Cbedist = (Ctheta_max)/numpts, (Cbeta_max)/numpts
# for i in range(CthetaVec.shape[0]):
#     for j in range(CbetaVec.shape[0]):
#         if np.nansum(eqMats[:, i, j])==0:  # No equilibria here
#             ax.add_patch(matplotlib.patches.Rectangle((CthetaVec[i],CbetaVec[j]),Cthdist,Cbedist,
#                hatch='/////////',fill=False,linewidth=0,snap=False))

legwidth = 20
wraplabels = ['\n'.join(textwrap.wrap(labels[i], width=legwidth)) for i in range(len(labels))]
patches = [mpatches.Patch(color=eqcolors[i], label=wraplabels[i], alpha=alval) for i in range(len(eqcolors))]
          # +[mpatches.Patch(hatch=r'/////////',fill=False,linewidth=0,snap=False,label='1-sup. eq.')]

# put those patched as legend-handles into the legend
ax.legend(handles=patches, bbox_to_anchor=(1.3, 1.0), loc='upper right', borderaxespad=0.1, fontsize=8)
ax.set_xbound(0, Xvec.max())
ax.set_ybound(0, Yvec.max())
ax.set_box_aspect(1)
plt.xlabel(r'$X$', fontsize=14)
plt.ylabel(r'$Y$', fontsize=14, rotation=0, labelpad=14)
plt.show()

# Plot quality levels
b, cS, L, H = envirDict['b'], envirDict['cS'], envirDict['L'], envirDict['H']
alval = 0.9
fig = plt.figure()
fig.suptitle(r'$b=$'+str(b)+', '+r'$c_S=$'+str(cS)+', '+r'$L=$'+str(L),
             fontsize=18, fontweight='bold')
ax = fig.add_subplot(111)

eqcolors = ['red',  'blue',  'green']
labels = ['LLFOC',   'LHFOC',  'HHFOC']

matList = [EQmatMus]
imlist = []
mycmap = matplotlib.colors.ListedColormap(['white', eqcolors[1]], name='from_list', N=None)
im = ax.imshow(EQmatMus.T, vmin=-1, vmax=0.8, aspect='auto',
                        extent=(0, Xmax, 0, Ymax),
                        origin="lower", cmap=mycmap, alpha=alval)
imlist.append(im)

# Fill in any non-equilibria regions
# Cthdist, Cbedist = (Ctheta_max)/numpts, (Cbeta_max)/numpts
# for i in range(CthetaVec.shape[0]):
#     for j in range(CbetaVec.shape[0]):
#         if np.nansum(eqMats[:, i, j])==0:  # No equilibria here
#             ax.add_patch(matplotlib.patches.Rectangle((CthetaVec[i],CbetaVec[j]),Cthdist,Cbedist,
#                hatch='/////////',fill=False,linewidth=0,snap=False))

legwidth = 20
wraplabels = ['\n'.join(textwrap.wrap(labels[i], width=legwidth)) for i in range(len(labels))]
patches = [mpatches.Patch(color=eqcolors[i], label=wraplabels[i], alpha=alval) for i in range(len(eqcolors))]
          # +[mpatches.Patch(hatch=r'/////////',fill=False,linewidth=0,snap=False,label='1-sup. eq.')]

# put those patched as legend-handles into the legend
ax.legend(handles=patches, bbox_to_anchor=(1.3, 1.0), loc='upper right', borderaxespad=0.1, fontsize=8)
ax.set_xbound(0, Xmax)
ax.set_ybound(0, Ymax)
ax.set_box_aspect(1)
plt.xlabel(r'$X$', fontsize=14)
plt.ylabel(r'$Y$', fontsize=14, rotation=0, labelpad=14)
plt.show()

#
# EQmatPrices
# array([[0.52, 0.48, 0.78],
#        [ nan,  nan, 0.78],
#        [ nan,  nan, 0.78],
#        [ nan,  nan, 0.78],
#        [0.2 , 0.64, 0.78],
#        [0.54, 0.76, 0.78],
#        [0.71, 0.78, 0.78]])
# EQmatMus
# array([[0. , 0. , 2. ],
#        [nan, nan, 2. ],
#        [nan, nan, 2. ],
#        [nan, nan, 2. ],
#        [1.2, 2. , 2. ],
#        [1.9, 2. , 2. ],
#        [2. , 2. , 2. ]])

#############
# Use higher fidelity around LHsqz area
wWidth = 0.005  # Gap between possible wholesale prices
wVec = np.arange(wWidth, 0.4, wWidth)  # Assume there are no on-path prices beyond 0.8

muWidth = 0.005  # Gap between possible mu levels
muVec = np.arange(0.0, 1.0+muWidth, muWidth)

Xvec, Yvec = np.array([0.4]), np.array([0.0])

EQmatPrices = np.full((Xvec.shape[0], Yvec.shape[0]), np.nan)
EQmatMus = EQmatPrices.copy()

for Xind, Xcurr in enumerate(Xvec):
    for Yind, Ycurr in enumerate(Yvec):
        print('Evaluating X='+str(Xcurr)+', Y=' + str(Ycurr)+'...')
        for w1On in wVec:
            print('Evaluating w1On=' + str(w1On) + '...')
            for w2On in wVec:
                for mu1On in muVec:
                    for mu2On in muVec:
                        isEquil = True
                        sup1VecOn, sup2VecOn = [w1On, mu1On], [w2On, mu2On]
                        # Check retailer on-path decision is dual
                        sourcePol, q1On, q2On = GetRetOptDecisMixed(sup1VecOn, sup2VecOn, envirDict, Xcurr)
                        qVecOn = [q1On, q2On]
                        if not sourcePol == 'Dual':
                            isEquil = False
                        # If valid, check ALL sets of supplier off-path moves
                        # S1 first
                        if isEquil:
                            sup1UtilOn = Sup1UtilMixed(sup1VecOn, qVecOn, envirDict, Ycurr)
                            for w1Off in wVec:
                                for mu1Off in wVec:
                                    if (w1Off != w1On or mu1Off != mu1On) and isEquil:
                                        sup1VecOff = [w1Off, mu1Off]
                                        # Check retailer off-path decision
                                        sourcePolOff, q1Off, q2Off = GetRetOptDecisMixed(sup1VecOff, sup2VecOn, envirDict, Xcurr)
                                        qVecOff = [q1Off, q2Off]
                                        sup1UtilOff = Sup1UtilMixed(sup1VecOff, qVecOff, envirDict, Ycurr)
                                        if sup1UtilOff > sup1UtilOn:  # There exists a better off-path move
                                            isEquil = False
                        # S2 second
                        if isEquil:
                            sup2UtilOn = Sup2UtilMixed(sup2VecOn, qVecOn, envirDict, Ycurr)
                            for w2Off in wVec:
                                for mu2Off in wVec:
                                    if (w2Off != w2On or mu2Off != mu2On) and isEquil:
                                        sup2VecOff = [w2Off, mu2Off]
                                        # Check retailer off-path decision
                                        sourcePolOff, q1Off, q2Off = GetRetOptDecisMixed(sup1VecOn, sup2VecOff, envirDict, Xcurr)
                                        qVecOff = [q1Off, q2Off]
                                        sup2UtilOff = Sup2UtilMixed(sup2VecOff, qVecOff, envirDict, Ycurr)
                                        if sup2UtilOff > sup2UtilOn:  # There exists a better off-path move
                                            isEquil = False
                        # If isEquil is still valid, sum the wholesale prices and mu values and add to the matrices
                        if isEquil:
                            EQmatPrices[Xind, Yind] = w1On + w2On
                            EQmatMus[Xind, Yind] = mu1On + mu2On
                            print('Eq found at X='+str(Xcurr)+', Y='+str(Ycurr)+'; w1='+str(w1On)+', w2='+str(w2On)
                                  +'; mu1='+str(mu1On)+', mu2='+str(mu2On))
                            np.save('EQmatPrices.npy', EQmatPrices)
                            np.save('EQmatMus.npy', EQmatMus)










