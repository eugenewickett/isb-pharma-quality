# Used for simulating WES and clinical detection times for cholera in some city

# IMPORTANT: For cholera, asymptomatic patients are a majority (~80%), and only
# product about 10^3 copies/10 mL per stool, which is below the LOD at the lab.
# Thus, we assume that asymptomatic patients do not impact WES calculations directly;
# these patients DO NOT infect others, DO NOT show up at the clinic, and CANNOT
# generally be measured by standard WES analysis.

# TODO: Biswajit, please check the logic of shedding and symptom onset; it seems odd that one could have symptoms prior to any shedding?
#       This might have to do with our choice of the South Africa distribution

import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import scipy.stats as sps
import pandas as pd

# First establish distribution for WES catchment sizes
minCatchment = 500
df_IndiaSTP = pd.read_csv('India_Operational_STPs.csv')
IndiaSTPcatchments = np.array(df_IndiaSTP[df_IndiaSTP['STP Catchment Size (population / area)'].between(minCatchment, 10**9)]['STP Catchment Size (population / area)'])
paretoParams = sps.pareto.fit(IndiaSTPcatchments, method='MLE')  # shape, location, scale
STPcatchmentsInt = [int(x) for x in IndiaSTPcatchments]

# OPTIONAL: Plot catchment distribution and examine Pareto fit
# count, bins, _ = plt.hist(IndiaSTPcatchments, 500, density=True, label='data')
# fitdensity = sps.pareto.pdf(bins,paretoParams[0],paretoParams[1],paretoParams[2])
# plt.plot(bins, fitdensity, linewidth=2, color='g', label='fit')
# plt.xlim([-100,5*10**5])
# plt.legend()
# plt.show()



# SIMULATION SETTINGS DICTIONARY
simDict = {
    'N_SIM': 2000,  # Number of simulation replications
    'MdetectTime': 150,  # Default 'big' value for when detection time doesn't occur; currently 6 mos./180 days
    'MpatientCount': 3000  # Default 'big' value for number of infections before stopping a replication
}

np.random.seed(44)
random.seed = 45

# CITY-BASED INPUTS

cityDict = {
    'cityName': '',  # City name for plots
    'prop_HC': 0.53,  # Healthcare coverage proportion
    'prop_WES': 0.9,  # WES coverage of population
    'prop_HCnoWES': 0.00,  # Pop'n proportion with HC coverage but no wastewater coverage
    'withinSegIntensity': 0.2,  # Within-segment infection intensity
    'WESfreq': 14,  # WES testing period; every WESfreq^th day a test occurs at every wastewater site
    'cityPop': 10440000,  # City population
    'WESsitePops': STPcatchmentsInt,  # List of potential population sizes using each WES site
    'useParetodist': True,  # Should a Pareto distribution be used for the infected site population? Ow WESsitePops is used
    'paretoParams': paretoParams,
    'WESTATDist': 2,  # Clinical lab TAT distribution type
    'WESTATParams': [[1, 2, 3], [0.35, 0.50, 0.15]]  # Parameters for clinical lab TAT
}

# PATHOGEN INPUTS
# For setting distributions:
#       0: Fixed
#       1: Uniform
#       2: Other
# For setting distribution parameters
#       Fixed:   [fixed value]
#       Uniform: [lower, upper]
#       Other:   [possibleValueList, possibleValueProbs]

pathDict = {
    'pathName': 'Cholera',  # Pathogen name
    'numClinCasesForDetection': 2,  # Number of confirmed clinical cases needed before action taken
    'prop_vax': 0.91,  # Vaccination proportion
    'clinPresProb': 0.5,  # Clinical presentation probability, i.e., chance of wanting to go to clinic when ill
    'k_decay': -0.014,  # Decay-rate constant within the wastewater system
    'labTestFuncType': 0,  # 0: exponential, 1: linear
    'labTestParams': [-3.7, 1.93],  # List of parameters for testing of a concentration
    'R0Dist': 1,  # R0 distribution type
    'R0Params': [5.7, 7.6],  # Parameters for R0
    'k0Dist': 0,  # k0 distribution type
    'k0Params': [4.5],  # Parameters for k0
    'beginShedDist': 1,  # Shedding onset distribution type
    'beginShedParams': [1, 10],  # Parameters for shedding onset distribution
    'numShedDaysDist': 1,  # Distribution for number of shedding days
    'numShedDaysParams':  [10, 14],  # Parameters for number of shedding days
    'shedLevelDist': 0,  # Distribution for shedding level on each shedding day
    'shedLevelParams': [10**8],  # Parameters for shedding-level distribution
    'beginSympDist': 1,  # Shedding onset distribution type
    'beginSympParams': [1, 5],  # Parameters for shedding onset distribution
    'clinPresDist': 1,  # Shedding onset distribution type
    'clinPresParams': [1, 7],  # Parameters for shedding onset distribution
    'clinTATDist': 2,  # Clinical lab TAT distribution type
    'clinTATParams': [[1, 2, 3], [0.35, 0.50, 0.15]]  # Parameters for clinical lab TAT
}


def GetR0(pathDict):
    """Returns the shedding onset day per the parameters of pathDict"""
    currR0 = 0
    if pathDict['R0Dist'] == 0:  # Use a fixed value
        currR0 = pathDict['R0Params'][0]
    elif pathDict['R0Dist'] == 1:  # Use a uniform value from [a, b]
        currR0 = np.random.uniform(pathDict['R0Params'][0], pathDict['R0Params'][1])
    return currR0


def Getk0(pathDict):
    """Returns the shedding onset day per the parameters of pathDict"""
    currk0 = 0
    if pathDict['k0Dist'] == 0:  # Use a fixed value
        currk0 = pathDict['k0Params'][0]
    elif pathDict['k0Dist'] == 1:  # Use a uniform value from [a, b]
        currk0 = np.random.uniform(pathDict['k0Params'][0], pathDict['k0Params'][1])
    return currk0


def GetBeginShedTime(infectedTime, pathDict):
    """Returns the shedding onset day per the parameters of pathDict"""
    bShedVal = 0
    if pathDict['beginShedDist'] == 0:  # Use a fixed shedding onset time
        bShedVal = pathDict['beginShedParams'][0]
    elif pathDict['beginShedDist'] == 1:  # Use a uniform [a, b] shedding onset time
        bShedVal = np.random.randint(pathDict['beginShedParams'][0], pathDict['beginShedParams'][1] + 1)
    elif pathDict['beginShedDist'] == 2:  # Use any other distribution
        # Parameter list must be [range, probs]
        bShedVal = int(np.random.choice(pathDict['beginShedParams'][0], p=pathDict['beginShedParams'][1], size=1)[0])
    return infectedTime + bShedVal


def GetShedLevelList(pathDict):
    """Returns a list of shed levels per the parameters of pathDict"""
    # First determine how many shed days we will have
    if pathDict['numShedDaysDist'] == 0:  # Use a fixed shedding onset time
        numShedDays = pathDict['numShedDaysParams'][0]
    elif pathDict['numShedDaysDist'] == 1:  # Use a uniform [a, b] shedding onset time
        numShedDays = np.random.randint(pathDict['numShedDaysParams'][0], pathDict['numShedDaysParams'][1] + 1)
    elif pathDict['numShedDaysDist'] == 2:  # Use any other distribution
        # Parameter list must be [range, probs]
        numShedDays = int(np.random.choice(pathDict['numShedDaysParams'][0], p=pathDict['numShedDaysParams'][1], size=1)[0])

    # Next determine the shedding level on each shedding day
    if pathDict['shedLevelDist'] == 0:  # Use a fixed shedding level each day
        shedLevelList = numShedDays*[pathDict['shedLevelParams'][0]]
    elif pathDict['shedLevelDist'] == 1:  # Use a uniform [a, b] shedding distribution on each day
        shedLevelList = []
        for i in range(numShedDays):
            shedLevelList.append(np.random.randint(pathDict['shedLevelParams'][0], pathDict['shedLevelParams'][1] + 1))
    elif pathDict['shedLevelDist'] == 2:  # Use any other distribution
        # Parameter list must be [range, probs]
        shedLevelList = []
        for i in range(numShedDays):
            shedLevelList.append(int(np.random.choice(pathDict['shedLevelParams'][0], p=pathDict['shedLevelParams'][1],
                                                      size=1)[0]))
    return shedLevelList


def GetBeginSymptomTime(infectedTime, pathDict):
    """Returns the symptom onset day per the parameters of pathDict"""
    bSympVal = 0
    if pathDict['beginSympDist'] == 0:  # Use a fixed shedding onset time
        bSympVal = pathDict['beginSympParams'][0]
    elif pathDict['beginSympDist'] == 1:  # Use a uniform [a, b] shedding onset time
        bSympVal = np.random.randint(pathDict['beginSympParams'][0], pathDict['beginSympParams'][1] + 1)
    elif pathDict['beginSympDist'] == 2:  # Use any other distribution
        # Parameter list must be [range, probs]
        bSympVal = int(np.random.choice(pathDict['beginSympParams'][0], p=pathDict['beginSympParams'][1], size=1)[0])
    return infectedTime + bSympVal


def GetClinPresTime(sym_b_time, pathDict):
    """Returns the clinical presentation day per the parameters of pathDict"""
    clinPresVal = 0
    if pathDict['clinPresDist'] == 0:  # Use a fixed shedding onset time
        clinPresVal = pathDict['clinPresParams'][0]
    elif pathDict['clinPresDist'] == 1:  # Use a uniform [a, b] shedding onset time
        clinPresVal = np.random.randint(pathDict['clinPresParams'][0], pathDict['clinPresParams'][1] + 1)
    elif pathDict['clinPresDist'] == 2:  # Use any other distribution
        # Parameter list must be [range, probs]
        clinPresVal = int(np.random.choice(pathDict['clinPresParams'][0], p=pathDict['clinPresParams'][1], size=1)[0])
    return int(sym_b_time + clinPresVal)


def GetClinLabResult(concentration, pathDict):
    """Returns a clinical lab result per the uncertainty type (exponential/linear) and the sample concentration"""
    if pathDict['labTestFuncType'] == 0:  # uncertainty is exponential in the concentration
        labResult = np.random.binomial(n=1, p=concentratProbExp(concentration, pathDict))
    if pathDict['labTestFuncType'] == 1:  # uncertainty is linear in the concentration
        labResult = np.random.binomial(n=1, p=concentratProbLin(concentration, pathDict))
    return labResult


def GetClinTAT(pathDict):
    """Returns the clinical TAT per the parameters of pathDict"""
    if pathDict['clinTATDist'] == 0:  # Use a fixed TAT
        clinTAT = pathDict['clinTATParams'][0]
    elif pathDict['clinTATDist'] == 1:  # Use a uniform [a, b] TAT
        clinTAT = np.random.randint(pathDict['clinTATParams'][0], pathDict['clinTATParams'][1] + 1)
    elif pathDict['clinTATDist'] == 2:  # Use any other distribution
        # Parameter list must be [range, probs]
        clinTAT = int(np.random.choice(pathDict['clinTATParams'][0], p=pathDict['clinTATParams'][1], size=1)[0])
    return clinTAT


def GetWESTAT(cityDict):
    """Returns the lab TAT per the parameters of cityDict"""
    if cityDict['WESTATDist'] == 0:  # Use a fixed value
        WESTAT = cityDict['WESTATParams'][0]
    elif cityDict['WESTATDist'] == 1:  # Use a uniform value from [a, b]
        WESTAT = np.random.randint(cityDict['WESTATParams'][0], cityDict['WESTATParams'][1] + 1)
    elif cityDict['WESTATDist'] == 2:  # Use any other distribution
        # Parameter list must be [range, probs]
        WESTAT = int(np.random.choice(cityDict['WESTATParams'][0], p=cityDict['WESTATParams'][1], size=1)[0])
    return WESTAT


def GetSegPropList(cityDict):
    """Returns a list of HC/WES segment proportions for a given city dictionary"""
    seg0_prop = 1 - cityDict['prop_WES'] - cityDict['prop_HCnoWES']  # propor. NO healthcare, NO wastewater coverage
    seg1_prop = cityDict['prop_WES'] - cityDict['prop_HC'] + cityDict[
        'prop_HCnoWES']  # propor. NO healthcare, YES wastewater coverage
    seg2_prop = cityDict['prop_HCnoWES']  # propor. YES healthcare, NO wastewater coverage
    seg3_prop = cityDict['prop_HC'] - cityDict['prop_HCnoWES']  # propor. YES healthcare, YES wastewater coverage
    return [seg0_prop, seg1_prop, seg2_prop, seg3_prop]


def GetSegSpreadProbList(segment, cityDict):
    """Returns a list of segment infection-spread probabilities for a given city dictionary"""
    segprop_vec = GetSegPropList(cityDict)
    currSegProb = segprop_vec[segment] + cityDict['withinSegIntensity'] * (1 - segprop_vec[segment])
    othersegs = segprop_vec.copy()
    othersegs.pop(segment)
    retList = [float((1 - currSegProb) * (x / (np.sum(othersegs)))) for x in othersegs]
    retList.insert(segment, currSegProb)
    return retList


def GetSampleSiteCatchments(cityDict, useRandSeed=False, rseed=10):
    """Returns list of site catchments under the given cityDict"""
    if useRandSeed == True:  # If we need to set the random seed
        random.seed = rseed
        np.random.seed = rseed + 1
    targetPop = int(cityDict['cityPop'] * cityDict['prop_WES'])  # Catchments must add up to this target level
    retList = []
    if cityDict['useParetodist'] == False:
        # Sample from catchment list until sum exceeds target coverage level, then subtract from last added value
        catchlist = cityDict['WESsitePops']
        random.shuffle(catchlist)
        while np.sum(retList) < targetPop:
            retList.append(catchlist.pop())
    else:
        # Sample from Pareto distribution
        b, loc, scale = cityDict['paretoParams']
        while np.sum(retList) < targetPop:
            retList.append(int(sps.pareto.rvs(b, loc, scale, size=1)[0]))
    # Subtract from last-added site to reach target population
    diff = np.sum(retList) - targetPop
    if retList[-1] - diff >= minCatchment:  # Need to maintain our minimum catchment size
        retList[-1] = int(retList[-1] - diff)
    else:
        _ = retList.pop()  # Just remove this element
    return retList


def concentratProbExp(C, pathDict):
    """
    Exponential detection probability function.
    a and b are pathogen-specific constants, while C is the concentration, usually in copies/mL
    """
    return 1/(1+np.exp(-1*(pathDict['labTestParams'][0] + pathDict['labTestParams'][1]*np.log10(C))))


def concentratProbLin(C, pathDict):
    """
    Linear detection probability function.
    C is the concentration, usually in copies/mL
    pathDict['labTestParams'] should be [LOD, MaxDetectLevel, LODprob]
    """
    if C >= pathDict['labTestParams'][1]:  # C exceeds maximal level
        retVal = 1
    elif C < pathDict['labTestParams'][0]:  # C is below LOD
        retVal = 0
    else:
        retVal = pathDict['labTestParams'][2] + (1 - pathDict['labTestParams'][2]) * (C - pathDict['labTestParams'][0]) / (pathDict['labTestParams'][1] - pathDict['labTestParams'][0])
    return retVal


def printHists(simDetect_WES, simDetect_clin, infectedPats_WES, infectedPats_clin,
               infectedPatGen_WES, infectedPatGen_clin, simDict, qToKeep=0.95):
    # qToKeep: quantile for display on charts
    ##########
    # Print distributions of detection times
    ##########
    # Grab sub-M values into temp arrays
    tempWES = [x for x in simDetect_WES if x < simDict['MdetectTime']]
    tempclin = [x for x in simDetect_clin if x < simDict['MdetectTime']]
    numNoWES, numNoClin = len(simDetect_WES) - len(tempWES), len(simDetect_clin) - len(tempclin)
    distMax = max(max(tempWES), max(tempclin))
    binstouse = np.arange(distMax)
    alval = 0.6

    counts1, bins1, patches1 = plt.hist([tempWES, tempclin], bins=binstouse, density=True, alpha=alval,
                                        color=['blue','red'],
                                        label=['WES detection time', 'Clinical detection time'])
    # Add counts of non-detection
    topbarval = np.max(counts1)
    WESnoDetBar, WESnoDetBarht = bins1[-1] +10, (topbarval)*numNoWES/len(simDetect_WES)
    clinnoDetBar, clinnoDetBarht = bins1[-1] +12, (topbarval)*numNoClin/len(simDetect_clin)
    plt.bar(
        x=WESnoDetBar, height=WESnoDetBarht, width=bins1[2] - bins1[0], align='edge',
        color='darkgray', edgecolor='black', label='No WES detection')
    plt.bar(
        x=clinnoDetBar, height=clinnoDetBarht, width=bins1[2] - bins1[0], align='edge',
        color='lightgray', edgecolor='black', label='No clinical detection')
    text_x, text_y = WESnoDetBar + bins1[1] - bins1[0], WESnoDetBarht + (np.max(counts1) * 0.02)
    plt.text(x=text_x, y=text_y, s=f"{numNoWES/len(simDetect_WES):.1%}",
        ha='center',  va='bottom', fontsize=10,fontweight='bold')
    text_x, text_y = clinnoDetBar + bins1[1] - bins1[0], clinnoDetBarht + (np.max(counts1) * 0.02)
    plt.text(x=text_x, y=text_y, s=f"{numNoClin / len(simDetect_clin):.1%}",
             ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.legend()
    # Add density lines
    kdeWES = gaussian_kde(tempWES)
    x_rangeWES = np.linspace(min(tempWES), max(tempWES), 1000)
    plt.plot(x_rangeWES, kdeWES(x_rangeWES), color='skyblue', linewidth=4, label="WES density")
    kdeclin = gaussian_kde(tempclin)
    x_rangeclin = np.linspace(min(tempclin), max(tempclin), 1000)
    plt.plot(x_rangeclin, kdeclin(x_rangeclin), color='pink', linewidth=4, label="Clin density")
    plt.xlabel('Time until outbreak detection (days)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    if not cityDict['cityName'] == '':
        plt.title('Detection times under WES and clinical surveillance\n' + cityDict['cityName'] + ' - '
                  + pathDict['pathName'], fontsize=14)
    else:
        plt.title('Detection times under WES and clinical surveillance\n'
                  + pathDict['pathName'], fontsize=14)
    plt.tight_layout()
    plt.show()

    ##########
    # Histogram of WES less clinical detection times
    ##########
    tempWESclindiff = [simDetect_clin[i] - simDetect_WES[i] for i in range(len(simDetect_clin))
                       if (simDetect_clin[i] < simDict['MdetectTime'] and simDetect_WES[i] < simDict['MdetectTime'])]
    numyesWESnoClin = len([i for i in range(len(simDetect_clin)) if (simDetect_clin[i] == simDict['MdetectTime']
                                                                     and simDetect_WES[i] < simDict['MdetectTime'])])
    numnoWESyesClin = len([i for i in range(len(simDetect_clin)) if (simDetect_clin[i] < simDict['MdetectTime']
                                                                     and simDetect_WES[i] == simDict['MdetectTime'])])
    numnoWESnoClin = len([i for i in range(len(simDetect_clin)) if (simDetect_clin[i] == simDict['MdetectTime']
                                                                    and simDetect_WES[i] == simDict['MdetectTime'])])
    distMin, distMax = min(tempWESclindiff) - 1, max(tempWESclindiff)+1
    binstouse = np.arange(distMin, distMax)
    posDiff, negDiff = [x for x in tempWESclindiff if x > 0], [x for x in tempWESclindiff if x <= 0]
    counts2, bins2, patches2 = plt.hist([negDiff, posDiff], bins=binstouse, density=True, alpha=alval,
                                        color=['red', 'green'],
                                        label=['', ''])
    topbarval = np.max(counts2)
    yesWESnoClinBar, yesWESnoClinBarht = bins2[-1] + 10, (topbarval) * numyesWESnoClin / len(simDetect_WES)
    noWESyesClinBar, noWESyesClinBarht = bins2[-1] + 12, (topbarval) * numnoWESyesClin / len(simDetect_WES)
    noWESnoClinBar, noWESnoClinBarht = bins2[-1] + 14, (topbarval) * numnoWESnoClin / len(simDetect_WES)
    plt.bar(x=yesWESnoClinBar, height=yesWESnoClinBarht, width=bins2[2] - bins2[0], align='edge',
        color='darkgray', edgecolor='black', label='WES, no clinical detection')
    plt.bar(x=noWESyesClinBar, height=noWESyesClinBarht, width=bins1[2] - bins1[0], align='edge',
        color='lightgray', edgecolor='black', label='Clinical, no WES detection')
    plt.bar(x=noWESnoClinBar, height=noWESnoClinBarht, width=bins1[2] - bins1[0], align='edge',
            color='dimgray', edgecolor='black', label='No clinical or WES detection')
    text_x, text_y = yesWESnoClinBar + bins1[1] - bins1[0], yesWESnoClinBarht + (np.max(counts2) * 0.02)
    plt.text(x=text_x, y=text_y, s=f"{numyesWESnoClin / len(simDetect_WES):.1%}",
             ha='center', va='bottom', fontsize=10, fontweight='bold')
    text_x, text_y = noWESyesClinBar + bins1[1] - bins1[0], noWESyesClinBarht + (np.max(counts2) * 0.02)
    plt.text(x=text_x, y=text_y, s=f"{numnoWESyesClin / len(simDetect_WES):.1%}",
             ha='center', va='bottom', fontsize=10, fontweight='bold')
    text_x, text_y = noWESnoClinBar + bins1[1] - bins1[0], noWESnoClinBarht + (np.max(counts2) * 0.02)
    plt.text(x=text_x, y=text_y, s=f"{numnoWESnoClin / len(simDetect_WES):.1%}",
             ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.legend()
    # Add density lines
    kde = gaussian_kde(tempWESclindiff)
    x_range = np.linspace(min(tempWESclindiff), max(tempWESclindiff), 1000)
    plt.plot(x_range, kde(x_range), color='gray', linewidth=4, label="Difference density")
    plt.xlabel('Clinical less WES detection time (days)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    if not cityDict['cityName'] == '':
        plt.title('Difference in WES and clinical surveillance detection\n' + cityDict['cityName'] + ' - '
                  + pathDict['pathName'], fontsize=14)
    else:
        plt.title('Difference in WES and clinical surveillance detection\n'
                  + pathDict['pathName'], fontsize=14)
    plt.tight_layout()
    plt.show()

    ##########
    # Histogram of min(WES,clinical) vs clinical alone
    ##########
    # tempWES = [x for x in simDetect_WES if x < simDict['MdetectTime']],
    # tempclin = [x for x in simDetect_clin if x < simDict['MdetectTime']]
    simDetect_Min = [min(simDetect_WES[i], simDetect_clin[i]) for i in range(len(simDetect_WES))]
    tempMin = [x for x in simDetect_Min if x < simDict['MdetectTime']]
    numNoDet, numNoClin = len(simDetect_Min) - len(tempMin), len(simDetect_clin) - len(tempclin)
    distMax = max(max(tempMin), max(tempclin))
    binstouse = np.arange(distMax)
    alval = 0.6

    counts1, bins1, patches1 = plt.hist([tempMin, tempclin], bins=binstouse, density=True, alpha=alval,
                                        color=['blue', 'red'],
                                        label=['Minimum time for WES/clinical', 'Time for clinical only'])
    # Add counts of non-detection
    topbarval = np.max(counts1)
    WESnoDetBar, WESnoDetBarht = bins1[-1] + 10, (topbarval) * numNoDet / len(simDetect_Min)
    clinnoDetBar, clinnoDetBarht = bins1[-1] + 12, (topbarval) * numNoClin / len(simDetect_clin)
    plt.bar(
        x=WESnoDetBar, height=WESnoDetBarht, width=bins1[2] - bins1[0], align='edge',
        color='darkgray', edgecolor='black', label='No detection')
    plt.bar(
        x=clinnoDetBar, height=clinnoDetBarht, width=bins1[2] - bins1[0], align='edge',
        color='lightgray', edgecolor='black', label='No clinical detection')
    text_x, text_y = WESnoDetBar + bins1[1] - bins1[0], WESnoDetBarht + (np.max(counts1) * 0.02)
    plt.text(x=text_x, y=text_y, s=f"{numNoDet / len(simDetect_Min):.1%}",
             ha='center', va='bottom', fontsize=10, fontweight='bold')
    text_x, text_y = clinnoDetBar + bins1[1] - bins1[0], clinnoDetBarht + (np.max(counts1) * 0.02)
    plt.text(x=text_x, y=text_y, s=f"{numNoClin / len(simDetect_clin):.1%}",
             ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.legend()
    # Add density lines
    kdeWES = gaussian_kde(tempMin)
    x_rangeWES = np.linspace(min(tempMin), max(tempMin), 1000)
    plt.plot(x_rangeWES, kdeWES(x_rangeWES), color='skyblue', linewidth=4, label="min(WES,Clin) density")
    kdeclin = gaussian_kde(tempclin)
    x_rangeclin = np.linspace(min(tempclin), max(tempclin), 1000)
    plt.plot(x_rangeclin, kdeclin(x_rangeclin), color='pink', linewidth=4, label="Clin density")
    plt.xlabel('Time until outbreak detection (days)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    if not cityDict['cityName'] == '':
        plt.title('Detection times under WES/clinical vs. only clinical\n' + cityDict['cityName'] + ' - '
                  + pathDict['pathName'], fontsize=14)
    else:
        plt.title('Detection times under WES/clinical vs. only clinical\n'
                  + pathDict['pathName'], fontsize=14)
    plt.tight_layout()
    plt.show()

    ##########
    # Plot histograms of number infected before detection under each surveillance
    ##########
    temp_infectedPats_WES = [x for x in infectedPats_WES if x > 0 and x < simDict['MpatientCount']]
    temp_infectedPats_clin = [x for x in infectedPats_clin if x > 0 and x < simDict['MpatientCount']]
    distMax2 = min(max(max(temp_infectedPats_WES), max(temp_infectedPats_clin)), 2000)
    binstouse2 = np.arange(distMax2, step = max(1, int(distMax2/50)))
    counts2, bins2, patches2 = plt.hist([temp_infectedPats_WES, temp_infectedPats_clin], bins=binstouse2,
                                density=True, alpha=alval, color=['blue', 'red'], align='left',
                                label=['Infections before WES detection', 'Infections before clinical detection'])
    plt.legend()
    # Add density lines
    # max_x_range = max(np.quantile(temp_infectedPats_WES, qToKeep), np.quantile(temp_infectedPats_clin, qToKeep))
    # kdeWES = gaussian_kde(temp_infectedPats_WES)
    # x_rangeWES = np.linspace(1, np.quantile(temp_infectedPats_WES, qToKeep), 1000)
    # plt.plot(x_rangeWES, kdeWES(x_rangeWES), color='skyblue', linewidth=4, label="WES density")
    # kdeclin = gaussian_kde(temp_infectedPats_clin)
    # x_rangeclin = np.linspace(1, np.quantile(temp_infectedPats_clin, qToKeep), 1000)
    # plt.plot(x_rangeclin, kdeclin(x_rangeclin), color='pink', linewidth=4, label="Clin density")
    plt.xlabel('Infections before detection', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Total infections before WES and clinical detection\nHyderabad - Cholera',
              fontsize=14)
    if not cityDict['cityName'] == '':
        plt.title('Total infections before WES and clinical detection\n' + cityDict['cityName'] + ' - '
                  + pathDict['pathName'], fontsize=14)
    else:
        plt.title('Total infections before WES and clinical detection\n'
                  + pathDict['pathName'], fontsize=14)
    plt.xlim([-1, np.quantile(temp_infectedPats_WES, qToKeep)])
    plt.ylim([0, np.max(counts2) * 1.2])
    plt.tight_layout()
    plt.show()

    ##########
    # Plot histograms of generation detected under each surveillance
    ##########
    temp_infPatGen_WES = [x for x in infectedPatGen_WES if x > 0]
    temp_infPatGen_clin = [x for x in infectedPatGen_clin if x > 0]
    distMax3 = max(max(temp_infPatGen_WES), max(temp_infPatGen_clin))
    binstouse3 = np.arange(distMax3)
    counts3, bins3, patches3 = plt.hist([temp_infPatGen_WES, temp_infPatGen_clin], bins=binstouse3,
                                        density=True, alpha=alval, color=['blue', 'red'], align='left',
                                        label=['Branching generation for WES detection',
                                               'Branching generation for clinical detection'])
    plt.legend()
    # # Add density lines
    # qToKeep = 0.99
    # kdeWES = gaussian_kde(infectedPatGen_WES)
    # x_rangeWES = np.linspace(1, np.quantile(infectedPatGen_WES, qToKeep), len(binstouse3))
    # plt.plot(x_rangeWES, kdeWES(x_rangeWES), color='skyblue', linewidth=4, label="WES density")
    # kdeclin = gaussian_kde(infectedPatGen_clin)
    # x_rangeclin = np.linspace(1, np.quantile(infectedPatGen_clin, qToKeep), len(binstouse3))
    # plt.plot(x_rangeclin, kdeclin(x_rangeclin), color='pink', linewidth=4, label="Clin density")
    plt.xlabel('Branching generation detected', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    if not cityDict['cityName'] == '':
        plt.title('Branching generation under WES and clinical detection\n' + cityDict['cityName'] + ' - '
                  + pathDict['pathName'], fontsize=14)
    else:
        plt.title('Branching generation under WES and clinical detection\n'
                  + pathDict['pathName'], fontsize=14)
    plt.xlim([0, max(binstouse3)])
    plt.ylim([0, np.max(counts3)*1.2])
    plt.tight_layout()
    plt.show()

    return np.quantile(tempWESclindiff, 0.5)


# Define a class for all newly generated infected patients
class Patient:
    """Cholera"""
    def __init__(self, infectedTime, segment, pathDict, cityDict, simDict, parent='NA', verbose=False):
        self.segment = int(segment)  # Assigned segment
        self.parent = parent  # 'Index' or other patient object
        if self.parent == 'Index':
            self.gen = 1
        elif isinstance(self.parent.gen, int):
            self.gen = self.parent.gen + 1
        elif self.parent == 'NA':
            self.gen = 0
        if verbose:
            print('GetSegSpreadProbList ')
        self.segmentSpreadProbs = GetSegSpreadProbList(segment, cityDict)  # Probs of spreading to other segments
        self.infectedTime = infectedTime  # Time of initial infection
        if verbose:
            print('GetBeginShedTime')
        self.beginShedTime = GetBeginShedTime(infectedTime, pathDict)
        if verbose:
            print('GetShedLevelList')
        self.shedLevelList = GetShedLevelList(pathDict)
        if verbose:
            print('GetBeginSymptomTime')
        self.sym_b_time = GetBeginSymptomTime(infectedTime, pathDict)
        if segment in [2, 3]:  # Patient has healthcare coverage; find clinical diagnosis time
            clinPresVal = np.random.binomial(n=1, p=pathDict['clinPresProb'])
            if clinPresVal == 1:  # Patient shows up to clinic
                self.clinPresTime = GetClinPresTime(self.sym_b_time, pathDict)
                clinPresShedAmt = self.shedLevelList[self.clinPresTime - self.sym_b_time]  # Assume this concentration is in sample to be tested
                if verbose:
                    print('GetClinLabResult')
                diagnosisVal = GetClinLabResult(clinPresShedAmt, pathDict)
                if diagnosisVal == 1:  # Pathogen detected in clinic; add in lab turnaround time
                    self.clinDiagTime = int(self.clinPresTime + GetClinTAT(pathDict))
                else:   # Cholera NOT detected by lab at clinic
                    self.clinDiagTime = int(simDict['MdetectTime'])
            else:  # No presentation
                self.clinPresTime = int(simDict['MdetectTime'])
                self.clinDiagTime = int(simDict['MdetectTime'])
        else:   # No healthcare access
            self.clinPresTime = int(simDict['MdetectTime'])
            self.clinDiagTime = int(simDict['MdetectTime'])
        temp = [self.beginShedTime+len(self.shedLevelList), self.sym_b_time, self.clinPresTime, self.clinDiagTime]
        temp2 = [x for x in temp if x != simDict['MdetectTime']]
        self.simexittime = int(np.max(temp2))


def GetWESResult(patList, t, sitePop, pathDict, avgsitetraveltime=0.25):
    # Returns WES testing result on day t from set of patients shedding at SAME site on t
    # avgsitetraveltime is average patient distance from sampling site in WES flow time in days
    WESresult = False  # Initialize
    shedtotal = 0  # For summing up shedding level
    numPatsAtSite, patGensAtSite = 0, []  # For deriving the "average" branch generation of any detection
    for pat in patList:
        # Check if patient in WES zone sheds on this day
        if (pat.beginShedTime <= t) and (pat.beginShedTime + len(pat.shedLevelList) - 1 >= t) and \
                pat.segment in [1, 3]:
            shedtotal += (pat.shedLevelList[t - pat.beginShedTime])
            numPatsAtSite += 1
            patGensAtSite.append(pat.gen)
    flowtotal = 100*sitePop  # TODO: Biswajit, verify this aligns with Burnor et al. approach; if sitePop is large then CLT applies, which I'm using here
    # TODO: Add dilution flow somewhere?
    concentration_t = shedtotal / flowtotal
    # Next add in transport decay; for now assume that each patient is some average distance away from the sampling site
    # TODO: Can incorporate variance in the distance per patient from the sampling site later
    concentration_t_decay = float(concentration_t * np.exp(pathDict['k_decay'] * avgsitetraveltime))
    # Assume wastewater is well dispersed by the time it reaches the sampling location
    # Sample then has equivalent concentration as decayed concentration
    if concentration_t_decay > 0:
        labResult = GetClinLabResult(concentration_t_decay, pathDict)
    else:
        labResult = 0
    if labResult == 1:
        WESresult = True
        detectGen = float(np.average(patGensAtSite))
    else:
        detectGen = -1

    return WESresult, detectGen


def RunSim(simDict, cityDict, pathDict, verbose=True):
    # Storage of detection times across simulations
    simDetect_WES, simDetect_clin = [], []
    # Storage of infection generation detected and number of infections at detection
    infectedPats_WES, infectedPats_clin = [], []
    infectedPatGen_WES, infectedPatGen_clin = [], []

    for sim in range(simDict['N_SIM']):  # Main simulation loop
        if verbose:
            print('Starting sim ' + str(sim) + '...')
        R0curr = GetR0(pathDict)
        #   For cholera, considered the number of SYMPTOMATIC patients created
        k0curr = Getk0(pathDict)  # Dispersion parameter

        sitePopList = GetSampleSiteCatchments(cityDict)
        infectSitePop = int(np.random.choice(sitePopList, size=1, p=sitePopList / np.sum(sitePopList))[0])
        segprop_vec = GetSegPropList(cityDict)

        # Index patient; choose initial segment purely randomly
        patList = []
        patList.append(Patient(0, np.random.choice([0, 1, 2, 3], size=1, p=segprop_vec)[0], pathDict,
                       cityDict, simDict, parent='Index'))
        # Intialize list of clinical detection times
        clinDetectTimes = [int(patList[0].clinDiagTime)]

        # Initialize first day of WES testing POST-infection of index case
        WESTestTime = np.random.randint(0, cityDict['WESfreq'])

        # Infect other patients; first, how many, according to (R0curr, k0curr)
        nbinom_n, nbinom_p = k0curr, R0curr / (R0curr + (R0curr ** 2) / k0curr)  # python form
        numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
        numOthersInfect = numOthersInfect - sps.binom.rvs(n=numOthersInfect, p=pathDict['prop_vax'])  # screen out vaxed patients
        # Which segments are these patients a part of? Depends on segment spread
        newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=patList[0].segmentSpreadProbs)
        newInfectSegments = newInfectSegments.tolist()
        # Which times do these infections occur? Sample uniformly across shedding time
        temp = np.random.choice(np.arange(len(patList[0].shedLevelList)),
                                p=patList[0].shedLevelList / np.sum(patList[0].shedLevelList),
                                size=numOthersInfect)
        newInfectTimes = [int(patList[0].beginShedTime + x) for x in temp]

        for newpatind in range(numOthersInfect):
            # if verbose:
            #     print('Adding patient at infect time '+str(newInfectTimes[newpatind])+', segment '+
            #           str(newInfectSegments[newpatind]))
            patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind],
                                   pathDict, cityDict, simDict, parent=patList[0]))
            clinDetectTimes.append(int(patList[-1].clinDiagTime))

        patFinishedInfectingList = [patList[0]]  # List of patients whose secondary infections have been added to patList

        # We now step through each time step until one of two things happens:
        #   1) We have a clinical detection AND a WES detection, or
        #   2) The outbreak has died out on its own before any detection; big M is used for non-detection

        # Initialize a list of patients whose exit time has been exceeded; stop once the length of this list matches
        #   the number of patients we've generated
        patExitList = []
        WESDetect, clinDetect = False, False  # Booleans for tracking if we've detected in each surveillance system
        curr_t = 0  # initialize the start day of the outbreak
        # Continue until all patients have exited the simulation OR both detection times have been identified
        # OR until max time reached
        while (len(patList) > len(patExitList)) and (WESDetect is False or clinDetect is False) and \
                (curr_t < simDict['MdetectTime']) and (len(patList) < simDict['MpatientCount']):
            # if verbose:
            #     print('Day ' + str(curr_t) + ' starting...')
            # Scan if we've reached a sufficient number of clinical detection times
            if (sum(1 for x in clinDetectTimes if x <= curr_t) >= pathDict['numClinCasesForDetection']) and \
                    (clinDetect is False):
                simDetect_clin.append(curr_t)
                clinDetect = True
                infectedPats_clin.append(len(patList))
                infectedPatGen_clin.append(int(patList[clinDetectTimes.index(min(clinDetectTimes))].gen))  # Grab 1st instance
            # if verbose:
            #     print('Clinical detection scanned')
            # Do WES measurement if on a scheduled WES day
            if np.mod(curr_t, cityDict['WESfreq']) == WESTestTime and (WESDetect is False):
                WESresult, patGen = GetWESResult(patList, curr_t, infectSitePop, pathDict)
                if WESresult is True:
                    WESTAT = GetWESTAT(cityDict)
                    simDetect_WES.append(curr_t + WESTAT)
                    WESDetect = True
                    infectedPats_WES.append(len(patList))
                    infectedPatGen_WES.append(patGen)
            # if verbose:
            #     print('WES detection scanned')
            # Add new infections if we've reached the beginning of any patient's shedding time
            for pat in patList:
                if (pat.beginShedTime == curr_t) and (pat not in patFinishedInfectingList):
                    # Infect other patients; first, how many, according to (R0curr, k0curr)
                    numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
                    # Which segments are these patients a part of? Depends on segment spread
                    newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat.segmentSpreadProbs)
                    newInfectSegments = newInfectSegments.tolist()
                    # Which times do these infections occur? Sample uniformly across shedding time
                    temp = np.random.choice(np.arange(len(pat.shedLevelList)),
                                            p=pat.shedLevelList / np.sum(pat.shedLevelList),
                                            size=numOthersInfect)
                    newInfectTimes = [int(pat.beginShedTime + x) for x in temp]
                    # Add new infections
                    for newpatind in range(numOthersInfect):
                        # if verbose:
                        #     print('Adding patient at infect time ' + str(newInfectTimes[newpatind]) + ', segment ' +
                        #           str(newInfectSegments[newpatind]))
                        patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                               cityDict, simDict, parent=pat))
                        clinDetectTimes.append(int(patList[-1].clinDiagTime))
                    # Add current patient to finished list
                    patFinishedInfectingList.append(pat)
            # if verbose:
            #     print('New infections added')
            # Add patients to exit list if simexittime exceeded
            for pat in patList:
                if (pat not in patExitList) and (pat.simexittime < curr_t):
                    patExitList.append(pat)
                    # Put default detection times if all patients have exited
                    if len(patList) == len(patExitList):
                        if WESDetect is False:
                            simDetect_WES.append(simDict['MdetectTime'])
                            infectedPats_WES.append(simDict['MpatientCount'])
                            infectedPatGen_WES.append(-1)
                        if clinDetect is False:
                            simDetect_clin.append(simDict['MdetectTime'])
                            infectedPats_clin.append(simDict['MpatientCount'])
                            infectedPatGen_clin.append(-1)

            # Increment time step
            curr_t += 1
            if curr_t == simDict['MdetectTime']:  # Put default values for detection times
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'])
                    infectedPats_WES.append(simDict['MpatientCount'])
                    infectedPatGen_WES.append(-1)
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'])
                    infectedPats_clin.append(simDict['MpatientCount'])
                    infectedPatGen_clin.append(-1)
            if len(patList) >= simDict['MpatientCount']:  # Put default value for detection time
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'] * 2)
                    infectedPats_WES.append(simDict['MpatientCount'])
                    infectedPatGen_WES.append(-1)
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'] * 2)
                    infectedPats_clin.append(simDict['MpatientCount'])
                    infectedPatGen_clin.append(-1)

    return simDetect_WES, simDetect_clin, infectedPats_WES, infectedPats_clin, infectedPatGen_WES, infectedPatGen_clin


simDetect_WES, simDetect_clin, infectedPats_WES, infectedPats_clin, infectedPatGen_WES, infectedPatGen_clin = \
    RunSim(simDict, cityDict, pathDict, verbose=True)


medianDiff = printHists(simDetect_WES, simDetect_clin, infectedPats_WES, infectedPats_clin,
                        infectedPatGen_WES, infectedPatGen_clin, simDict, qToKeep=0.95)


###################
# Plot of median detection times vs beta intensity
###################
np.random.seed(433)
random.seed = 434
beta_segmentVec = np.arange(0.0, 0.8, 0.05)
betaMedianList_WES, betaMedianList_clin = [], []
betaMedianList_WES_lo, betaMedianList_clin_lo = [], []
betaMedianList_WES_hi, betaMedianList_clin_hi = [], []
simDict['N_SIM'] = 400  # Less, for time reasons

for betaSeg in beta_segmentVec:
    print('Segment intensity: ' + str(betaSeg))
    cityDict['withinSegIntensity'] = betaSeg

    # Storage of detection times across simulations
    simDetect_WES, simDetect_clin = [], []

    # For printing output
    verbose = False

    for sim in range(simDict['N_SIM']):  # Main simulation loop
        if verbose:
            print('Starting sim '+str(sim)+'...')
        R_0 = np.random.uniform(1.7, 2.6)  # NON-integer mean reproduction number; unknown range;
        #   For cholera, considered the number of SYMPTOMATIC patients created
        k_0 = 4.5  # Dispersion parameter

        sitePopList = GetSampleSiteCatchments(cityDict)
        infectSitePop = int(np.random.choice(sitePopList, size=1, p=sitePopList/np.sum(sitePopList))[0])

        # For python functions
        nbinom_n, nbinom_p = k_0, R_0 / (R_0 + (R_0**2)/k_0)

        segprop_vec = GetSegPropList(cityDict)
        # Index patient; choose initial segment purely randomly
        pat0 = Patient(0, np.random.choice([0, 1, 2, 3], size=1, p=segprop_vec)[0], pathDict,
                       cityDict, simDict, parent='Index')
        patList = [pat0]

        # Intialize list of clinical detection times
        clinDetectTimes = [int(pat0.clinDiagTime)]

        # Initialize first day of WES testing POST-infection of index case
        WESTestTime = np.random.randint(0, cityDict['WESfreq'])

        # Infect other patients; first, how many, according to (R_0, k_0)
        numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
        # Which segments are these patients a part of? Depends on segment spread
        newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat0.segmentSpreadProbs)
        newInfectSegments = newInfectSegments.tolist()
        # Which times do these infections occur? Sample uniformly across shedding time
        temp = np.random.choice(np.arange(len(pat0.shedLevelList)),
                                          p = pat0.shedLevelList/np.sum(pat0.shedLevelList),
                                          size = numOthersInfect)
        newInfectTimes = [int(pat0.beginShedTime + x) for x in temp]

        for newpatind in range(numOthersInfect):
            if verbose:
                print('Adding patient at infect time '+str(newInfectTimes[newpatind])+', segment '+
                      str(newInfectSegments[newpatind]))
            patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                   cityDict, simDict, parent=pat0))
            clinDetectTimes.append(int(patList[-1].clinDiagTime))

        patFinishedInfectingList = [pat0]   # List of patients whose secondary infections have been added to patList

        # We now step through each time step until one of two things happens:
        #   1) We have a clinical detection AND a WES detection, or
        #   2) The outbreak has died out on its own before any detection; big M is used for non-detection

        # Initialize a list of patients whose exit time has been exceeded; stop once the length of this list matches
        #   the number of patients we've generated
        patExitList = []
        WESDetect, clinDetect = False, False  # Booleans for tracking if we've detected in each surveillance system
        curr_t = 0  # initialize the start day of the outbreak
        # Continue until all patients have exited the simulation OR both detection times have been identified
        # OR until max time reached
        while (len(patList) > len(patExitList)) and (WESDetect is False or clinDetect is False) and \
                (curr_t < simDict['MdetectTime']) and (len(patList) < simDict['MpatientCount']):
            if len(patList) > 1000:
                break
            if verbose:
                print('Day ' + str(curr_t) + ' starting...')
            # Scan if we've reached a clinical detection time
            if (min(clinDetectTimes) == curr_t) and (clinDetect is False):
                simDetect_clin.append(curr_t)
                clinDetect = True
            if verbose:
                print('Clinical detection scanned')
            # Do WES measurement if on a scheduled WES day
            if np.mod(curr_t, cityDict['WESfreq']) == WESTestTime and (WESDetect is False):
                WESresult, patGen = GetWESResult(patList, curr_t, infectSitePop, pathDict)
                if WESresult is True:
                    WESTAT = np.random.choice([1, 2, 3], size=1, p=[0.35, 0.50, 0.15])[0]  # TODO: TRY DIFF DIST
                    simDetect_WES.append(curr_t + WESTAT)
                    WESDetect = True
            if verbose:
                print('WES detection scanned')
            # Add new infections if we've reached the beginning of any patient's shedding time
            for pat in patList:
                if (pat.beginShedTime == curr_t) and (pat not in patFinishedInfectingList):
                    # Infect other patients; first, how many, according to (R_0, k_0)
                    numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
                    # Which segments are these patients a part of? Depends on segment spread
                    newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat.segmentSpreadProbs)
                    newInfectSegments = newInfectSegments.tolist()
                    # Which times do these infections occur? Sample uniformly across shedding time
                    temp = np.random.choice(np.arange(len(pat.shedLevelList)),
                                            p=pat.shedLevelList / np.sum(pat.shedLevelList),
                                            size=numOthersInfect)
                    newInfectTimes = [int(pat.beginShedTime + x) for x in temp]
                    # Add new infections
                    for newpatind in range(numOthersInfect):
                        if verbose:
                            print('Adding patient at infect time ' + str(newInfectTimes[newpatind]) + ', segment ' +
                                  str(newInfectSegments[newpatind]))
                        patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                               cityDict, simDict, parent=pat))
                        clinDetectTimes.append(int(patList[-1].clinDiagTime))
                    # Add current patient to finished list
                    patFinishedInfectingList.append(pat)
            if verbose:
                print('New infections added')
            # Add patients to exit list if simexittime exceeded
            for pat in patList:
                if (pat not in patExitList) and (pat.simexittime < curr_t):
                    patExitList.append(pat)
                    # Put default detection times if all patients have exited
                    if len(patList) == len(patExitList):
                        if WESDetect is False:
                            simDetect_WES.append(simDict['MdetectTime'])
                        if clinDetect is False:
                            simDetect_clin.append(simDict['MdetectTime'])
            if verbose:
                print('Exit patients compiled')
            # Increment time step
            curr_t += 1
            if curr_t == simDict['MdetectTime']:  # Put default values for detection times
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'])
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'])
            if len(patList) >= simDict['MpatientCount']:  # Put default value for detection time
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'] * 2)
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'] * 2)
    # Do median analysis on non-default values
    statsList_WES = [x for x in simDetect_WES if x < simDict['MdetectTime']]
    statsList_clin = [x for x in simDetect_clin if x < simDict['MdetectTime']]
    betaMedianList_WES.append(np.quantile(statsList_WES, 0.5))
    betaMedianList_clin.append(np.quantile(statsList_clin, 0.5))
    res_WES = sps.bootstrap((statsList_WES,), np.median, confidence_level=0.95,
                          method='percentile', n_resamples=2000)
    res_clin = sps.bootstrap((statsList_clin,), np.median, confidence_level=0.95,
                              method='percentile', n_resamples=2000)

    lower_ci_WES, upper_ci_WES = res_WES.confidence_interval.low, res_WES.confidence_interval.high
    lower_ci_clin, upper_ci_clin = res_clin.confidence_interval.low, res_clin.confidence_interval.high
    betaMedianList_WES_lo.append(lower_ci_WES)
    betaMedianList_clin_lo.append(lower_ci_clin)
    betaMedianList_WES_hi.append(upper_ci_WES)
    betaMedianList_clin_hi.append(upper_ci_clin)

# Plot
# plt.plot(beta_segmentVec, betaMedianList_WES, color='blue', linewidth=3)
# plt.plot(beta_segmentVec, betaMedianList_clin, color='red', linewidth=3)
lo_err_WES = [betaMedianList_WES[i] - betaMedianList_WES_lo[i] for i in range(len(betaMedianList_WES))]
hi_err_WES = [betaMedianList_WES_hi[i] - betaMedianList_WES[i] for i in range(len(betaMedianList_WES))]
lo_err_clin = [betaMedianList_clin[i] - betaMedianList_clin_lo[i] for i in range(len(betaMedianList_clin))]
hi_err_clin = [betaMedianList_clin_hi[i] - betaMedianList_clin[i] for i in range(len(betaMedianList_clin))]
asym_err_WES, asym_err_clin = [lo_err_WES, hi_err_WES], [lo_err_clin, hi_err_clin]
# mid_WES = [(betaMedianList_WES_hi[i]+betaMedianList_WES_lo[i])/2 for i in range(len(hi_err_WES))]
# mid_clin = [(betaMedianList_clin_hi[i]+betaMedianList_clin_lo[i])/2 for i in range(len(hi_err_clin))]
plt.errorbar(x=beta_segmentVec, y=betaMedianList_WES, yerr=asym_err_WES, fmt='o',
             color='darkblue', ecolor='cornflowerblue', elinewidth=2, capsize=8,
             capthick=2)
plt.errorbar(x=beta_segmentVec, y=betaMedianList_clin, yerr=asym_err_clin, fmt='o',
             color='darkred', ecolor='tomato', elinewidth=2, capsize=8,
             capthick=2)
plt.xlabel(r'Segment-infection intensity, $\beta$', fontsize=12)
plt.ylabel('Median detection time', fontsize=12)
plt.title(r'Median detection time vs. $\beta$'+'\nHyderabad - Cholera',
          fontsize=14)
plt.ylim([0, 1.1*np.max((betaMedianList_WES_hi, betaMedianList_clin_hi))])
plt.tight_layout()
plt.show()

###################
# Plot of median detection times vs unknown pop segment xi
###################
np.random.seed(41)
random.seed = 42

xiVec = np.arange(0.0, 1-cityDict['prop_WES'], 0.01)
xiMedianList_WES, xiMedianList_clin = [], []
xiMedianList_WES_lo, xiMedianList_clin_lo = [], []
xiMedianList_WES_hi, xiMedianList_clin_hi = [], []
simDict['N_SIM'] = 200
cityDict['withinSegIntensity'] = 0.2  # Revert

for currxi in xiVec:
    print('No WES-Yes HC segment proportion: ' + str(currxi))
    # Update segment proportions
    cityDict['prop_HCnoWES'] = currxi
    segprop_vec = GetSegPropList(cityDict)

    # Storage of detection times across simulations
    simDetect_WES, simDetect_clin = [], []

    # For printing output
    verbose = False

    for sim in range(simDict['N_SIM']):  # Main simulation loop
        if verbose:
            print('Starting sim '+str(sim)+'...')
        R_0 = np.random.uniform(1.7, 2.6)  # NON-integer mean reproduction number; unknown range;
        #   For cholera, considered the number of SYMPTOMATIC patients created
        k_0 = 4.5  # Dispersion parameter

        sitePopList = GetSampleSiteCatchments(cityDict)
        infectSitePop = int(np.random.choice(sitePopList, size=1, p=sitePopList/np.sum(sitePopList))[0])

        # For python functions
        nbinom_n, nbinom_p = k_0, R_0 / (R_0 + (R_0**2)/k_0)

        # Index patient; choose initial segment purely randomly
        pat0 = Patient(0, np.random.choice([0, 1, 2, 3], size=1, p=segprop_vec)[0], pathDict,
                       cityDict, simDict, parent='Index')
        patList = [pat0]

        # Intialize list of clinical detection times
        clinDetectTimes = [int(pat0.clinDiagTime)]

        # Initialize first day of WES testing POST-infection of index case
        WESTestTime = np.random.randint(0, cityDict['WESfreq'])

        # Infect other patients; first, how many, according to (R_0, k_0)
        numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
        # Which segments are these patients a part of? Depends on segment spread
        newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat0.segmentSpreadProbs)
        newInfectSegments = newInfectSegments.tolist()
        # Which times do these infections occur? Sample uniformly across shedding time
        temp = np.random.choice(np.arange(len(pat0.shedLevelList)),
                                          p = pat0.shedLevelList/np.sum(pat0.shedLevelList),
                                          size = numOthersInfect)
        newInfectTimes = [int(pat0.beginShedTime + x) for x in temp]

        for newpatind in range(numOthersInfect):
            if verbose:
                print('Adding patient at infect time '+str(newInfectTimes[newpatind])+', segment '+
                      str(newInfectSegments[newpatind]))
            patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                   cityDict, simDict, parent=pat0))
            clinDetectTimes.append(int(patList[-1].clinDiagTime))

        patFinishedInfectingList = [pat0]   # List of patients whose secondary infections have been added to patList

        # We now step through each time step until one of two things happens:
        #   1) We have a clinical detection AND a WES detection, or
        #   2) The outbreak has died out on its own before any detection; big M is used for non-detection

        # Initialize a list of patients whose exit time has been exceeded; stop once the length of this list matches
        #   the number of patients we've generated
        patExitList = []
        WESDetect, clinDetect = False, False  # Booleans for tracking if we've detected in each surveillance system
        curr_t = 0  # initialize the start day of the outbreak
        # Continue until all patients have exited the simulation OR both detection times have been identified
        # OR until max time reached
        while (len(patList) > len(patExitList)) and (WESDetect is False or clinDetect is False) and \
                (curr_t < simDict['MdetectTime']) and (len(patList) < simDict['MpatientCount']):
            if verbose:
                print('Day ' + str(curr_t) + ' starting...')
            # Scan if we've reached a clinical detection time
            if (min(clinDetectTimes) == curr_t) and (clinDetect is False):
                simDetect_clin.append(curr_t)
                clinDetect = True
            if verbose:
                print('Clinical detection scanned')
            # Do WES measurement if on a scheduled WES day
            if np.mod(curr_t, cityDict['WESfreq']) == WESTestTime and (WESDetect is False):
                WESresult, patGen = GetWESResult(patList, curr_t, infectSitePop, pathDict)
                if WESresult is True:
                    WESTAT = np.random.choice([1, 2, 3], size=1, p=[0.35, 0.50, 0.15])[0]  # TODO: TRY DIFF DIST
                    simDetect_WES.append(curr_t + WESTAT)
                    WESDetect = True
            if verbose:
                print('WES detection scanned')
            # Add new infections if we've reached the beginning of any patient's shedding time
            for pat in patList:
                if (pat.beginShedTime == curr_t) and (pat not in patFinishedInfectingList):
                    # Infect other patients; first, how many, according to (R_0, k_0)
                    numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
                    # Which segments are these patients a part of? Depends on segment spread
                    newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat.segmentSpreadProbs)
                    newInfectSegments = newInfectSegments.tolist()
                    # Which times do these infections occur? Sample uniformly across shedding time
                    temp = np.random.choice(np.arange(len(pat.shedLevelList)),
                                            p=pat.shedLevelList / np.sum(pat.shedLevelList),
                                            size=numOthersInfect)
                    newInfectTimes = [int(pat.beginShedTime + x) for x in temp]
                    # Add new infections
                    for newpatind in range(numOthersInfect):
                        if verbose:
                            print('Adding patient at infect time ' + str(newInfectTimes[newpatind]) + ', segment ' +
                                  str(newInfectSegments[newpatind]))
                        patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                               cityDict, simDict, parent=pat))
                        clinDetectTimes.append(int(patList[-1].clinDiagTime))
                    # Add current patient to finished list
                    patFinishedInfectingList.append(pat)
            if verbose:
                print('New infections added')
            # Add patients to exit list if simexittime exceeded
            for pat in patList:
                if (pat not in patExitList) and (pat.simexittime < curr_t):
                    patExitList.append(pat)
                    # Put default detection times if all patients have exited
                    if len(patList) == len(patExitList):
                        if WESDetect is False:
                            simDetect_WES.append(simDict['MdetectTime'])
                        if clinDetect is False:
                            simDetect_clin.append(simDict['MdetectTime'])
            if verbose:
                print('Exit patients compiled')
            # Increment time step
            curr_t += 1
            if curr_t == simDict['MdetectTime']:  # Put default values for detection times
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'])
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'])
            if len(patList) >= simDict['MpatientCount']:  # Put default value for detection time
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'] * 2)
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'] * 2)
    # Do median analysis on non-default values
    statsList_WES = [x for x in simDetect_WES if x < simDict['MdetectTime']]
    statsList_clin = [x for x in simDetect_clin if x < simDict['MdetectTime']]
    xiMedianList_WES.append(np.quantile(statsList_WES, 0.5))
    xiMedianList_clin.append(np.quantile(statsList_clin, 0.5))
    res_WES = sps.bootstrap((statsList_WES,), np.median, confidence_level=0.95,
                          method='percentile', n_resamples=2000)
    res_clin = sps.bootstrap((statsList_clin,), np.median, confidence_level=0.95,
                              method='percentile', n_resamples=2000)

    lower_ci_WES, upper_ci_WES = res_WES.confidence_interval.low, res_WES.confidence_interval.high
    lower_ci_clin, upper_ci_clin = res_clin.confidence_interval.low, res_clin.confidence_interval.high
    xiMedianList_WES_lo.append(lower_ci_WES)
    xiMedianList_clin_lo.append(lower_ci_clin)
    xiMedianList_WES_hi.append(upper_ci_WES)
    xiMedianList_clin_hi.append(upper_ci_clin)

# Plot
# plt.plot(beta_segmentVec, betaMedianList_WES, color='blue', linewidth=3)
# plt.plot(beta_segmentVec, betaMedianList_clin, color='red', linewidth=3)
lo_err_WES = [xiMedianList_WES[i] - xiMedianList_WES_lo[i] for i in range(len(xiMedianList_WES))]
hi_err_WES = [xiMedianList_WES_hi[i] - xiMedianList_WES[i] for i in range(len(xiMedianList_WES))]
lo_err_clin = [xiMedianList_clin[i] - xiMedianList_clin_lo[i] for i in range(len(xiMedianList_clin))]
hi_err_clin = [xiMedianList_clin_hi[i] - xiMedianList_clin[i] for i in range(len(xiMedianList_clin))]
asym_err_WES, asym_err_clin = [lo_err_WES, hi_err_WES], [lo_err_clin, hi_err_clin]
# mid_WES = [(betaMedianList_WES_hi[i]+betaMedianList_WES_lo[i])/2 for i in range(len(hi_err_WES))]
# mid_clin = [(betaMedianList_clin_hi[i]+betaMedianList_clin_lo[i])/2 for i in range(len(hi_err_clin))]
plt.errorbar(x=xiVec, y=xiMedianList_WES, yerr=asym_err_WES, fmt='o',
             color='darkblue', ecolor='cornflowerblue', elinewidth=2, capsize=8,
             capthick=2)
plt.errorbar(x=xiVec, y=xiMedianList_clin, yerr=asym_err_clin, fmt='o',
             color='darkred', ecolor='tomato', elinewidth=2, capsize=8,
             capthick=2)
plt.xlabel(r'Pop. proportion with HC but no WES access, $\xi$', fontsize=12)
plt.ylabel('Median detection time', fontsize=12)
plt.title(r'Median detection time vs. $\xi$'+'\nHyderabad - Cholera',
          fontsize=14)
plt.ylim([0, 1.1*np.max((xiMedianList_WES_hi, xiMedianList_clin_hi))])
plt.tight_layout()
plt.show()

cityDict['prop_HCnoWES'] = 0.0  # Revert
###################
# Plot of median WES detection times vs number of sites
###################
np.random.seed(88)
random.seed = 89

# Site population proportions affect the coverage as well

# Form lists of corresponding WES coverage values under different sets of sites, largest to smallest
# numSitesArr = np.arange(len(sitePopProps)).tolist()
# sitePopProps_sort = sitePopProps.tolist().copy()
# sitePopProps_sort.sort(reverse=True)
# sitePops_sort = np.round(np.array(sitePopList),decimals=0).tolist().copy()
# sitePops_sort = [int(x) for x in sitePops_sort]
# sitePops_sort.sort(reverse=True)
# # Use these for the ascending WES coverage values
# sitePropsCumulCov = [sum(sitePopProps_sort[:(i+1)])*cityDict['prop_WES'] for i in range(len(sitePopProps_sort))]
# # Generate list of lists of props
# sitePopPropLists = [[x for x in sitePopProps_sort[:(i+1)]] for i in range(len(sitePopProps_sort))]

WEScovProps = np.arange(0.04, 1.0, 0.04).tolist()

numSitesMedianList = []
numSitesMedianList_lo = []
numSitesMedianList_hi = []
simDict['N_SIM'] = 400

for currCov in WEScovProps:
    print('Evaluating using variable WES coverage, v: ' + str(currCov))
    # Update coverage
    cityDict['prop_WES'] = currCov
    # For this exercise, ASSUME non-/covered WES populations are equally likely to have HC
    segprop_vec = GetSegPropList(cityDict)

    # Storage of detection times across simulations
    simDetect_WES, simDetect_clin = [], []

    # For printing output
    verbose = False

    for sim in range(simDict['N_SIM']):  # Main simulation loop
        if verbose:
            print('Starting sim '+str(sim)+'...')
        R_0 = np.random.uniform(1.7, 2.6)  # NON-integer mean reproduction number; unknown range;
        #   For cholera, considered the number of SYMPTOMATIC patients created
        k_0 = 4.5  # Dispersion parameter

        sitePopList = GetSampleSiteCatchments(cityDict)
        infectSitePop = int(np.random.choice(sitePopList, size=1, p=sitePopList / np.sum(sitePopList))[0])

        # For python functions
        nbinom_n, nbinom_p = k_0, R_0 / (R_0 + (R_0**2)/k_0)

        # Index patient; choose initial segment purely randomly
        pat0 = Patient(0, np.random.choice([0, 1, 2, 3], size=1, p=segprop_vec)[0], pathDict,
                       cityDict, simDict, parent='Index')
        patList = [pat0]

        # Intialize list of clinical detection times
        clinDetectTimes = [int(pat0.clinDiagTime)]

        # Initialize first day of WES testing POST-infection of index case
        WESTestTime = np.random.randint(0, cityDict['WESfreq'])

        # Infect other patients; first, how many, according to (R_0, k_0)
        numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
        # Which segments are these patients a part of? Depends on segment spread
        newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat0.segmentSpreadProbs)
        newInfectSegments = newInfectSegments.tolist()
        # Which times do these infections occur? Sample uniformly across shedding time
        temp = np.random.choice(np.arange(len(pat0.shedLevelList)),
                                          p = pat0.shedLevelList/np.sum(pat0.shedLevelList),
                                          size = numOthersInfect)
        newInfectTimes = [int(pat0.beginShedTime + x) for x in temp]

        for newpatind in range(numOthersInfect):
            if verbose:
                print('Adding patient at infect time '+str(newInfectTimes[newpatind])+', segment '+
                      str(newInfectSegments[newpatind]))
            patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                   cityDict, simDict, parent=pat0))
            clinDetectTimes.append(int(patList[-1].clinDiagTime))

        patFinishedInfectingList = [pat0]   # List of patients whose secondary infections have been added to patList

        # We now step through each time step until one of two things happens:
        #   1) We have a clinical detection AND a WES detection, or
        #   2) The outbreak has died out on its own before any detection; big M is used for non-detection

        # Initialize a list of patients whose exit time has been exceeded; stop once the length of this list matches
        #   the number of patients we've generated
        patExitList = []
        WESDetect, clinDetect = False, False  # Booleans for tracking if we've detected in each surveillance system
        curr_t = 0  # initialize the start day of the outbreak
        # Continue until all patients have exited the simulation OR both detection times have been identified
        # OR until max time reached
        while (len(patList) > len(patExitList)) and (WESDetect is False or clinDetect is False) and \
                (curr_t < simDict['MdetectTime']) and (len(patList) < simDict['MpatientCount']):
            if verbose:
                print('Day ' + str(curr_t) + ' starting...')
            # Scan if we've reached a clinical detection time
            if (min(clinDetectTimes) == curr_t) and (clinDetect is False):
                simDetect_clin.append(curr_t)
                clinDetect = True
            if verbose:
                print('Clinical detection scanned')
            # Do WES measurement if on a scheduled WES day
            if np.mod(curr_t, cityDict['WESfreq']) == WESTestTime and (WESDetect is False):
                WESresult, patGen = GetWESResult(patList, curr_t, infectSitePop, pathDict)
                if WESresult is True:
                    WESTAT = np.random.choice([1, 2, 3], size=1, p=[0.35, 0.50, 0.15])[0]  # TODO: TRY DIFF DIST
                    simDetect_WES.append(curr_t + WESTAT)
                    WESDetect = True
            if verbose:
                print('WES detection scanned')
            # Add new infections if we've reached the beginning of any patient's shedding time
            for pat in patList:
                if (pat.beginShedTime == curr_t) and (pat not in patFinishedInfectingList):
                    # Infect other patients; first, how many, according to (R_0, k_0)
                    numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
                    # Which segments are these patients a part of? Depends on segment spread
                    newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat.segmentSpreadProbs)
                    newInfectSegments = newInfectSegments.tolist()
                    # Which times do these infections occur? Sample uniformly across shedding time
                    temp = np.random.choice(np.arange(len(pat.shedLevelList)),
                                            p=pat.shedLevelList / np.sum(pat.shedLevelList),
                                            size=numOthersInfect)
                    newInfectTimes = [int(pat.beginShedTime + x) for x in temp]
                    # Add new infections
                    for newpatind in range(numOthersInfect):
                        if verbose:
                            print('Adding patient at infect time ' + str(newInfectTimes[newpatind]) + ', segment ' +
                                  str(newInfectSegments[newpatind]))
                        patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                               cityDict, simDict, parent=pat))
                        clinDetectTimes.append(int(patList[-1].clinDiagTime))
                    # Add current patient to finished list
                    patFinishedInfectingList.append(pat)
            if verbose:
                print('New infections added')
            # Add patients to exit list if simexittime exceeded
            for pat in patList:
                if (pat not in patExitList) and (pat.simexittime < curr_t):
                    patExitList.append(pat)
                    # Put default detection times if all patients have exited
                    if len(patList) == len(patExitList):
                        if WESDetect is False:
                            simDetect_WES.append(simDict['MdetectTime'])
                        if clinDetect is False:
                            simDetect_clin.append(simDict['MdetectTime'])
            if verbose:
                print('Exit patients compiled')
            # Increment time step
            curr_t += 1
            if curr_t == simDict['MdetectTime']:  # Put default values for detection times
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'])
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'])
            if len(patList) >= simDict['MpatientCount']:  # Put default value for detection time
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'] * 2)
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'] * 2)
    # Do median analysis on non-default values
    statsList_WES = [x for x in simDetect_WES if x < simDict['MdetectTime']]
    statsList_clin = [x for x in simDetect_clin if x < simDict['MdetectTime']]
    numSitesMedianList.append(np.quantile(statsList_WES, 0.5))
    res_WES = sps.bootstrap((statsList_WES,), np.median, confidence_level=0.95,
                          method='percentile', n_resamples=2000)
    # Grab clinical detection time for illustration on plot
    res_clin = sps.bootstrap((statsList_clin,), np.median, confidence_level=0.95,
                              method='percentile', n_resamples=2000)
    lower_ci_clin, upper_ci_clin = res_clin.confidence_interval.low, res_clin.confidence_interval.high
    lower_ci_WES, upper_ci_WES = res_WES.confidence_interval.low, res_WES.confidence_interval.high
    numSitesMedianList_lo.append(lower_ci_WES)
    numSitesMedianList_hi.append(upper_ci_WES)

# Plot
lo_err_WES = [numSitesMedianList[i] - numSitesMedianList_lo[i] for i in range(len(numSitesMedianList))]
hi_err_WES = [numSitesMedianList_hi[i] - numSitesMedianList[i]  for i in range(len(numSitesMedianList))]
asym_err_WES = [lo_err_WES, hi_err_WES]
plt.errorbar(x=WEScovProps, y=numSitesMedianList, yerr=asym_err_WES, fmt='o',
             color='darkblue', ecolor='cornflowerblue', elinewidth=2, capsize=8,
             capthick=2, label='95% CI on median WES detection time')
plt.errorbar(x=0.2, y=-1.1, yerr=[[0.1],[0.1]], fmt='x', color='white',
             ecolor='tomato', elinewidth=2, capsize=8,
             capthick=2, label='95% CI on median clinical detection time')
plt.hlines(lower_ci_clin, xmin=WEScovProps[0], xmax=WEScovProps[-1],
           linestyles='dashed',color='tomato', alpha=0.5,)
plt.hlines(upper_ci_clin, xmin=WEScovProps[0], xmax=WEScovProps[-1],
           linestyles='dashed',color='tomato', alpha=0.5)
plt.xlabel(r'Pop. proportion covered under WES', fontsize=12)
plt.ylabel('Median detection time', fontsize=12)
plt.title(r'Median detection time vs. WES coverage'+'\nHyderabad - Cholera',
          fontsize=14)
plt.ylim([0, 1.1*np.max(numSitesMedianList_hi)])
plt.legend()
plt.tight_layout()
plt.show()

###################
# Plot of HC coverage-WES coverage curves
###################
# Assume WES coverage increases from 5% to 0.95, in intervals of 0.05
# Evaluate different healthcare coverage values (H): [0.1, 0.3, 0.5, 0.7, 0.9]

np.random.seed(82)

# Site population proportions affect the coverage as well
# Form lists of corresponding WES coverage values under different sets of sites, largest to smallest
WEScovProps = np.arange(0.05,1.0,0.05).tolist()
# numSitesArr = np.arange(tempCumulPopProps.shape[0]).tolist()
HCcovProps = np.arange(0.1,1.0,0.2).tolist()

# sitePopProps_sort = tempCumulPopProps.tolist().copy()
# sitePopProps_sort.sort(reverse=True)
# sitePops_sort = np.round(np.array(sitePopList),decimals=0).tolist().copy()
# sitePops_sort = [int(x) for x in sitePops_sort]
# sitePops_sort.sort(reverse=True)
# # Use these for the ascending WES coverage values
# sitePropsCumulCov = [sum(sitePopProps_sort[:(i+1)])*cityDict['prop_WES'] for i in range(len(sitePopProps_sort))]
# # Generate list of lists of props
# sitePopPropLists = [[x for x in sitePopProps_sort[:(i+1)]] for i in range(len(sitePopProps_sort))]

simDict['N_SIM'] = 200

numSitesMedianList_List, numSitesMedianList_lo_List, numSitesMedianList_hi_List = [], [], []
clinMeds_List = []

for currh in HCcovProps:
    print('Evaluating using HC coverage level: ' + str(currh))
    numSitesMedianList = []
    numSitesMedianList_lo = []
    numSitesMedianList_hi = []
    for currv in WEScovProps:
        print('Evaluating using WES coverage level: ' + str(currv))
        # For this exercise, ASSUME non-/covered WES populations are equally likely to have HC
        cityDict['prop_HC'] = currh
        cityDict['prop_WES'] = currv
        cityDict['prop_HCnoWES'] = (1-currv)*currh
        segprop_vec = GetSegPropList(cityDict)

        # Storage of detection times across simulations
        simDetect_WES, simDetect_clin = [], []

        # For printing output
        verbose = False

        for sim in range(simDict['N_SIM']):  # Main simulation loop
            if verbose:
                print('Starting sim '+str(sim)+'...')
            R_0 = np.random.uniform(1.7, 2.6)  # NON-integer mean reproduction number; unknown range;
            #   For cholera, considered the number of SYMPTOMATIC patients created
            k_0 = 4.5  # Dispersion parameter

            sitePopList = GetSampleSiteCatchments(cityDict)
            infectSitePop = int(np.random.choice(sitePopList, size=1, p=sitePopList / np.sum(sitePopList))[0])

            # For python functions
            nbinom_n, nbinom_p = k_0, R_0 / (R_0 + (R_0**2)/k_0)

            # Index patient; choose initial segment purely randomly
            pat0 = Patient(0, np.random.choice([0, 1, 2, 3], size=1, p=segprop_vec)[0], pathDict,
                           cityDict, simDict, parent='Index')
            patList = [pat0]

            # Intialize list of clinical detection times
            clinDetectTimes = [int(pat0.clinDiagTime)]

            # Initialize first day of WES testing POST-infection of index case
            WESTestTime = np.random.randint(0, cityDict['WESfreq'])

            # Infect other patients; first, how many, according to (R_0, k_0)
            numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
            # Which segments are these patients a part of? Depends on segment spread
            newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat0.segmentSpreadProbs)
            newInfectSegments = newInfectSegments.tolist()
            # Which times do these infections occur? Sample uniformly across shedding time
            temp = np.random.choice(np.arange(len(pat0.shedLevelList)),
                                              p = pat0.shedLevelList/np.sum(pat0.shedLevelList),
                                              size = numOthersInfect)
            newInfectTimes = [int(pat0.beginShedTime + x) for x in temp]

            for newpatind in range(numOthersInfect):
                if verbose:
                    print('Adding patient at infect time '+str(newInfectTimes[newpatind])+', segment '+
                          str(newInfectSegments[newpatind]))
                patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                       cityDict, simDict, parent=pat0))
                clinDetectTimes.append(int(patList[-1].clinDiagTime))

            patFinishedInfectingList = [pat0]   # List of patients whose secondary infections have been added to patList

            # We now step through each time step until one of two things happens:
            #   1) We have a clinical detection AND a WES detection, or
            #   2) The outbreak has died out on its own before any detection; big M is used for non-detection

            # Initialize a list of patients whose exit time has been exceeded; stop once the length of this list matches
            #   the number of patients we've generated
            patExitList = []
            WESDetect, clinDetect = False, False  # Booleans for tracking if we've detected in each surveillance system
            curr_t = 0  # initialize the start day of the outbreak
            # Continue until all patients have exited the simulation OR both detection times have been identified
            # OR until max time reached
            while (len(patList) > len(patExitList)) and (WESDetect is False or clinDetect is False) and \
                    (curr_t < simDict['MdetectTime']) and (len(patList) < simDict['MpatientCount']):
                if verbose:
                    print('Day ' + str(curr_t) + ' starting...')
                # Scan if we've reached a clinical detection time
                if (min(clinDetectTimes) == curr_t) and (clinDetect is False):
                    simDetect_clin.append(curr_t)
                    clinDetect = True
                if verbose:
                    print('Clinical detection scanned')
                # Do WES measurement if on a scheduled WES day
                if np.mod(curr_t, cityDict['WESfreq']) == WESTestTime and (WESDetect is False):
                    WESresult, patGen = GetWESResult(patList, curr_t, infectSitePop, pathDict)
                    if WESresult is True:
                        WESTAT = np.random.choice([1, 2, 3], size=1, p=[0.35, 0.50, 0.15])[0]  # TODO: TRY DIFF DIST
                        simDetect_WES.append(curr_t + WESTAT)
                        WESDetect = True
                if verbose:
                    print('WES detection scanned')
                # Add new infections if we've reached the beginning of any patient's shedding time
                for pat in patList:
                    if (pat.beginShedTime == curr_t) and (pat not in patFinishedInfectingList):
                        # Infect other patients; first, how many, according to (R_0, k_0)
                        numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
                        # Which segments are these patients a part of? Depends on segment spread
                        newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat.segmentSpreadProbs)
                        newInfectSegments = newInfectSegments.tolist()
                        # Which times do these infections occur? Sample uniformly across shedding time
                        temp = np.random.choice(np.arange(len(pat.shedLevelList)),
                                                p=pat.shedLevelList / np.sum(pat.shedLevelList),
                                                size=numOthersInfect)
                        newInfectTimes = [int(pat.beginShedTime + x) for x in temp]
                        # Add new infections
                        for newpatind in range(numOthersInfect):
                            if verbose:
                                print('Adding patient at infect time ' + str(newInfectTimes[newpatind]) + ', segment ' +
                                      str(newInfectSegments[newpatind]))
                            patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                                   cityDict, simDict, parent=pat))
                            clinDetectTimes.append(int(patList[-1].clinDiagTime))
                        # Add current patient to finished list
                        patFinishedInfectingList.append(pat)
                if verbose:
                    print('New infections added')
                # Add patients to exit list if simexittime exceeded
                for pat in patList:
                    if (pat not in patExitList) and (pat.simexittime < curr_t):
                        patExitList.append(pat)
                        # Put default detection times if all patients have exited
                        if len(patList) == len(patExitList):
                            if WESDetect is False:
                                simDetect_WES.append(simDict['MdetectTime'])
                            if clinDetect is False:
                                simDetect_clin.append(simDict['MdetectTime'])
                if verbose:
                    print('Exit patients compiled')
                # Increment time step
                curr_t += 1
                if curr_t == simDict['MdetectTime']:  # Put default values for detection times
                    if WESDetect is False:
                        simDetect_WES.append(simDict['MdetectTime'])
                    if clinDetect is False:
                        simDetect_clin.append(simDict['MdetectTime'])
                if len(patList) >= simDict['MpatientCount']:  # Put default value for detection time
                    if WESDetect is False:
                        simDetect_WES.append(simDict['MdetectTime']*2)
                    if clinDetect is False:
                        simDetect_clin.append(simDict['MdetectTime']*2)
        # Do median analysis on non-default values
        statsList_WES = [x for x in simDetect_WES if x < simDict['MdetectTime']]
        statsList_clin = [x for x in simDetect_clin if x < simDict['MdetectTime']]
        numSitesMedianList.append(np.quantile(statsList_WES, 0.5))
        res_WES = sps.bootstrap((statsList_WES,), np.median, confidence_level=0.95,
                              method='percentile', n_resamples=simDict['N_SIM'])
        # Grab clinical detection time for illustration on plot
        res_clin = sps.bootstrap((statsList_clin,), np.median, confidence_level=0.95,
                                  method='percentile', n_resamples=simDict['N_SIM'])
        lower_ci_clin, upper_ci_clin = res_clin.confidence_interval.low, res_clin.confidence_interval.high
        lower_ci_WES, upper_ci_WES = res_WES.confidence_interval.low, res_WES.confidence_interval.high
        numSitesMedianList_lo.append(lower_ci_WES)
        numSitesMedianList_hi.append(upper_ci_WES)
    numSitesMedianList_List.append(numSitesMedianList)
    numSitesMedianList_lo_List.append(numSitesMedianList_lo)
    numSitesMedianList_hi_List.append(numSitesMedianList_hi)
    clinMeds_List.append((lower_ci_clin, upper_ci_clin))

# Plot
for lst_ind, lst in enumerate(HCcovProps):
    currMedList = numSitesMedianList_List[lst_ind]
    currMedloList, currMedhiList = numSitesMedianList_lo_List[lst_ind], numSitesMedianList_hi_List[lst_ind]
    (curr_lo_ci_clin, curr_hi_ci_clin) = clinMeds_List[lst_ind]
    lo_err_WES = [currMedList[i] - currMedloList[i] for i in range(len(currMedList))]
    hi_err_WES = [currMedhiList[i] - currMedList[i] for i in range(len(currMedList))]
    asym_err_WES = [lo_err_WES, hi_err_WES]
    plt.errorbar(x=WEScovProps, y=currMedList, yerr=asym_err_WES, fmt='o',
                 color='darkblue', ecolor='cornflowerblue', elinewidth=2, capsize=8,
                 capthick=2, label='95% CI on median WES detection time')
    plt.errorbar(x=0.2, y=-1.1, yerr=[[0.1],[0.1]], fmt='x', color='white',
                 ecolor='tomato', elinewidth=2, capsize=8, capthick=2,
                 label='95% CI on median clinical detection time')  # Dummy for getting clinical median times in legend
    plt.hlines(curr_lo_ci_clin, xmin=WEScovProps[0], xmax=WEScovProps[-1],
               linestyles='dashed',color='tomato', alpha=0.2,)
    plt.hlines(curr_hi_ci_clin, xmin=WEScovProps[0], xmax=WEScovProps[-1],
               linestyles='dashed',color='tomato', alpha=0.2)
plt.xlabel(r'Pop. proportion covered under WES', fontsize=12)
plt.ylabel('Median detection time', fontsize=12)
plt.title(r'Median detection time vs. WES coverage'+'\nHyderabad - Cholera',
          fontsize=14)
plt.ylim([0, 1.1*np.max(numSitesMedianList)])
plt.legend()
plt.tight_layout()
plt.show()

cityDict['prop_WES'] = 0.9  # Revert
cityDict['prop_HCnoWES'] = 0.0  # Revert
cityDict['prop_HC'] = 0.53  # Revert
segprop_vec = GetSegPropList(cityDict)  # Revert
###################
# Plot of median WES detection times vs frequency
###################
np.random.seed(95)

# Place frequency list here
lambList = [2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28]

lambMedianList = []
lambMedianList_lo = []
lambMedianList_hi = []
simDict['N_SIM'] = 2500

for currlamb in lambList:
    print('Evaluating using WES testing period: every ' + str(currlamb) + str(' days'))

    # Storage of detection times across simulations
    simDetect_WES, simDetect_clin = [], []

    # For printing output
    verbose = False

    for sim in range(simDict['N_SIM']):  # Main simulation loop
        if verbose:
            print('Starting sim '+str(sim)+'...')
        R_0 = np.random.uniform(1.7, 2.6)  # NON-integer mean reproduction number; unknown range;
        #   For cholera, considered the number of SYMPTOMATIC patients created
        k_0 = 4.5  # Dispersion parameter

        sitePopList = GetSampleSiteCatchments(cityDict)
        infectSitePop = int(np.random.choice(sitePopList, size=1, p=sitePopList / np.sum(sitePopList))[0])

        # For python functions
        nbinom_n, nbinom_p = k_0, R_0 / (R_0 + (R_0**2)/k_0)

        # Index patient; choose initial segment purely randomly
        pat0 = Patient(0, np.random.choice([0, 1, 2, 3], size=1, p=segprop_vec)[0], pathDict,
                       cityDict, simDict, parent='Index')
        patList = [pat0]

        # Intialize list of clinical detection times
        clinDetectTimes = [int(pat0.clinDiagTime)]

        # Initialize first day of WES testing POST-infection of index case
        WESTestTime = np.random.randint(0, currlamb)

        # Infect other patients; first, how many, according to (R_0, k_0)
        numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
        # Which segments are these patients a part of? Depends on segment spread
        newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat0.segmentSpreadProbs)
        newInfectSegments = newInfectSegments.tolist()
        # Which times do these infections occur? Sample uniformly across shedding time
        temp = np.random.choice(np.arange(len(pat0.shedLevelList)),
                                          p = pat0.shedLevelList/np.sum(pat0.shedLevelList),
                                          size = numOthersInfect)
        newInfectTimes = [int(pat0.beginShedTime + x) for x in temp]

        for newpatind in range(numOthersInfect):
            if verbose:
                print('Adding patient at infect time '+str(newInfectTimes[newpatind])+', segment '+
                      str(newInfectSegments[newpatind]))
            patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                   cityDict, simDict, parent=pat0))
            clinDetectTimes.append(int(patList[-1].clinDiagTime))

        patFinishedInfectingList = [pat0]   # List of patients whose secondary infections have been added to patList

        # We now step through each time step until one of two things happens:
        #   1) We have a clinical detection AND a WES detection, or
        #   2) The outbreak has died out on its own before any detection; big M is used for non-detection

        # Initialize a list of patients whose exit time has been exceeded; stop once the length of this list matches
        #   the number of patients we've generated
        patExitList = []
        WESDetect, clinDetect = False, False  # Booleans for tracking if we've detected in each surveillance system
        curr_t = 0  # initialize the start day of the outbreak
        # Continue until all patients have exited the simulation OR both detection times have been identified
        # OR until max time reached
        while (len(patList) > len(patExitList)) and (WESDetect is False or clinDetect is False) and \
                (curr_t < simDict['MdetectTime']) and (len(patList) < simDict['MpatientCount']):
            if verbose:
                print('Day ' + str(curr_t) + ' starting...')
            # Scan if we've reached a clinical detection time
            if (min(clinDetectTimes) == curr_t) and (clinDetect is False):
                simDetect_clin.append(curr_t)
                clinDetect = True
            if verbose:
                print('Clinical detection scanned')
            # Do WES measurement if on a scheduled WES day
            if np.mod(curr_t, currlamb) == WESTestTime and (WESDetect is False):
                WESresult, patGen = GetWESResult(patList, curr_t, infectSitePop, pathDict)
                if WESresult is True:
                    WESTAT = np.random.choice([1, 2, 3], size=1, p=[0.35, 0.50, 0.15])[0]  # TODO: TRY DIFF DIST
                    simDetect_WES.append(curr_t + WESTAT)
                    WESDetect = True
            if verbose:
                print('WES detection scanned')
            # Add new infections if we've reached the beginning of any patient's shedding time
            for pat in patList:
                if (pat.beginShedTime == curr_t) and (pat not in patFinishedInfectingList):
                    # Infect other patients; first, how many, according to (R_0, k_0)
                    numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
                    # Which segments are these patients a part of? Depends on segment spread
                    newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat.segmentSpreadProbs)
                    newInfectSegments = newInfectSegments.tolist()
                    # Which times do these infections occur? Sample uniformly across shedding time
                    temp = np.random.choice(np.arange(len(pat.shedLevelList)),
                                            p=pat.shedLevelList / np.sum(pat.shedLevelList),
                                            size=numOthersInfect)
                    newInfectTimes = [int(pat.beginShedTime + x) for x in temp]
                    # Add new infections
                    for newpatind in range(numOthersInfect):
                        if verbose:
                            print('Adding patient at infect time ' + str(newInfectTimes[newpatind]) + ', segment ' +
                                  str(newInfectSegments[newpatind]))
                        patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                               cityDict, simDict, parent=pat))
                        clinDetectTimes.append(int(patList[-1].clinDiagTime))
                    # Add current patient to finished list
                    patFinishedInfectingList.append(pat)
            if verbose:
                print('New infections added')
            # Add patients to exit list if simexittime exceeded
            for pat in patList:
                if (pat not in patExitList) and (pat.simexittime < curr_t):
                    patExitList.append(pat)
                    # Put default detection times if all patients have exited
                    if len(patList) == len(patExitList):
                        if WESDetect is False:
                            simDetect_WES.append(simDict['MdetectTime'])
                        if clinDetect is False:
                            simDetect_clin.append(simDict['MdetectTime'])
            if verbose:
                print('Exit patients compiled')
            # Increment time step
            curr_t += 1
            if curr_t == simDict['MdetectTime']:  # Put default values for detection times
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'])
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'])
            if len(patList) >= simDict['MpatientCount']:  # Put default value for detection time
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'] * 2)
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'] * 2)
    # Do median analysis on non-default values
    statsList_WES = [x for x in simDetect_WES if x < simDict['MdetectTime']]
    statsList_clin = [x for x in simDetect_clin if x < simDict['MdetectTime']]
    lambMedianList.append(np.quantile(statsList_WES, 0.5))
    res_WES = sps.bootstrap((statsList_WES,), np.median, confidence_level=0.95,
                          method='percentile', n_resamples=2000)
    lower_ci_WES, upper_ci_WES = res_WES.confidence_interval.low, res_WES.confidence_interval.high
    lambMedianList_lo.append(lower_ci_WES)
    lambMedianList_hi.append(upper_ci_WES)
    # Grab clinical detection time for illustration on plot
    res_clin = sps.bootstrap((statsList_clin,), np.median, confidence_level=0.95,
                               method='percentile', n_resamples=2000)
    lower_ci_clin, upper_ci_clin = res_clin.confidence_interval.low, res_clin.confidence_interval.high

# Plot
# Use test days per year instead of frequency
x_lamb = [int(round(365/x)) for x in lambList]

lo_err_WES = [lambMedianList[i] - lambMedianList_lo[i] for i in range(len(lambMedianList))]
hi_err_WES = [lambMedianList_hi[i] - lambMedianList[i] for i in range(len(lambMedianList))]
asym_err_WES = [lo_err_WES, hi_err_WES]
plt.errorbar(x=x_lamb, y=lambMedianList, yerr=asym_err_WES, fmt='o',
             color='darkblue', ecolor='cornflowerblue', elinewidth=2, capsize=8,
             capthick=2, label='95% CI on median WES detection time')
plt.errorbar(x=0.2, y=-1.1, yerr=[[0.1],[0.1]], fmt='x', color='white',
             ecolor='tomato', elinewidth=2, capsize=8,
             capthick=2, label='95% CI on median clinical detection time')
plt.hlines(lower_ci_clin, xmin=0, xmax=x_lamb[0],
           linestyles='dashed',color='tomato', alpha=0.5,)
plt.hlines(upper_ci_clin, xmin=0, xmax=x_lamb[0],
           linestyles='dashed',color='tomato', alpha=0.5)
plt.xlabel(r'WES test days per year', fontsize=12)
plt.ylabel('Median detection time', fontsize=12)
plt.title(r'Median detection time vs. WES frequency'+'\nHyderabad - Cholera',
          fontsize=14)
plt.legend()
plt.ylim([0, 1.2*np.max(lambMedianList)])
plt.tight_layout()
plt.show()

###################
# Plot of median WES detection times vs average distance from collection point
###################
np.random.seed(98)

# Place average travel times list here
avgtraveltimeList = [0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 3.0]

travtimeMedianList = []
travtimeMedianList_lo = []
travtimeMedianList_hi = []
simDict['N_SIM'] = 2500

for curravgtravtime in avgtraveltimeList:
    print('Evaluating average wastewater travel time: ' + str(curravgtravtime) + str(' days'))

    # Storage of detection times across simulations
    simDetect_WES, simDetect_clin = [], []

    # For printing output
    verbose = False

    for sim in range(simDict['N_SIM']):  # Main simulation loop
        if verbose:
            print('Starting sim '+str(sim)+'...')
        R_0 = np.random.uniform(1.7, 2.6)  # NON-integer mean reproduction number; unknown range;
        #   For cholera, considered the number of SYMPTOMATIC patients created
        k_0 = 4.5  # Dispersion parameter

        sitePopList = GetSampleSiteCatchments(cityDict)
        infectSitePop = int(np.random.choice(sitePopList, size=1, p=sitePopList / np.sum(sitePopList))[0])

        # For python functions
        nbinom_n, nbinom_p = k_0, R_0 / (R_0 + (R_0**2)/k_0)

        # Index patient; choose initial segment purely randomly
        pat0 = Patient(0, np.random.choice([0, 1, 2, 3], size=1, p=segprop_vec)[0], pathDict,
                       cityDict, simDict, parent='Index')
        patList = [pat0]

        # Intialize list of clinical detection times
        clinDetectTimes = [int(pat0.clinDiagTime)]

        # Initialize first day of WES testing POST-infection of index case
        WESTestTime = np.random.randint(0, cityDict['WESfreq'])

        # Infect other patients; first, how many, according to (R_0, k_0)
        numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
        # Which segments are these patients a part of? Depends on segment spread
        newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat0.segmentSpreadProbs)
        newInfectSegments = newInfectSegments.tolist()
        # Which times do these infections occur? Sample uniformly across shedding time
        temp = np.random.choice(np.arange(len(pat0.shedLevelList)),
                                          p = pat0.shedLevelList/np.sum(pat0.shedLevelList),
                                          size = numOthersInfect)
        newInfectTimes = [int(pat0.beginShedTime + x) for x in temp]

        for newpatind in range(numOthersInfect):
            if verbose:
                print('Adding patient at infect time '+str(newInfectTimes[newpatind])+', segment '+
                      str(newInfectSegments[newpatind]))
            patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                   cityDict, simDict, parent=pat0))
            clinDetectTimes.append(int(patList[-1].clinDiagTime))

        patFinishedInfectingList = [pat0]   # List of patients whose secondary infections have been added to patList

        # We now step through each time step until one of two things happens:
        #   1) We have a clinical detection AND a WES detection, or
        #   2) The outbreak has died out on its own before any detection; big M is used for non-detection

        # Initialize a list of patients whose exit time has been exceeded; stop once the length of this list matches
        #   the number of patients we've generated
        patExitList = []
        WESDetect, clinDetect = False, False  # Booleans for tracking if we've detected in each surveillance system
        curr_t = 0  # initialize the start day of the outbreak
        # Continue until all patients have exited the simulation OR both detection times have been identified
        # OR until max time reached
        while (len(patList) > len(patExitList)) and (WESDetect is False or clinDetect is False) and \
                (curr_t < simDict['MdetectTime']) and (len(patList) < simDict['MpatientCount']):
            if verbose:
                print('Day ' + str(curr_t) + ' starting...')
            # Scan if we've reached a clinical detection time
            if (min(clinDetectTimes) == curr_t) and (clinDetect is False):
                simDetect_clin.append(curr_t)
                clinDetect = True
            if verbose:
                print('Clinical detection scanned')
            # Do WES measurement if on a scheduled WES day
            if np.mod(curr_t, cityDict['WESfreq']) == WESTestTime and (WESDetect is False):
                WESresult, patGen = GetWESResult(patList, curr_t, infectSitePop, pathDict,
                                                 avgsitetraveltime=curravgtravtime)
                if WESresult is True:
                    WESTAT = np.random.choice([1, 2, 3], size=1, p=[0.35, 0.50, 0.15])[0]  # TODO: TRY DIFF DIST
                    simDetect_WES.append(curr_t + WESTAT)
                    WESDetect = True
            if verbose:
                print('WES detection scanned')
            # Add new infections if we've reached the beginning of any patient's shedding time
            for pat in patList:
                if (pat.beginShedTime == curr_t) and (pat not in patFinishedInfectingList):
                    # Infect other patients; first, how many, according to (R_0, k_0)
                    numOthersInfect = sps.nbinom.rvs(nbinom_n, nbinom_p)
                    # Which segments are these patients a part of? Depends on segment spread
                    newInfectSegments = np.random.choice([0, 1, 2, 3], size=numOthersInfect, p=pat.segmentSpreadProbs)
                    newInfectSegments = newInfectSegments.tolist()
                    # Which times do these infections occur? Sample uniformly across shedding time
                    temp = np.random.choice(np.arange(len(pat.shedLevelList)),
                                            p=pat.shedLevelList / np.sum(pat.shedLevelList),
                                            size=numOthersInfect)
                    newInfectTimes = [int(pat.beginShedTime + x) for x in temp]
                    # Add new infections
                    for newpatind in range(numOthersInfect):
                        if verbose:
                            print('Adding patient at infect time ' + str(newInfectTimes[newpatind]) + ', segment ' +
                                  str(newInfectSegments[newpatind]))
                        patList.append(Patient(newInfectTimes[newpatind], newInfectSegments[newpatind], pathDict,
                                               cityDict, simDict, parent=pat))
                        clinDetectTimes.append(int(patList[-1].clinDiagTime))
                    # Add current patient to finished list
                    patFinishedInfectingList.append(pat)
            if verbose:
                print('New infections added')
            # Add patients to exit list if simexittime exceeded
            for pat in patList:
                if (pat not in patExitList) and (pat.simexittime < curr_t):
                    patExitList.append(pat)
                    # Put default detection times if all patients have exited
                    if len(patList) == len(patExitList):
                        if WESDetect is False:
                            simDetect_WES.append(simDict['MdetectTime'])
                        if clinDetect is False:
                            simDetect_clin.append(simDict['MdetectTime'])
            if verbose:
                print('Exit patients compiled')
            # Increment time step
            curr_t += 1
            if curr_t == simDict['MdetectTime']:  # Put default values for detection times
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'])
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'])
            if len(patList) >= simDict['MpatientCount']:  # Put default value for detection time
                if WESDetect is False:
                    simDetect_WES.append(simDict['MdetectTime'] * 2)
                if clinDetect is False:
                    simDetect_clin.append(simDict['MdetectTime'] * 2)
    # Do median analysis on non-default values
    statsList_WES = [x for x in simDetect_WES if x < simDict['MdetectTime']]
    statsList_clin = [x for x in simDetect_clin if x < simDict['MdetectTime']]
    travtimeMedianList.append(np.quantile(statsList_WES, 0.5))
    res_WES = sps.bootstrap((statsList_WES,), np.median, confidence_level=0.95,
                          method='percentile', n_resamples=2000)
    lower_ci_WES, upper_ci_WES = res_WES.confidence_interval.low, res_WES.confidence_interval.high
    travtimeMedianList_lo.append(lower_ci_WES)
    travtimeMedianList_hi.append(upper_ci_WES)
    # Grab clinical detection time for illustration on plot
    res_clin = sps.bootstrap((statsList_clin,), np.median, confidence_level=0.95,
                               method='percentile', n_resamples=2000)
    lower_ci_clin, upper_ci_clin = res_clin.confidence_interval.low, res_clin.confidence_interval.high

# Plot
lo_err_WES = [travtimeMedianList[i] - travtimeMedianList_lo[i] for i in range(len(travtimeMedianList))]
hi_err_WES = [travtimeMedianList_hi[i] - travtimeMedianList[i] for i in range(len(travtimeMedianList))]
asym_err_WES = [lo_err_WES, hi_err_WES]
plt.errorbar(x=avgtraveltimeList, y=travtimeMedianList, yerr=asym_err_WES, fmt='o',
             color='darkblue', ecolor='cornflowerblue', elinewidth=2, capsize=8,
             capthick=2, label='95% CI on median WES detection time')
plt.errorbar(x=0.2, y=-1.1, yerr=[[0.1],[0.1]], fmt='x', color='white',
             ecolor='tomato', elinewidth=2, capsize=8,
             capthick=2, label='95% CI on median clinical detection time')
plt.hlines(lower_ci_clin, xmin=0, xmax=avgtraveltimeList[-1],
           linestyles='dashed',color='tomato', alpha=0.5,)
plt.hlines(upper_ci_clin, xmin=0, xmax=avgtraveltimeList[-1],
           linestyles='dashed',color='tomato', alpha=0.5)
plt.xlabel(r'Average wastewater travel time at site', fontsize=12)
plt.ylabel('Median detection time', fontsize=12)
plt.title(r'Median detection time vs. average wastewater travel time'+'\nHyderabad - Cholera',
          fontsize=14)
plt.legend()
ylimmax = np.max((np.max(travtimeMedianList), upper_ci_clin))
plt.ylim([0, 1.2*ylimmax])
plt.tight_layout()
plt.show()
