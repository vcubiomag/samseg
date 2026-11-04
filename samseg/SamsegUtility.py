import os
import numpy as np

from samseg import gems
from .utilities import requireNumpyArray


def getOptimizationOptions(atlasDir, userOptimizationOptions={}):

    # Create default optimization options as a dictionary
    optimizationOptions = {
        'maximumNumberOfDeformationIterations': 20,
        'absoluteCostPerVoxelDecreaseStopCriterion': 1e-4,
        'verbose': False,
        'maximalDeformationStopCriterion': 0.001,  # measured in pixels
        'lineSearchMaximalDeformationIntervalStopCriterion': 0.001,
        'maximalDeformationAppliedStopCriterion': 0.0,
        'BFGSMaximumMemoryLength': 12,
        'multiResolutionSpecification': [
            {
                # level 1
                'atlasFileName': os.path.join(atlasDir, 'atlas_level1.txt.gz'),
                'targetDownsampledVoxelSpacing': 2.0,
                'maximumNumberOfIterations': 100,
                'estimateBiasField': True
            }, {
                # level 2
                'atlasFileName': os.path.join(atlasDir, 'atlas_level2.txt.gz'),
                'targetDownsampledVoxelSpacing': 1.0,
                'maximumNumberOfIterations': 100,
                'estimateBiasField': True
            }
        ]
    }

    # Overwrite with any user specified options. The 'multiResolutionSpecification' key has as value a list
    # of dictionaries which we shouldn't just over-write, but rather update themselves, so this is special case
    userOptimizationOptionsCopy = userOptimizationOptions.copy()
    key = 'multiResolutionSpecification'
    if key in userOptimizationOptionsCopy:
        userList = userOptimizationOptionsCopy[key]
        defaultList = optimizationOptions[key]
        for levelNumber in range(len(defaultList)):
            if levelNumber < len(userList):
                defaultList[levelNumber].update(userList[levelNumber])
            else:
                del defaultList[levelNumber]
        del userOptimizationOptionsCopy[key]
    optimizationOptions.update(userOptimizationOptionsCopy)

    return optimizationOptions


def writeImage(fileName, buffer, cropping, example):

    # Write un-cropped image to file
    uncroppedBuffer = np.zeros(example.getImageBuffer().shape, dtype=np.float32, order='F')
    uncroppedBuffer[cropping] = buffer
    gems.KvlImage(requireNumpyArray(uncroppedBuffer)).write(fileName, example.transform_matrix)


def logTransform(imageBuffers, mask):

    logImageBuffers = imageBuffers.copy().astype( 'float' )
    logImageBuffers[ logImageBuffers == 1 ] += 1e-5 # Voxels with zero values but inside the mask 
                                                    # should not be skipped in the C++ code!
    logImageBuffers[np.logical_not(mask), :] = 1
    logImageBuffers = np.log(logImageBuffers)

    #
    return logImageBuffers
