import os
import numpy as np

from samseg import gems
from .utilities import requireNumpyArray


def getOptimizationOptions(atlasDir, userOptimizationOptions={}):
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
                'atlasFileName': os.path.join(atlasDir, 'atlas_level1.txt.gz'),
                'targetDownsampledVoxelSpacing': 2.0,
                'maximumNumberOfIterations': 100,
                'estimateBiasField': True
            }, {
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
        userList = userOptimizationOptionsCopy.pop(key)
        defaultList = optimizationOptions[key]
        for default, user in zip(defaultList, userList):
            default.update(user)
        del defaultList[len(userList):]
    optimizationOptions.update(userOptimizationOptionsCopy)

    return optimizationOptions


def writeImage(fileName, buffer, cropping, example):
    uncroppedBuffer = np.zeros(example.getImageBuffer().shape, dtype=np.float32, order='F')
    uncroppedBuffer[cropping] = buffer
    gems.KvlImage(requireNumpyArray(uncroppedBuffer)).write(fileName, example.transform_matrix)


def logTransform(imageBuffers, mask):
    logImageBuffers = imageBuffers.astype(float)
    # Voxels with zero values but inside the mask should not be skipped in the C++ code!
    logImageBuffers[logImageBuffers == 1] += 1e-5
    logImageBuffers[np.logical_not(mask), :] = 1
    return np.log(logImageBuffers)
