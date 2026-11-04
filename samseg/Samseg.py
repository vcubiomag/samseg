import logging
import numpy as np

from samseg import gems
from .BiasField import BiasField
from .GMM import GMM
from .merge_alphas import kvlMergeAlphas, kvlGetMergingFractionsTable
from .utilities import Specification, requireNumpyArray


eps = np.finfo(float).eps


class Samseg:
    # Subclasses own initialization and preprocessing: they must set imageBuffers, mask, transform,
    # voxelSpacing, probabilisticAtlas, modelSpecifications and optimizationOptions.

    def fitModel(self):
        self.initializeBiasField()
        self.initializeGMM()
        self.estimateModelParameters()

    def getDownSampledModel(self, atlasFileName, downSamplingFactors):
        step = tuple(slice(None, None, int(factor)) for factor in downSamplingFactors)
        downSampledMask = self.mask[step]
        downSampledImageBuffers = np.asfortranarray(self.imageBuffers[step], dtype=float)

        # Compute the resulting transform, taking into account the downsampling
        downSamplingTransformMatrix = np.diag(np.append(1. / downSamplingFactors, 1.))
        downSampledTransform = gems.KvlTransform(requireNumpyArray(downSamplingTransformMatrix @ self.transform.as_numpy_array))

        downSampledMesh, downSampledInitialDeformationApplied = self.probabilisticAtlas.getMesh(
            atlasFileName,
            downSampledTransform,
            self.modelSpecifications.K,
            self.deformation,
            self.deformationAtlasFileName,
            returnInitialDeformationApplied=True)

        return downSampledImageBuffers, downSampledMask, downSampledMesh, downSampledInitialDeformationApplied, downSampledTransform

    def initializeBiasField(self):
        # Our bias model is a linear combination of a set of basis functions. We are using so-called "DCT-II" basis functions,
        # i.e., the lowest few frequency components of the Discrete Cosine Transform.
        self.biasField = BiasField(self.imageBuffers.shape[0:3],
                                   self.modelSpecifications.biasFieldSmoothingKernelSize / self.voxelSpacing)

    def initializeGMM(self):
        # The fact that we consider neuro-anatomical structures as mixtures of "super"-structures for the purpose of model
        # parameter estimation, but at the same time represent each of these super-structures with a mixture of Gaussians,
        # creates something of a messy situation when implementing this stuff. To avoid confusion, let's define a few
        # conventions that we'll closely follow in the code as follows:
        #
        #   - classNumber = 1 ... numberOfClasses  -> indexes a specific super-structure (there are numberOfClasses superstructures)
        #   - numberOfGaussiansPerClass            -> a numberOfClasses-dimensional vector that indicates the number of components
        #                                             in the Gaussian mixture model associated with each class
        #   - gaussianNumber = 1 .... numberOfGaussians  -> indexes a specific Gaussian distribution; there are
        #                                                   numberOfGaussians = sum( numberOfGaussiansPerClass ) of those in total
        #   - classFractions -> a numberOfClasses x numberOfStructures table indicating in each column the mixing weights of the
        #                       various classes in the corresponding structure
        numberOfGaussiansPerClass = [param.numberOfComponents for param in self.modelSpecifications.sharedGMMParameters]
        self.classFractions, _ = kvlGetMergingFractionsTable(self.modelSpecifications.names,
                                                             self.modelSpecifications.sharedGMMParameters)

        self.gmm = GMM(numberOfGaussiansPerClass, numberOfContrasts=self.imageBuffers.shape[-1],
                       useDiagonalCovarianceMatrices=self.modelSpecifications.useDiagonalCovarianceMatrices)

    def estimateModelParameters(self, initialBiasFieldCoefficients=None, initialDeformation=None,
                                initialDeformationAtlasFileName=None,
                                skipGMMParameterEstimationInFirstIteration=False,
                                skipBiasFieldParameterEstimationInFirstIteration=True):

        logger = logging.getLogger(__name__)
        self.optimizationSummary = []

        optimizationOptions = Specification(self.optimizationOptions)
        optimizationOptions.multiResolutionSpecification = [Specification(level) for level in
                                                            optimizationOptions.multiResolutionSpecification]
        print('====================')
        print(optimizationOptions)
        print('====================')

        self.deformation, self.deformationAtlasFileName = initialDeformation, initialDeformationAtlasFileName
        self.biasField.setBiasFieldCoefficients(initialBiasFieldCoefficients)

        for multiResolutionLevel, level in enumerate(optimizationOptions.multiResolutionSpecification):
            logger.debug('multiResolutionLevel=%d', multiResolutionLevel)

            historyOfCost = [1 / eps]
            logger.debug('maximumNumberOfIterations: %d', level.maximumNumberOfIterations)

            # Downsample the images, the mask, the mesh, and the bias field basis functions (integer)
            logger.debug('Setting up downsampled model')
            downSamplingFactors = np.uint32(np.round(level.targetDownsampledVoxelSpacing / self.voxelSpacing))
            downSamplingFactors[downSamplingFactors < 1] = 1

            downSampledImageBuffers, downSampledMask, downSampledMesh, downSampledInitialDeformationApplied, \
                downSampledTransform = self.getDownSampledModel(level.atlasFileName, downSamplingFactors)
            self.biasField.downSampleBasisFunctions(downSamplingFactors)

            # Also downsample the strength of the hyperprior, if any
            self.gmm.downsampledHyperparameters(downSamplingFactors)

            # Save initial position at the start of this multi-resolution level
            initialNodePositionsInTemplateSpace = self.probabilisticAtlas.mapPositionsFromSubjectToTemplateSpace(
                downSampledMesh.points, downSampledTransform)

            # Set priors in mesh to the merged (super-structure) ones
            downSampledMesh.alphas = kvlMergeAlphas(downSampledMesh.alphas, self.classFractions)

            # Voxels are kept in F order, the order of the rasterized and bias field volumes. Indexing those with a
            # boolean mask would walk them in C order, against the memory layout.
            voxels = np.flatnonzero(downSampledMask.ravel(order='F'))
            numberOfVoxels = voxels.size
            voxelSelection = gems.KvlVoxelSelection(downSampledMask.shape, voxels)
            maskedImages = np.ascontiguousarray(downSampledImageBuffers.reshape(-1, downSampledImageBuffers.shape[-1], order='F')[voxels])
            del downSampledImageBuffers
            classLikelihoods = None
            downSampledData = None

            # Main iteration loop over both EM and deformation
            for iterationNumber in range(level.maximumNumberOfIterations):
                print('iterationNumber: %d' % iterationNumber)

                # Part I: estimate Gaussian mixture model parameters, as well as bias field parameters using EM.

                # Get the priors at the current mesh position
                downSampledClassPriors = downSampledMesh.rasterize_priors(voxelSelection)

                # Initialize the model parameters if needed
                if self.gmm.means is None:
                    self.gmm.initializeGMMParameters(maskedImages, downSampledClassPriors)

                if self.biasField.coefficients is None:
                    numberOfBasisFunctions = [functions.shape[1] for functions in self.biasField.basisFunctions]
                    self.biasField.setBiasFieldCoefficients(
                        np.zeros((np.prod(numberOfBasisFunctions), maskedImages.shape[-1])))

                # Start EM iterations
                historyOfEMCost = [1 / eps]
                EMIterationNumber = 0

                while True:
                    logger.debug('EMIterationNumber=%d', EMIterationNumber)

                    # Precompute intensities after bias field correction for later use (really only caching something that
                    # doesn't really figure in the model
                    downSampledData = self.biasField.getCorrectedData(maskedImages, voxels, downSampledData)

                    # E-step: compute the posteriors based on the current parameters. These stay with the priors,
                    # with only the statistics returned, unless the bias field update is going to need them.
                    updateBiasField = level.estimateBiasField and not ((iterationNumber == 0)
                                                                       and skipBiasFieldParameterEstimationInFirstIteration)
                    statistics, minLogLikelihood = self.gmm.computePosteriors(downSampledData, downSampledClassPriors, updateBiasField)

                    # Compute the log-posterior of the model parameters, and check for convergence
                    minLogGMMParametersPrior = self.gmm.evaluateMinLogPriorOfGMMParameters()

                    historyOfEMCost.append(minLogLikelihood + minLogGMMParametersPrior)
                    EMIterationNumber += 1
                    changeCostEMPerVoxel = (historyOfEMCost[-2] - historyOfEMCost[-1]) / numberOfVoxels
                    if (EMIterationNumber == 100) or (changeCostEMPerVoxel < optimizationOptions.absoluteCostPerVoxelDecreaseStopCriterion):
                        print('EM converged!')
                        break

                    # M-step: update the model parameters based on the current posterior
                    if not ((iterationNumber == 0) and skipGMMParameterEstimationInFirstIteration):
                        self.gmm.fitGMMParameters(statistics, numberOfVoxels)

                    if updateBiasField:
                        self.biasField.fitBiasFieldParameters(maskedImages, downSampledClassPriors,
                                                              self.gmm.means, self.gmm.variances, voxels, downSampledMask.shape)

                # Part II: update the position of the mesh nodes for the current mixture model and bias field parameter estimates
                classLikelihoods = self.gmm.getClassLikelihoods(downSampledData, classLikelihoods)
                optimizationParameters = {
                    'Verbose': optimizationOptions.verbose,
                    'MaximalDeformationStopCriterion': optimizationOptions.maximalDeformationStopCriterion,
                    'LineSearchMaximalDeformationIntervalStopCriterion': optimizationOptions.lineSearchMaximalDeformationIntervalStopCriterion,
                    'MaximumNumberOfIterations': optimizationOptions.maximumNumberOfDeformationIterations,
                    'BFGS-MaximumMemoryLength': optimizationOptions.BFGSMaximumMemoryLength
                }
                maximalDeformationApplied, minLogLikelihoodTimesDeformationPrior = \
                    self.probabilisticAtlas.deformMesh(downSampledMesh, downSampledTransform,
                                                       classLikelihoods, voxelSelection, optimizationParameters)

                print('maximalDeformationApplied: %.4f' % maximalDeformationApplied)
                print('=======================================================')

                # Check for convergence
                historyOfCost.append(minLogLikelihoodTimesDeformationPrior + minLogGMMParametersPrior)
                currentCost = historyOfCost[-1]
                perVoxelDecrease = (historyOfCost[-2] - currentCost) / numberOfVoxels
                if perVoxelDecrease < optimizationOptions.absoluteCostPerVoxelDecreaseStopCriterion:
                    break


            self.optimizationSummary.append({'numberOfIterations': iterationNumber + 1,
                                             'perVoxelCost': currentCost / numberOfVoxels})

            # Transform back in template space (i.e., undoing the affine registration that we applied), and save for later usage
            finalNodePositionsInTemplateSpace = self.probabilisticAtlas.mapPositionsFromSubjectToTemplateSpace(
                downSampledMesh.points, downSampledTransform)

            # Record deformation delta here in lieu of maintaining history
            self.deformation = finalNodePositionsInTemplateSpace - initialNodePositionsInTemplateSpace + downSampledInitialDeformationApplied
            self.deformationAtlasFileName = level.atlasFileName
