import numpy as np
from scipy.cluster.vq import kmeans2

from samseg import gems
from .warp_mesh import kvlWarpMesh
from .utilities import requireNumpyArray


class ProbabilisticAtlas:
    def __init__(self):
        self.previousDeformationMesh = None

    def getMesh(self,
                meshCollectionFileName,
                transform=None,
                K=None,
                initialDeformation=None,
                initialDeformationMeshCollectionFileName=None,
                returnInitialDeformationApplied=False):

        # Get the mesh
        mesh_collection = gems.KvlMeshCollection()
        mesh_collection.read(meshCollectionFileName)
        if K is not None:
            mesh_collection.k = K

        # Transform
        if transform:
            mesh_collection.transform(transform)
        else:
            transform = gems.KvlTransform(requireNumpyArray(np.eye(4)))
        mesh = mesh_collection.reference_mesh

        # See if we need to warp it
        estimatedNodeDeformationInTemplateSpace = None
        if initialDeformation is not None:
            #
            if initialDeformationMeshCollectionFileName is None:
                initialDeformationMeshCollectionFileName = meshCollectionFileName

            # Get the mesh node positions transformed back into template space (i.e., undoing the affine registration that we applied)
            nodePositions = mesh.points
            nodePositionsInTemplateSpace = self.mapPositionsFromSubjectToTemplateSpace(nodePositions, transform)

            # Get the estimated warp in template space
            [estimatedNodeDeformationInTemplateSpace, estimated_averageDistance,
             estimated_maximumDistance] = kvlWarpMesh(
                initialDeformationMeshCollectionFileName,
                initialDeformation,
                meshCollectionFileName
            )

            # Apply this warp on the mesh node positions in template space, and transform into current space
            desiredNodePositionsInTemplateSpace = nodePositionsInTemplateSpace + estimatedNodeDeformationInTemplateSpace
            desiredNodePositions = self.mapPositionsFromTemplateToSubjectSpace(desiredNodePositionsInTemplateSpace,
                                                                               transform)
            mesh.points = requireNumpyArray(desiredNodePositions)

        # Return what we got
        if returnInitialDeformationApplied:
            if estimatedNodeDeformationInTemplateSpace is None:
                estimatedNodeDeformationInTemplateSpace = np.zeros_like(mesh.points)
            return mesh, estimatedNodeDeformationInTemplateSpace
        else:
            return mesh

    def mapPositionsFromSubjectToTemplateSpace(self, positions, transform):

        #
        tmp = np.linalg.solve(transform.as_numpy_array,
                              np.pad(positions, ((0, 0), (0, 1)), mode='constant', constant_values=1).T).T
        return tmp[:, 0:3]

    def mapPositionsFromTemplateToSubjectSpace(self, positions, transform):

        #
        tmp = (transform.as_numpy_array @ \
               np.pad(positions, ((0, 0), (0, 1)), 'constant', constant_values=1).T).T
        return tmp[:, 0:3]

    def deformMesh(self, mesh, transform, data, mask, means, variances, mixtureWeights, numberOfGaussiansPerClass,
                   userOptimizationParameters={}):

        # Get images in ITK format
        numberOfContrasts = data.shape[-1]
        images = []
        for contrastNumber in range(numberOfContrasts):
            tmp = np.zeros(mask.shape, order='F')
            tmp[mask] = data[:, contrastNumber]
            images.append(gems.KvlImage(requireNumpyArray(tmp)))

        # Set up cost calculator
        calculator = gems.KvlCostAndGradientCalculator(
            typeName='AtlasMeshToIntensityImage',
            images=images,
            boundaryCondition='Sliding',
            transform=transform,
            means=means,
            variances=variances,
            mixtureWeights=mixtureWeights,
            numberOfGaussiansPerClass=numberOfGaussiansPerClass)

        # Prepare to set up optimizer
        optimizerType = 'L-BFGS'
        optimizationParameters = {
            'Verbose': False,
            'MaximalDeformationStopCriterion': 0.001,  # measured in pixels,
            'LineSearchMaximalDeformationIntervalStopCriterion': 0.001,
            'MaximumNumberOfIterations': 20,
            'BFGS-MaximumMemoryLength': 12
        }
        optimizationParameters.update(userOptimizationParameters)

        #
        # Use block coordinate descent in the hope of speeding up convergence.
        # The idea is that solving M optimization problems of size N/M is faster
        # than solving a single big optimization problem of size N. Of course in
        # our case the M problems are not independent, but the coupling is pretty
        # loose (only through a layer of tetrahedra that connect the M point sets)
        #
        numberOfBlocks = 6
        numberOfPassesOverEntireMesh = 3 # Between 1 and optimizationParameters[ 'MaximumNumberOfIterations' ]

        # Get optimizers
        if ( mesh != self.previousDeformationMesh ):
            # Create new optimizers and plug calculator in them
            # Use k-means to group, in an attempt to limit the number of extra points
            # that need to be added because of boundary tetrahedra connecting
            # submeshes with their neighbors
            _, labels = kmeans2(mesh.points, numberOfBlocks, minit='++', seed=0, missing='raise')
            masks, submeshes, optimizers = [], [], []
            for blockNumber in range( numberOfBlocks ):
                mask = ( labels == blockNumber )
                submesh = mesh.get_submesh( mask )
                optimizer = gems.KvlOptimizer(optimizerType, submesh, calculator, optimizationParameters)

                masks.append( mask )
                submeshes.append( submesh )
                optimizers.append( optimizer )

            # Remember for a potential next time
            self.previousDeformationMesh = mesh
            self.optimizers = optimizers
            self.submeshes = submeshes
            self.masks = masks

        else:
            # Reuse warm optimizers from last time -- just plug the current calculator into it
            print( "ProbabilisticAtlas reusing warm optimizers!!" )
            optimizers = self.optimizers
            submeshes = self.submeshes
            masks = self.masks
            for optimizer in optimizers:
                optimizer.update_calculator( calculator )

        # Run deformation optimization for the specified number of steps (unless it stops moving
        # properly earlier)
        historyOfMaximalDeformation = []
        nodePositionsBeforeDeformation = mesh.points

        numberOfInnerLoops = round( optimizationParameters[ 'MaximumNumberOfIterations' ] /
                                    numberOfPassesOverEntireMesh )
        currentNodePositions = nodePositionsBeforeDeformation.copy()
        while True:
            maximalDeformation = 0.0
            for blockNumber in range( numberOfBlocks ):
                submesh = submeshes[ blockNumber ]
                mask = masks[ blockNumber ]
                optimizer = optimizers[ blockNumber ]

                submesh.points = currentNodePositions[ mask, : ]
                optimizer.update_mesh( submesh )

                blockPositionsBeforeDeformation = submesh.points
                for innerLoopNumber in range( numberOfInnerLoops ):
                    optimizer.step_optimizer()
                blockPositionsAfterDeformation = submesh.points
                blockMaximalDeformation = \
                    np.sqrt( np.max( np.sum( ( blockPositionsAfterDeformation -
                                               blockPositionsBeforeDeformation ) ** 2, 1 ) ) )

                currentNodePositions[ mask, : ] = submesh.points

                maximalDeformation = max( maximalDeformation, blockMaximalDeformation )

            historyOfMaximalDeformation.append(maximalDeformation)
            print( f"maximalDeformation={maximalDeformation:.4f}" )

            # Check early convergence
            if maximalDeformation == 0:
                break

        #
        mesh.points = currentNodePositions
        minLogLikelihoodTimesDeformationPrior, _ = calculator.evaluate_mesh_position( mesh )
        historyOfDeformationCost = [ minLogLikelihoodTimesDeformationPrior ]

        # Return
        nodePositionsAfterDeformation = mesh.points
        maximalDeformationApplied = np.sqrt(
            np.max(np.sum((nodePositionsAfterDeformation - nodePositionsBeforeDeformation) ** 2, 1)))
        return historyOfDeformationCost, historyOfMaximalDeformation, maximalDeformationApplied, minLogLikelihoodTimesDeformationPrior
