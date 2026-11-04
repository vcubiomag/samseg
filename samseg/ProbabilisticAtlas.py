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

        mesh_collection = gems.KvlMeshCollection()
        mesh_collection.read(meshCollectionFileName)
        if K is not None:
            mesh_collection.k = K

        if transform:
            mesh_collection.transform(transform)
        else:
            transform = gems.KvlTransform(requireNumpyArray(np.eye(4)))
        mesh = mesh_collection.reference_mesh

        # See if we need to warp it
        estimatedNodeDeformationInTemplateSpace = None
        if initialDeformation is not None:
            if initialDeformationMeshCollectionFileName is None:
                initialDeformationMeshCollectionFileName = meshCollectionFileName

            # Get the mesh node positions transformed back into template space (i.e., undoing the affine registration that we applied)
            nodePositionsInTemplateSpace = self.mapPositionsFromSubjectToTemplateSpace(mesh.points, transform)

            # Get the estimated warp in template space
            estimatedNodeDeformationInTemplateSpace = kvlWarpMesh(
                initialDeformationMeshCollectionFileName,
                initialDeformation,
                meshCollectionFileName
            )

            # Apply this warp on the mesh node positions in template space, and transform into current space
            desiredNodePositions = self.mapPositionsFromTemplateToSubjectSpace(
                nodePositionsInTemplateSpace + estimatedNodeDeformationInTemplateSpace, transform)
            mesh.points = requireNumpyArray(desiredNodePositions)

        if returnInitialDeformationApplied:
            if estimatedNodeDeformationInTemplateSpace is None:
                estimatedNodeDeformationInTemplateSpace = np.zeros_like(mesh.points)
            return mesh, estimatedNodeDeformationInTemplateSpace
        return mesh

    def mapPositionsFromSubjectToTemplateSpace(self, positions, transform):
        tmp = np.linalg.solve(transform.as_numpy_array,
                              np.pad(positions, ((0, 0), (0, 1)), mode='constant', constant_values=1).T).T
        return tmp[:, 0:3]

    def mapPositionsFromTemplateToSubjectSpace(self, positions, transform):
        tmp = (transform.as_numpy_array @ np.pad(positions, ((0, 0), (0, 1)), 'constant', constant_values=1).T).T
        return tmp[:, 0:3]

    def deformMesh(self, mesh, transform, classLikelihoods, voxelSelection, userOptimizationParameters={}):
        calculator = gems.KvlCostAndGradientCalculator(
            typeName='AtlasMeshToIntensityImage',
            images=[],
            boundaryCondition='Sliding',
            transform=transform,
            likelihoods=classLikelihoods,
            voxelSelection=voxelSelection)

        optimizationParameters = {
            'Verbose': False,
            'MaximalDeformationStopCriterion': 0.001,  # measured in pixels,
            'LineSearchMaximalDeformationIntervalStopCriterion': 0.001,
            'MaximumNumberOfIterations': 20,
            'BFGS-MaximumMemoryLength': 12
        }
        optimizationParameters.update(userOptimizationParameters)

        # Use block coordinate descent in the hope of speeding up convergence.
        # The idea is that solving M optimization problems of size N/M is faster
        # than solving a single big optimization problem of size N. Of course in
        # our case the M problems are not independent, but the coupling is pretty
        # loose (only through a layer of tetrahedra that connect the M point sets)
        numberOfBlocks = 6
        numberOfPassesOverEntireMesh = 3  # Between 1 and optimizationParameters[ 'MaximumNumberOfIterations' ]

        if mesh != self.previousDeformationMesh:
            # Create new optimizers and plug calculator in them
            # Use k-means to group, in an attempt to limit the number of extra points
            # that need to be added because of boundary tetrahedra connecting
            # submeshes with their neighbors
            _, labels = kmeans2(mesh.points, numberOfBlocks, minit='++', seed=0, missing='raise')
            self.masks, self.submeshes, self.optimizers = [], [], []
            for blockNumber in range(numberOfBlocks):
                blockMask = labels == blockNumber
                submesh = mesh.get_submesh(blockMask)
                self.masks.append(blockMask)
                self.submeshes.append(submesh)
                self.optimizers.append(gems.KvlOptimizer('L-BFGS', submesh, calculator, optimizationParameters))
            self.previousDeformationMesh = mesh
        else:
            # Reuse warm optimizers from last time -- just plug the current calculator into it
            for optimizer in self.optimizers:
                optimizer.update_calculator(calculator)

        # Run deformation optimization for the specified number of steps (unless it stops moving
        # properly earlier)
        nodePositionsBeforeDeformation = mesh.points
        numberOfInnerLoops = round(optimizationParameters['MaximumNumberOfIterations'] / numberOfPassesOverEntireMesh)
        currentNodePositions = nodePositionsBeforeDeformation.copy()
        while True:
            maximalDeformation = 0.0
            for blockMask, submesh, optimizer in zip(self.masks, self.submeshes, self.optimizers):
                submesh.points = currentNodePositions[blockMask, :]
                optimizer.update_mesh(submesh)

                blockPositionsBeforeDeformation = submesh.points
                for _ in range(numberOfInnerLoops):
                    optimizer.step_optimizer()
                blockPositionsAfterDeformation = submesh.points
                currentNodePositions[blockMask, :] = blockPositionsAfterDeformation

                maximalDeformation = max(maximalDeformation, np.sqrt(np.max(np.sum(
                    (blockPositionsAfterDeformation - blockPositionsBeforeDeformation) ** 2, 1))))

            print(f"maximalDeformation={maximalDeformation:.4f}")
            if maximalDeformation == 0:
                break

        mesh.points = currentNodePositions
        minLogLikelihoodTimesDeformationPrior, _ = calculator.evaluate_mesh_position(mesh)

        maximalDeformationApplied = np.sqrt(
            np.max(np.sum((currentNodePositions - nodePositionsBeforeDeformation) ** 2, 1)))
        return maximalDeformationApplied, minLogLikelihoodTimesDeformationPrior
