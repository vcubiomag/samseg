import numpy as np
import scipy.ndimage

from samseg.gems import KvlCostAndGradientCalculator, KvlMeshCollection, KvlOptimizer, KvlTransform


def _rasterizeDeformation(mesh, deformation, imageSize):
    # An offset makes the deformation positive everywhere, which leaves zero to mean a voxel was not visited
    offset = 1.0 - np.min(deformation)
    denseDeformation = mesh.rasterize_values(imageSize, np.ascontiguousarray(deformation + offset, dtype=np.float32))

    # Due to tetrahedral inside/outside checking performed in the rasterizer, voxels on the far boundary of the image
    # grid are never visited. They get the value of the neighboring voxel inside of the grid.
    for axis in range(3):
        last = denseDeformation[(slice(None),) * axis + (-1,)]
        secondToLast = denseDeformation[(slice(None),) * axis + (-2,)]
        unvisited = last == 0
        last[unvisited] = secondToLast[unvisited]

    # Anything else should be rare, and gets the value of the closest voxel that has been visited
    unvisited = denseDeformation[..., 0] == 0
    if unvisited.any():
        closestIndices = scipy.ndimage.distance_transform_edt(unvisited, return_indices=True, return_distances=False)
        denseDeformation[unvisited] = denseDeformation[tuple(indices[unvisited] for indices in closestIndices)]
    denseDeformation -= offset

    # Boundaries are known a priori: certain deformation components of voxels on the image grid boundaries are zero by
    # theory (sliding boundary conditions)
    denseDeformation[0, :, :, 0] = 0
    denseDeformation[-1, :, :, 0] = 0
    denseDeformation[:, 0, :, 1] = 0
    denseDeformation[:, -1, :, 1] = 0
    denseDeformation[:, :, 0, 2] = 0
    denseDeformation[:, :, -1, 2] = 0
    return denseDeformation


def kvlWarpMesh(sourceMeshCollectionFileName, sourceDeformation, targetMeshCollectionFileName):
    # Applies sourceDeformation to the reference node positions of the sourceMeshCollection given by
    # sourceMeshCollectionFileName, and computes a targetDeformation on the reference node positions of the
    # targetMeshCollection given by targetMeshCollectionFileName that mimicks the same overall dense 3D deformation.

    # Flexibility of the mesh deformation
    K = .001
    sourceMeshCollection = KvlMeshCollection()
    sourceMeshCollection.read(sourceMeshCollectionFileName)
    sourceReferenceMesh = sourceMeshCollection.reference_mesh
    sourceReferencePosition = sourceReferenceMesh.points
    targetMeshCollection = KvlMeshCollection()
    targetMeshCollection.read(targetMeshCollectionFileName)
    targetMeshCollection.k = K
    targetReferenceMesh = targetMeshCollection.reference_mesh
    targetReferencePosition = targetReferenceMesh.points

    # In the special case of identical mesh connectivity, no need to do any optimization
    if targetReferencePosition.shape[0] == sourceReferencePosition.shape[0]:
        return sourceReferencePosition + sourceDeformation - targetReferencePosition

    imageSize = [int(1 + dim) for dim in np.max(sourceReferencePosition, axis=0)]
    denseDeformation = _rasterizeDeformation(sourceReferenceMesh, sourceDeformation, imageSize)

    # Interpolate the deformation at the target mesh nodes (in reference position)
    coordinates = targetReferencePosition.T
    desiredTargetNodePosition = coordinates.T + np.stack(
        [scipy.ndimage.map_coordinates(denseDeformation[:, :, :, axis], coordinates, mode='nearest', order=1, output=np.double)
         for axis in range(3)], axis=1)

    # Now deform the target mesh to try and bring the position of its mesh nodes close(r) to their target positions
    calculator = KvlCostAndGradientCalculator('PointSet', [], 'Sliding', KvlTransform(np.diag([1.0] * 4)),
                                              targetPoints=desiredTargetNodePosition)
    maximalDeformationStopCriterion = 0.005
    optimizer = KvlOptimizer('L-BFGS', targetReferenceMesh, calculator, {
        'Verbose': 0.0,
        'MaximalDeformationStopCriterion': maximalDeformationStopCriterion,
        'LineSearchMaximalDeformationIntervalStopCriterion': maximalDeformationStopCriterion,
        'BFGS-MaximumMemoryLength': 12,
    })
    while optimizer.step_optimizer()[1] != 0:
        pass
    return targetReferenceMesh.points - targetReferencePosition
