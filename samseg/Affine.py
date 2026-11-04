import numpy as np

from samseg import gems
from .ProbabilisticAtlas import ProbabilisticAtlas
from .utilities import requireNumpyArray
from .figures import initVisualizer


class initializationOptions:
    def __init__( self,
                  pitchAngles=np.array( [ 0 ] ) / 180.0 * np.pi, # in radians
                  scales=[ [1.0, 1.0, 1.0] ],  
                  horizontalTableShifts=[ 40.0, 20.0, 0.0, -20.0, -40.0 ], # in mm, in template space
                  verticalTableShifts=[ 0.0 ], # in mm, in template space
                  tryCenterOfGravity=True,
                  searchForTableShiftsSeparately=False,
                  pitchCenter=[ 0.0, 0.0, 0.0 ], # in mm, in template space - anterior commissure
                  scalingCenter=[ 0.0, 120.0, 0.0 ], # in mm, in template space - back of the head
                  initialPitchAngle=-10.0/180.0*np.pi, # in radians
                  initialScale=0.9, 
                  initialTableShift=[ 0.0, 0.0, 0.0 ] # in mm, in template space
                ):
        self.pitchAngles = pitchAngles
        self.scales = scales
        self.horizontalTableShifts = horizontalTableShifts
        self.verticalTableShifts = verticalTableShifts
        self.tryCenterOfGravity = tryCenterOfGravity
        self.searchForTableShiftsSeparately = searchForTableShiftsSeparately
        self.pitchCenter = pitchCenter
        self.scalingCenter = scalingCenter
        self.initialPitchAngle = initialPitchAngle
        self.initialScale = initialScale
        self.initialTableShift = initialTableShift




class Affine:
    def __init__( self, 
                  imageFileName, meshCollectionFileName, templateFileName ):
        self.imageFileName = imageFileName
        self.meshCollectionFileName = meshCollectionFileName
        self.templateFileName = templateFileName

    def getTransformMatrix( self, 
                            pitchAngle=0.0, scale=[1.0, 1.0, 1.0], horizontalTableShift=0.0, verticalTableShift=0.0,
                            initialTableShift=None ):
        #
        # 4x4 matrix simulating translation (horizontal and vertical table shift of the MRI scanner), 
        # followed by isotropic scaling (around scalingCenter), and finally rotation (pitch around pitchCenter)
        # of the atlas template. Everything is measured in the template world coordinates (i.e., measured in mm).
        #       
        if initialTableShift is None:
            initialTableShift = self.initialTableShift
        
        
        # Translation
        translationMatrix = np.identity( 4, dtype=np.double )
        translationMatrix[ 0:3, 3 ] = initialTableShift
        translationMatrix[ 1, 3 ] += verticalTableShift
        translationMatrix[ 2, 3 ] += horizontalTableShift
        
        # Scaling
        scalingMatrix = np.identity( 4, dtype=np.double )
        scalingMatrix[ 0, 0 ] = scale[0] * self.initialScale
        scalingMatrix[ 1, 1 ] = scale[1] * self.initialScale
        scalingMatrix[ 2, 2 ] = scale[2] * self.initialScale
        scalingCenter = np.array( [ self.scalingCenter[0], self.scalingCenter[1], self.scalingCenter[2], 
                                    1 ] ).reshape( -1, 1 )
        scalingCenter = translationMatrix @ scalingCenter
        centeringMatrix = np.eye( 4 )
        centeringMatrix[ 0:3, 3 ] = -scalingCenter[ 0:3, 0 ]
        scalingMatrix = np.linalg.solve( centeringMatrix, scalingMatrix @ centeringMatrix )
            
        # Rotation
        rotationMatrix = np.identity( 4, dtype=np.double )
        rotationMatrix[ 1, 1 ] = np.cos( pitchAngle + self.initialPitchAngle )
        rotationMatrix[ 2, 1 ] = np.sin( pitchAngle + self.initialPitchAngle )
        rotationMatrix[ 1, 2 ] = -np.sin( pitchAngle + self.initialPitchAngle )
        rotationMatrix[ 2, 2 ] = np.cos( pitchAngle + self.initialPitchAngle )
        rotationCenter = np.array( [ self.pitchCenter[0], self.pitchCenter[1], self.pitchCenter[2], 
                                     1 ] ).reshape( -1, 1 )
        rotationCenter = scalingMatrix @ translationMatrix @ rotationCenter
        centeringMatrix = np.eye( 4 )
        centeringMatrix[ 0:3, 3 ] = -rotationCenter[ 0:3, 0 ]
        rotationMatrix = np.linalg.solve( centeringMatrix, rotationMatrix @ centeringMatrix )
        

        transformMatrix = rotationMatrix @ scalingMatrix @ translationMatrix
        
        return transformMatrix
    
    
    #
    def gridSearch( self, mesh,
                    positionsInTemplateSpace,
                    pitchAngles=[ 0.0 ],
                    scales= [ [1.0, 1.0, 1.0] ],
                    horizontalTableShifts = [ 0.0 ],
                    verticalTableShifts = [ 0.0 ],
                    initialTableShifts=[ 0.0, 0.0, 0.0 ],
                    visualizerTitle='Grid search' ):
        #
        # 
        #
        
        # Get a registration cost to evaluate 
        calculator = gems.KvlCostAndGradientCalculator( 'MutualInformation', [ self.image ], 'Affine' )


        #
        bestCost = np.inf
        self.visualizer.start_movie( window_id=visualizerTitle, title=visualizerTitle )
        for initialTableShift in initialTableShifts:
            for scale in scales:
                for horizontalTableShift in horizontalTableShifts:
                    for verticalTableShift in verticalTableShifts:
                        for pitchAngle in pitchAngles:
                            # Compute image-to-image transform
                            worldToWorldTransformMatrix = \
                                self.getTransformMatrix( pitchAngle=pitchAngle, 
                                                         scale=scale, 
                                                         horizontalTableShift=horizontalTableShift,
                                                         verticalTableShift=verticalTableShift,
                                                         initialTableShift=initialTableShift )
                            imageToImageTransformMatrix = np.linalg.solve( self.imageToWorldTransformMatrix,
                                                                           worldToWorldTransformMatrix @ \
                                                                           self.templateImageToWorldTransformMatrix )
          
                            # Apply transform to mesh nodes
                            mesh.points = ProbabilisticAtlas().mapPositionsFromTemplateToSubjectSpace( 
                                            positionsInTemplateSpace, 
                                            gems.KvlTransform( requireNumpyArray( imageToImageTransformMatrix ) ) )
                            self.visualizer.show( images=self.image.getImageBuffer(), mesh=mesh, window_id=visualizerTitle )
                            
                            # Evaluate cost
                            cost, _ = calculator.evaluate_mesh_position( mesh )

                            # If best so far, remember
                            if cost < bestCost:
                                bestCost = cost
                                bestPitchAngle, bestScale, bestHorizontalTableShift, \
                                  bestVerticalTableShift, bestInitialTableShift = \
                                    pitchAngle, scale, horizontalTableShift, \
                                      verticalTableShift, initialTableShift
                                bestImageToImageTransformMatrix = imageToImageTransformMatrix


        # Show the winner
        mesh.points = ProbabilisticAtlas().mapPositionsFromTemplateToSubjectSpace( 
                                    positionsInTemplateSpace, 
                                    gems.KvlTransform( requireNumpyArray( bestImageToImageTransformMatrix ) ) )
        self.visualizer.show( images=self.image.getImageBuffer(), mesh=mesh, window_id=visualizerTitle )
        self.visualizer.show_movie( window_id=visualizerTitle )
        
        #
        return bestPitchAngle, bestScale, bestHorizontalTableShift, bestVerticalTableShift, \
                 bestInitialTableShift, bestImageToImageTransformMatrix

    def setUp( self, initTransform, targetDownsampledVoxelSpacing, visualizer ):
        # 
        # Read images etc
        #
      
        # Setup null visualization if necessary
        if visualizer is None:
            visualizer = initVisualizer( False, False )

        # Read in image and template, as well as their coordinates in world (mm) space
        image = gems.KvlImage( self.imageFileName )
        imageToWorldTransformMatrix = image.transform_matrix.as_numpy_array
        template = gems.KvlImage( self.templateFileName )
        templateImageToWorldTransformMatrix = template.transform_matrix.as_numpy_array

        # Initialization -- since we're attaching physical meaning to initializations in template space,
        # let's not touch the template but rather move the subject image according to the initialization
        if initTransform is None:
            initialWorldToWorldTransformMatrix = np.identity(4)
        else:
            # Assume the initialization matrix is LPS2LPS
            print('initializing with predifined transform')
            initialWorldToWorldTransformMatrix = initTransform
        originalImageToWorldTransformMatrix = imageToWorldTransformMatrix
        imageToWorldTransformMatrix = np.linalg.solve( initialWorldToWorldTransformMatrix, 
                                                       imageToWorldTransformMatrix )                                           
        
            
        # Figure out how much to downsample (depends on voxel size)
        voxelSpacing = np.sum(imageToWorldTransformMatrix[0:3, 0:3] ** 2, axis=0) ** (1 / 2)
        downSamplingFactors = np.round( targetDownsampledVoxelSpacing / voxelSpacing )
        downSamplingFactors[downSamplingFactors < 1] = 1
        upSamplingTranformMatrix = np.diag( np.pad( downSamplingFactors, (0, 1), 
                                                      'constant', constant_values=(0, 1) ) )
        
        # Dowsample image
        imageBuffer = image.getImageBuffer()
        imageBuffer = imageBuffer[ ::int( downSamplingFactors[0] ),
                                  ::int( downSamplingFactors[1] ),
                                  ::int( downSamplingFactors[2] ) ]
        image = gems.KvlImage( requireNumpyArray( imageBuffer ) )
        imageToWorldTransformMatrix = imageToWorldTransformMatrix @ upSamplingTranformMatrix


        # Save as member variables
        self.visualizer = visualizer
        self.image = image
        self.imageToWorldTransformMatrix = imageToWorldTransformMatrix
        self.templateImageToWorldTransformMatrix = templateImageToWorldTransformMatrix
        self.originalImageToWorldTransformMatrix = originalImageToWorldTransformMatrix
        self.upSamplingTranformMatrix = upSamplingTranformMatrix
        self.expectedNumberOfVoxelsCovered = np.prod( template.getImageBuffer().shape )
