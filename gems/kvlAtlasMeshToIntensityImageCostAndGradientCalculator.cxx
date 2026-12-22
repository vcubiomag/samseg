#include "kvlAtlasMeshToIntensityImageCostAndGradientCalculator.h"

#include <itkMath.h>
#include "vnl/vnl_matrix_fixed.h"
#include "kvlTetrahedronInteriorConstIterator.h"



namespace kvl
{

//
//
//
AtlasMeshToIntensityImageCostAndGradientCalculator
::AtlasMeshToIntensityImageCostAndGradientCalculator()
{
#ifdef GEMS_DEBUG_RASTERIZE_VOXEL_COUNT
  m_tetrahedronCnt = 0;
  m_zeroVoxel_tetrahedronCnt = 0;

  m_totalVoxel = 0;
  m_totalVoxelInTetrahedron = 0;
#endif
  /* 
   * 1. m_LikelihoodFilter is declared as LikelihoodImageFilterBase
   * 2. m_LikelihoodFilter is holding a GMMLikelihoodImageFilter object
   */ 

  m_LikelihoodFilter = gmmLikelihoodFilterType::New();

}


//
//
//
AtlasMeshToIntensityImageCostAndGradientCalculator
::~AtlasMeshToIntensityImageCostAndGradientCalculator()
{
}


//
//
//
void 
AtlasMeshToIntensityImageCostAndGradientCalculator
::SetParameters( const std::vector< vnl_vector< double > >& means,
                 const std::vector< vnl_matrix< double > >& variances,
                 const std::vector< double >&  mixtureWeights,
                 const std::vector< int >&  numberOfGaussiansPerClass )
{
   /* 
    * 1. m_LikelihoodFilter is declared as LikelihoodImageFilterBase
    * 2. m_LikelihoodFilter is holding a GMMLikelihoodImageFilter object
    * 3. dynamic_case m_LikelihoodFilter to GMMLikelihoodImageFilter, so it can call derived class method SetParameters()
    */ 
    dynamic_cast<gmmLikelihoodFilterType*>(m_LikelihoodFilter.GetPointer())
            ->SetParameters( means,
                             variances,
                             mixtureWeights,
                             numberOfGaussiansPerClass );
}


//
//
//
void 
AtlasMeshToIntensityImageCostAndGradientCalculator
::AddDataContributionOfTetrahedron( const AtlasMesh::PointType& p0,
                                    const AtlasMesh::PointType& p1,
                                    const AtlasMesh::PointType& p2,
                                    const AtlasMesh::PointType& p3,
                                    const AtlasAlphasType&  alphasInVertex0,
                                    const AtlasAlphasType&  alphasInVertex1,
                                    const AtlasAlphasType&  alphasInVertex2,
                                    const AtlasAlphasType&  alphasInVertex3,
                                    ThreadAccumDataType&  priorPlusDataCost,
                                    AtlasPositionGradientThreadAccumType&  gradientInVertex0,
                                    AtlasPositionGradientThreadAccumType&  gradientInVertex1,
                                    AtlasPositionGradientThreadAccumType&  gradientInVertex2,
                                    AtlasPositionGradientThreadAccumType&  gradientInVertex3 )
{
  
#ifdef GEMS_DEBUG_RASTERIZE_VOXEL_COUNT
  int voxelCnt = 0;
  m_tetrahedronCnt++;
#endif
  // Loop over all voxels within the tetrahedron and do The Right Thing  
  TetrahedronInteriorConstIterator< LikelihoodFilterType::OutputPixelType >  it( m_LikelihoodFilter->GetOutput(), p0, p1, p2, p3 );
  if ( it.IsAtEnd() )
    {
    return;  
    }
  
  // Only the classes with a non-zero prior somewhere in the tetrahedron contribute
  const int  numberOfClasses = alphasInVertex0.Size();
  std::vector< int >  classNumbers;
  for ( int classNumber = 0; classNumber < numberOfClasses; classNumber++ )
    {
    if ( alphasInVertex0[ classNumber ] != 0 || alphasInVertex1[ classNumber ] != 0 || 
         alphasInVertex2[ classNumber ] != 0 || alphasInVertex3[ classNumber ] != 0 )
      {
      it.AddExtraLoading( alphasInVertex0[ classNumber ], 
                          alphasInVertex1[ classNumber ], 
                          alphasInVertex2[ classNumber ], 
                          alphasInVertex3[ classNumber ] );
      classNumbers.push_back( classNumber );
      }
    }
  const int  numberOfClassesInTetrahedron = classNumbers.size();
    
  // The accumulators passed in are shared between the tetrahedra of a thread and written through
  // references, so the sums over the voxels are kept in local variables
  ThreadAccumDataType  cost = 0.0;
  AtlasPositionGradientThreadAccumType  gradients[ 4 ];
  for ( int vertexNumber = 0; vertexNumber < 4; vertexNumber++ )
    {
    gradients[ vertexNumber ].Fill( 0.0 );
    }
  for ( ; !it.IsAtEnd(); ++it )
    {
#ifdef GEMS_DEBUG_RASTERIZE_VOXEL_COUNT
    voxelCnt++;
    it.m_totalVoxelInTetrahedron++;
#endif

    // Skip voxels for which nothing is known
    const LikelihoodFilterType::OutputPixelType&  likelihoods = it.Value();
    if ( likelihoods.Size() == 0 )
      {
      continue;
      }
      
    //
    double likelihood = 0.0;
    double  xGradientBasis = 0.0;
    double  yGradientBasis = 0.0;
    double  zGradientBasis = 0.0;
    for ( int i = 0; i < numberOfClassesInTetrahedron; i++ )
      {
      // Get the Gaussian mixture model likelihood of this class at the intensity of this pixel
      const double mixture = likelihoods[ classNumbers[ i ] ];
        
      // Add contribution of the likelihood
      likelihood += mixture * it.GetExtraLoadingInterpolatedValue( i );
      
      //
      xGradientBasis += mixture * it.GetExtraLoadingNextRowAddition( i );
      yGradientBasis += mixture * it.GetExtraLoadingNextColumnAddition( i );
      zGradientBasis += mixture * it.GetExtraLoadingNextSliceAddition( i );
      } // End loop over all classes
      
      
    //  Add contribution to log-likelihood
    likelihood = likelihood + 1e-15; //dont want to divide by zero
    cost -= log( likelihood );


    //
    xGradientBasis /= likelihood;
    yGradientBasis /= likelihood;
    zGradientBasis /= likelihood;

    const double  pis[ 4 ] = { it.GetPi0(), it.GetPi1(), it.GetPi2(), it.GetPi3() };
    for ( int vertexNumber = 0; vertexNumber < 4; vertexNumber++ )
      {
      gradients[ vertexNumber ][ 0 ] += xGradientBasis * pis[ vertexNumber ];
      gradients[ vertexNumber ][ 1 ] += yGradientBasis * pis[ vertexNumber ];
      gradients[ vertexNumber ][ 2 ] += zGradientBasis * pis[ vertexNumber ];
      }
    
    } // End loop over all voxels within the tetrahedron

  priorPlusDataCost += cost;
  gradientInVertex0 += gradients[ 0 ];
  gradientInVertex1 += gradients[ 1 ];
  gradientInVertex2 += gradients[ 2 ];
  gradientInVertex3 += gradients[ 3 ];

#ifdef GEMS_DEBUG_RASTERIZE_VOXEL_COUNT
  if (voxelCnt == 0)
    m_zeroVoxel_tetrahedronCnt++;

  printf("[DEBUG] Iter #%2d, Rasterize #%2d, Tetrahedron #%8d: totalVoxel = %4d, InTetrahedron = %4d, %6.2f\%\n",
         m_Iterations, m_RasterizeCalls,
         m_tetrahedronCnt, it.m_totalVoxel, it.m_totalVoxelInTetrahedron, 
         (it.m_totalVoxel == 0) ? 0.0 : (double)it.m_totalVoxelInTetrahedron/it.m_totalVoxel*100);

  if (it.m_totalVoxel < it.m_totalVoxelInTetrahedron)
    printf("[DEBUG] ###### In Tetrahedron Voxel Count Error: Iter #%2d, Rasterize #%2d, Tetrahedron #%8d: totalVoxel = %4d, InTetrahedron = %4d, %6.2f\%\n",
           m_Iterations, m_RasterizeCalls,
           m_tetrahedronCnt, it.m_totalVoxel, it.m_totalVoxelInTetrahedron, 
           (it.m_totalVoxel == 0) ? 0.0 : (double)it.m_totalVoxelInTetrahedron/it.m_totalVoxel*100);

  if (voxelCnt == 0 && !(it.m_totalVoxel == 0 || it.m_totalVoxelInTetrahedron == 0))
  {
    printf("[DEBUG] ###### Voxel Zero Count Error: Iter #%2d, Rasterize #%2d, Tetrahedron #%8d: totalVoxel = %4d, InTetrahedron = %4d\n",
           m_Iterations, m_RasterizeCalls,
           m_tetrahedronCnt, it.m_totalVoxel, it.m_totalVoxelInTetrahedron); 
  }

  m_totalVoxel += it.m_totalVoxel;
  m_totalVoxelInTetrahedron += it.m_totalVoxelInTetrahedron;
  it.m_totalVoxel = 0;
  it.m_totalVoxelInTetrahedron = 0;
#endif  
}

} // end namespace kvl
