#ifndef __kvlMutualInformationCostAndGradientCalculator_h
#define __kvlMutualInformationCostAndGradientCalculator_h

#include <vector>

#include "itkImage.h"
#include "kvlAtlasMeshPositionCostAndGradientCalculator.h"

namespace kvl
{

/**
 *
 * Implementation of the D'Agostino MICCAI 2004 flavor of probabilistic-atlas-based Mutual Information,
 * with some useful tricks/hacks happily borrowed from John Ashburner's spm_maff8.m implementation in
 * SPM12, including:
 *
 *    1. Iterative estimation of the class-conditional distributions with EM. Standard "partial volume
 *       interpolation" (PVI) based Mutual Information implementations (cf. Maes TMI 1997) effectively only
 *       do a single iteration of this
 *
 *   2. (Very) approximate gradients that completely ignore the effect of changing the registration position
 *       on the class-conditional distributions; of voxels entering/leaving the overlapping regions in
 *       which the histogram is computed; and even of non-smooth entering/leaving of such voxels (which is
 *       what the PVI thing was originally all about, if I recall correctly)
 *
 * The priors are rasterized once per evaluation, with the EM iterations running on the resulting flat array.
 *
 */
class MutualInformationCostAndGradientCalculator: public AtlasMeshPositionCostAndGradientCalculator
{
public :
  using Self = MutualInformationCostAndGradientCalculator;
  using Superclass = AtlasMeshPositionCostAndGradientCalculator;
  using Pointer = itk::SmartPointer< Self >;
  using ConstPointer = itk::SmartPointer< const Self >;

  itkNewMacro( Self );
  itkOverrideGetNameOfClassMacro(MutualInformationCostAndGradientCalculator);

  using ImageType = itk::Image< float, 3 >;

  void SetImage( const ImageType* image );

  void Rasterize( const AtlasMesh* mesh ) override;

protected:
  MutualInformationCostAndGradientCalculator() = default;
  ~MutualInformationCostAndGradientCalculator() override = default;

  void AddDataContribution( std::size_t tetrahedron,
                            const AtlasMesh::PointType& p0,
                            const AtlasMesh::PointType& p1,
                            const AtlasMesh::PointType& p2,
                            const AtlasMesh::PointType& p3,
                            TetrahedronContribution& contribution ) const override;

private:
  ITK_DISALLOW_COPY_AND_MOVE(MutualInformationCostAndGradientCalculator);

  static constexpr int  m_NumberOfBins = 64;

  // The voxels with intensities inside of the robust range, which the flat arrays below are indexed by
  VoxelSelection  m_Voxels;
  std::vector< std::uint8_t >  m_Bins;

  std::vector< float >  m_Priors;
  std::vector< double >  m_ConditionalIntensityDistributions;
  std::size_t  m_NumberOfClasses = 0;
  double  m_NumberOfVoxels = 0.0;
};

} // end namespace kvl

#endif
