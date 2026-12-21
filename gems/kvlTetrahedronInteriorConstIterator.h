#ifndef kvlTetrahedronInteriorConstIterator_h
#define kvlTetrahedronInteriorConstIterator_h

#include "itkImage.h"
#include "kvlAtlasMesh.h"


namespace kvl
{
 
  
/**
 *
 * Iterator class that visits all the voxels of an image that lie inside a tetradron with
 * vertex coordinates p0, p1, p2, and p3, while also providing access to linearly interpolated
 * values at that location of sets of user-specified scalar values alpha0, alpha1, alpha2, alpha3 
 * at the vertices, i.e., 
 * 
 *   alpha = alpha0 * pi0 + alpha1 * pi1 + alpha2 * pi2 + alpha3 * pi3 
 * 
 * where pi0, pi1, pi2, and pi3 denote the baricentric coordinates of the voxel currently visited.
 * 
 * Typical usage therefore is something like this:
 * 
 *   TetrahedronInteriorIterator< ImageType::PixelType >  it( image, p0, p1, p2, p3 );
 *   it.AddExtraLoading( alpha0, alpha1, alpha2, alpha3 );
 *   for ( ; !it.IsAtEnd(); ++it )
 *     {
 *     std::cout << it.Value() << std::endl;
 *     std::cout << it.GetExtraLoadingInterpolatedValue( 0 ) << std::endl;
 *     }
 *
 * The baricentric coordinates are always available, even if the user doesn't ask for them --
 * this is because those baricentric coordinates are needed to decide whether or not a voxel
 * lies inside the tetradron. Internally this is accomplished by providing default "one-hot" 
 * loadings -- e.g., (alpha0,alpha1,alpha2,alpha3) = (0,1,0,0) will return second component of the 
 * baricentric coordinate. The baricentric coordinates can be accessed by it.GetPi0(), it.GetPi1(),
 * it.GetPi2(), and it.GetPi3().
 * 
 * At the core of the implementation is the fact that obtaining a linearly interpolated scalar value
 * "alpha" at a location "y" (3x1 vector of Eucledian coordinates) simply involves matrix multiplication:
 * 
 *   alpha( y ) = a * y + b
 * 
 * where a is 1x3 vector and b is a scalar.
 * This now means that if we know the interpolated value at one location, the interpolated value at a 
 * location "delta" (3x1 vector in Eucledian coordinates) away will be given by
 * 
 *   alpha( y + delta ) = a * (y+delta) + b = alpha( y ) + a * delta.
 * 
 * Now, because we know that voxels are set in a regular image grid, we now that visiting the voxel in 
 * the next row (i.e, delta = (1,0,0)) simply means adding a(1) (first component of the "a" row vector)
 * to whatever it is we currently have. Similarly, going to the next column adds a(2), and going to the
 * next slice a(3). 
 * 
 * Now, how do we calculate the values in a? (Note that we don't actually care for what's in b, as that's 
 * of no use to us.) First, we need to map the 3x1 vector of Eucledian coordinates 
 * "y" into baricentric ones (pi0,pi1,pi2,pi3). Given vertex coordinates p0, p1, p2, and p3, this
 * accomplished by doing
 *
 *   x = M * ( y - t );
 *   pi1 = x(1);
 *   pi2 = x(2);
 *   pi3 = x(3);
 *   pi0 = 1 - pi1 - pi2 - pi3;
 *
 * where 
 *
 *   M = inv( [ p1-p0 p2-p0 p3-p0 ] );
 *
 * and
 *
 *  t = p0;
 * 
 * To see why this is the case, consider the opposite direction: a tetradron with vertices
 * (0,0,0), (1,0,0), (0,1,0), and (0,0,1) will be mapped onto one with vertices p0, p1, p2, and p3
 * by doing
 * 
 * y =  [ p1-p0 p2-p0 p3-p0 ] * x + p0
 * 
 * Writing this in matrix form, we have that
 * 
 *  [ pi0 pi1 pi2 pi3 ]' = [ -1 -1 -1; 1 0 0; 0 1 0; 0 0 1 ] * x + [ 1 0 0 0 ]'
 *                       = [ -1 -1 -1; 1 0 0; 0 1 0; 0 0 1 ] * M * y + something
 * 
 * where I don't care about the 4x1 vector "something" as it will only affect "b" (in which I'm not
 * actually interested). This now means that 
 *
 *   alpha = [ alpha0 alpha1 alpha2 alpha3 ] * [ pi0 pi1 pi2 pi3 ]'
 *         = [ alpha0 alpha1 alpha2 alpha3 ] * [ -1 -1 -1; 1 0 0; 0 1 0; 0 0 1 ] * M * y + whatever
 *
 * so that finally 
 * 
 *   a = [ alpha0 alpha1 alpha2 alpha3 ] * [ -1 -1 -1; 1 0 0; 0 1 0; 0 0 1 ] * M.
 * 
 * 
 * The voxels are visited one scanline (a line of voxels along the first image axis) at a time. Each
 * of the four faces of the tetrahedron crosses a scanline in a single point, so that the voxels 
 * inside form a span whose first and last voxel follow directly from those four crossings. 
 * 
 * Two tetrahedra sharing a face need to agree on which one of them gets the voxels that lie (almost) 
 * exactly on that face, so that every voxel covered by a mesh is visited exactly once. This is 
 * accomplished by computing the plane of each face from its three vertices sorted in the same order 
 * no matter which tetrahedron is asking, so that both get the exact same crossing with each scanline, 
 * rounding errors included. One tetrahedron then takes the voxels from that crossing onwards, and
 * the other one the voxels before it.
 * 
 */  
  

template< typename TPixel >
class TetrahedronInteriorConstIterator
{
public:
  /** Standard class typedefs. */
  typedef TetrahedronInteriorConstIterator Self;
  typedef itk::Image< TPixel, 3 >  ImageType;
  typedef typename ImageType::IndexType  IndexType;
  typedef typename ImageType::IndexValueType  IndexValueType;
  typedef typename ImageType::RegionType  RegionType;
  typedef typename ImageType::OffsetValueType  OffsetValueType;
  typedef typename ImageType::InternalPixelType  InternalPixelType;
  typedef typename ImageType::PixelType  PixelType;

  /** */
  typedef AtlasMesh::PointType   PointType;

  /** Run-time type information (and related methods). */
  itkTypeMacroNoParent(TetrahedronInteriorConstIterator);

  /** Constructor */
  TetrahedronInteriorConstIterator( const ImageType *ptr,
                                    const PointType& p0, 
                                    const PointType& p1, 
                                    const PointType& p2, 
                                    const PointType& p3 );

  /** */
  const double& GetPi0() const
    {
    return m_InterpolatedValues[ 0 ];
    } 
  
  /** */
  const double& GetPi1() const
    {
    return m_InterpolatedValues[ 1 ];
    } 
    
  /** */
  const double& GetPi2() const
    {
    return m_InterpolatedValues[ 2 ];
    } 
    
  /** */
  const double& GetPi3() const
    {
    return m_InterpolatedValues[ 3 ];
    }
    
  /** */
  bool IsAtEnd() const
    {
    return m_IsAtEnd;
    }

  /** */
  const IndexType& GetIndex() const
    {
    return m_Index;
    }

  /** */
  const PixelType& Value() const
    {
    return *m_Position;
    }
  
  /** Go to the next voxel that's inside the tetrahedron */                              
  Self&  operator++(); 
  
  /** */
  void AddExtraLoading( const double& alpha0, const double& alpha1, const double& alpha2, const double& alpha3 );

  /** */
  const double&  GetExtraLoadingInterpolatedValue( int extraLoadingNumber ) const
    {
    return m_InterpolatedValues[ 4 + extraLoadingNumber ];
    }
    
  /** */
  const double& GetExtraLoadingNextRowAddition( int extraLoadingNumber ) const
    {
    return m_NextRowAdditions[ 4 + extraLoadingNumber ];
    }
    
  /** */
  const double& GetExtraLoadingNextColumnAddition( int extraLoadingNumber ) const
    {
    return m_NextColumnAdditions[ 4 + extraLoadingNumber ];
    }
    
  /** */
  const double& GetExtraLoadingNextSliceAddition( int extraLoadingNumber ) const
    {
    return m_NextSliceAdditions[ 4 + extraLoadingNumber ];
    }
    
protected: //made protected so other iterators can access
#ifndef USING_STATIC_ARRAY
  typedef std::vector< double >  LoadingsType;
#else
  typedef double  LoadingsType[ MAX_LOADINGS ];
#endif
  int  m_NumberOfLoadings;
  LoadingsType  m_InterpolatedValues;
  LoadingsType  m_NextRowAdditions; 
  LoadingsType  m_NextColumnAdditions; 
  LoadingsType  m_NextSliceAdditions;

  const InternalPixelType*  m_Position;

private:
  TetrahedronInteriorConstIterator(const Self &); // Not implemented
  void operator=(const Self &); // Not implemented

  void ComputeFaces( const PointType& p0, const PointType& p1, const PointType& p2, const PointType& p3 );
  void GoToNextScanline();
  void FindScanlinesOfSlice();
  bool FindVoxelsOfScanline();
  
  // Sliver tetrahedra can have positions arbitrarily far outside of the image, beyond what fits in an index
  IndexValueType  GetFirstIndexFrom( double position, int axis ) const;
  IndexValueType  GetLastIndexUpTo( double position, int axis ) const;

  const InternalPixelType*  m_Buffer;
  IndexType  m_BufferBegin;
  IndexType  m_BufferEnd;
  OffsetValueType  m_OffsetTable[ 3 ];
  
  IndexType  m_Index;
  IndexValueType  m_ScanlineEnd;
  IndexValueType  m_LastScanlineOfSlice;
  IndexValueType  m_LastSlice;
  bool  m_IsAtEnd;
  
  // The voxel that holds m_ReferenceValues, from which the interpolated values of every scanline are computed
  IndexType  m_ReferenceIndex;
  LoadingsType  m_ReferenceValues;
  
  // Each face lies in the plane through m_FacePoints that is perpendicular to m_FaceNormals. It crosses
  // a scanline at x = m_FacePoints[0] - distance * m_FaceInverseNormalsX, with distance how far the 
  // scanline has moved along the normal from the point. Adding the bounds turns that crossing into 
  // infinity for the end of the span of voxels that the face does not limit.
  double  m_FaceNormals[ 4 ][ 3 ];
  double  m_FacePoints[ 4 ][ 3 ];
  double  m_FaceInverseNormalsX[ 4 ];
  double  m_FaceLowerBounds[ 4 ];
  double  m_FaceUpperBounds[ 4 ];
  double  m_FaceDistancesOfSlice[ 4 ];
  bool  m_FaceHasInsideOnPositiveSide[ 4 ];
  bool  m_HasFaceParallelToScanlines;
  
  // Each edge runs from ( m_EdgeYs, m_EdgeZs ), with y changing by m_EdgeSlopes for every unit of z
  double  m_EdgeYs[ 6 ];
  double  m_EdgeZs[ 6 ];
  double  m_EdgeSlopes[ 6 ];
  double  m_EdgeLowerZs[ 6 ];
  double  m_EdgeUpperZs[ 6 ];

};


} // end namespace kvl

#include "kvlTetrahedronInteriorConstIterator.hxx"

#endif
