#ifndef kvlTetrahedronInteriorConstIterator_hxx
#define kvlTetrahedronInteriorConstIterator_hxx

#include "kvlTetrahedronInteriorConstIterator.h"

#include <algorithm>
#include <cmath>
#include <limits>


namespace kvl
{

//
//
//
template< typename TPixel >
TetrahedronInteriorConstIterator< TPixel >
::TetrahedronInteriorConstIterator( const ImageType *ptr,
                                    const PointType& p0,
                                    const PointType& p1,
                                    const PointType& p2,
                                    const PointType& p3 )
{

  m_Buffer = ptr->GetBufferPointer();
  m_BufferBegin = ptr->GetBufferedRegion().GetIndex();
  for ( int i = 0; i < 3; i++ )
    {
    m_BufferEnd[ i ] = m_BufferBegin[ i ] + ptr->GetBufferedRegion().GetSize()[ i ];
    m_OffsetTable[ i ] = ptr->GetOffsetTable()[ i ];
    }
  m_Position = m_Buffer;
  m_IsAtEnd = true;

  m_NumberOfLoadings = 4;
#ifndef USING_STATIC_ARRAY
  m_InterpolatedValues.resize( 4 );
  m_NextRowAdditions.resize( 4 );
  m_NextColumnAdditions.resize( 4 );
  m_NextSliceAdditions.resize( 4 );
  m_ReferenceValues.resize( 4 );
#endif
  for ( int loadingNumber = 0; loadingNumber < 4; loadingNumber++ )
    {
    m_InterpolatedValues[ loadingNumber ] = 0.0;
    m_NextRowAdditions[ loadingNumber ] = 0.0;
    m_NextColumnAdditions[ loadingNumber ] = 0.0;
    m_NextSliceAdditions[ loadingNumber ] = 0.0;
    m_ReferenceValues[ loadingNumber ] = 0.0;
    }

  // ============================================================================================
  //
  // Part I: Find the part of the image that the bounding box around the tetradron covers. Meshes
  // often extend beyond the image, so many tetrahedra don't have any voxels in the image at all.
  //
  // ============================================================================================
  IndexType  lastIndex;
  for ( int i = 0; i < 3; i++ )
    {
    const double  lowest = std::min( std::min( p0[ i ], p1[ i ] ), std::min( p2[ i ], p3[ i ] ) );
    const double  highest = std::max( std::max( p0[ i ], p1[ i ] ), std::max( p2[ i ], p3[ i ] ) );
    m_ReferenceIndex[ i ] = this->GetFirstIndexFrom( lowest, i );
    lastIndex[ i ] = this->GetLastIndexUpTo( highest, i );
    if ( lastIndex[ i ] < m_ReferenceIndex[ i ] )
      {
      return;
      }
    }


  // ============================================================================================
  //
  // Part II: Set up the interpolation of the baricentric coordinates
  //
  // ============================================================================================

  // To figure out what the a's are for the four baricentric coordinates,
  // do the math (see class documentation)
  const double  t1 = p0[ 0 ];
  const double  t2 = p0[ 1 ];
  const double  t3 = p0[ 2 ];

  const double  a = p1[0] - p0[0];
  const double  b = p2[0] - p0[0];
  const double  c = p3[0] - p0[0];
  const double  d = p1[1] - p0[1];
  const double  e = p2[1] - p0[1];
  const double  f = p3[1] - p0[1];
  const double  g = p1[2] - p0[2];
  const double  h = p2[2] - p0[2];
  const double  i = p3[2] - p0[2];

  // M = inv( [ a b c; d e f; g h i ] )
  const double  A = ( e * i - f * h );
  const double  D = -( b * i - c * h );
  const double  G = ( b * f - c * e );
  const double  B = -(d * i - f * g );
  const double  E = ( a * i - c * g );
  const double  H = -( a * f - c * d );
  const double  C = ( d * h - e * g );
  const double  F = - (a * h - b * g );
  const double  I = ( a * e - b * d );

  const double  determinant = a * A + b * B + c * C;
  if ( determinant == 0 )
    {
    return;
    }

  // M = 1/determinant * [ A D G; B E H; C F I ]
  const double  m11 = A / determinant;
  const double  m21 = B / determinant;
  const double  m31 = C / determinant;
  const double  m12 = D / determinant;
  const double  m22 = E / determinant;
  const double  m32 = F / determinant;
  const double  m13 = G / determinant;
  const double  m23 = H / determinant;
  const double  m33 = I / determinant;

  // Baricentric coordinates in the reference voxel
  const double  YminT1 = m_ReferenceIndex[ 0 ] - t1;
  const double  YminT2 = m_ReferenceIndex[ 1 ] - t2;
  const double  YminT3 = m_ReferenceIndex[ 2 ] - t3;

  const double  pi1 = m11 * YminT1 + m12 * YminT2 + m13 * YminT3;
  const double  pi2 = m21 * YminT1 + m22 * YminT2 + m23 * YminT3;
  const double  pi3 = m31 * YminT1 + m32 * YminT2 + m33 * YminT3;
  const double  pi0 = 1.0 - pi1 - pi2 - pi3;

  m_ReferenceValues[ 0 ] = pi0;
  m_ReferenceValues[ 1 ] = pi1;
  m_ReferenceValues[ 2 ] = pi2;
  m_ReferenceValues[ 3 ] = pi3;

  m_NextRowAdditions[ 0 ] = -( m11 + m21 + m31 );
  m_NextRowAdditions[ 1 ] = m11;
  m_NextRowAdditions[ 2 ] = m21;
  m_NextRowAdditions[ 3 ] = m31;

  m_NextColumnAdditions[ 0 ] = -( m12 + m22 + m32 );
  m_NextColumnAdditions[ 1 ] = m12;
  m_NextColumnAdditions[ 2 ] = m22;
  m_NextColumnAdditions[ 3 ] = m32;

  m_NextSliceAdditions[ 0 ] = -( m13 + m23 + m33 );
  m_NextSliceAdditions[ 1 ] = m13;
  m_NextSliceAdditions[ 2 ] = m23;
  m_NextSliceAdditions[ 3 ] = m33;


  // ============================================================================================
  //
  // Part III: Go to the first voxel inside the tetrahedron
  //
  // ============================================================================================
  this->ComputeFaces( p0, p1, p2, p3 );

  m_IsAtEnd = false;
  m_LastSlice = lastIndex[ 2 ];
  m_LastScanlineOfSlice = m_BufferBegin[ 1 ] - 1;
  m_Index[ 0 ] = m_BufferBegin[ 0 ];
  m_Index[ 1 ] = m_BufferBegin[ 1 ];
  m_Index[ 2 ] = m_ReferenceIndex[ 2 ] - 1;
  this->GoToNextScanline();

}



//
//
//
template< typename TPixel >
void
TetrahedronInteriorConstIterator< TPixel >
::AddExtraLoading( const double& alpha0, const double& alpha1, const double& alpha2, const double& alpha3 )
{

  const int  loadingNumber = m_NumberOfLoadings;
  m_NumberOfLoadings++;
#ifndef USING_STATIC_ARRAY
  m_InterpolatedValues.resize( m_NumberOfLoadings );
  m_NextRowAdditions.resize( m_NumberOfLoadings );
  m_NextColumnAdditions.resize( m_NumberOfLoadings );
  m_NextSliceAdditions.resize( m_NumberOfLoadings );
  m_ReferenceValues.resize( m_NumberOfLoadings );
#endif

  m_InterpolatedValues[ loadingNumber ] = alpha0 * m_InterpolatedValues[ 0 ] +
                                          alpha1 * m_InterpolatedValues[ 1 ] +
                                          alpha2 * m_InterpolatedValues[ 2 ] +
                                          alpha3 * m_InterpolatedValues[ 3 ];

  m_ReferenceValues[ loadingNumber ] = alpha0 * m_ReferenceValues[ 0 ] +
                                       alpha1 * m_ReferenceValues[ 1 ] +
                                       alpha2 * m_ReferenceValues[ 2 ] +
                                       alpha3 * m_ReferenceValues[ 3 ];

  m_NextRowAdditions[ loadingNumber ] = alpha0 * m_NextRowAdditions[ 0 ] +
                                        alpha1 * m_NextRowAdditions[ 1 ] +
                                        alpha2 * m_NextRowAdditions[ 2 ] +
                                        alpha3 * m_NextRowAdditions[ 3 ];

  m_NextColumnAdditions[ loadingNumber ] = alpha0 * m_NextColumnAdditions[ 0 ] +
                                           alpha1 * m_NextColumnAdditions[ 1 ] +
                                           alpha2 * m_NextColumnAdditions[ 2 ] +
                                           alpha3 * m_NextColumnAdditions[ 3 ];

  m_NextSliceAdditions[ loadingNumber ] = alpha0 * m_NextSliceAdditions[ 0 ] +
                                          alpha1 * m_NextSliceAdditions[ 1 ] +
                                          alpha2 * m_NextSliceAdditions[ 2 ] +
                                          alpha3 * m_NextSliceAdditions[ 3 ];

}



//
//
//
template< typename TPixel >
TetrahedronInteriorConstIterator< TPixel >&
TetrahedronInteriorConstIterator< TPixel >
::operator++()
{

  m_Index[ 0 ]++;
  if ( m_Index[ 0 ] < m_ScanlineEnd )
    {
    m_Position++;
    for ( int loadingNumber = 0; loadingNumber < m_NumberOfLoadings; loadingNumber++ )
      {
      m_InterpolatedValues[ loadingNumber ] += m_NextRowAdditions[ loadingNumber ];
      }
    }
  else
    {
    this->GoToNextScanline();
    }

  return *this;
}



//
//
//
template< typename TPixel >
void
TetrahedronInteriorConstIterator< TPixel >
::ComputeFaces( const PointType& p0, const PointType& p1, const PointType& p2, const PointType& p3 )
{

  // Both tetrahedra sharing a face must end up computing with the vertices of that face in the
  // same order (see class documentation)
  const PointType*  vertices[ 4 ] = { &p0, &p1, &p2, &p3 };
  std::sort( vertices, vertices + 4,
             []( const PointType* p, const PointType* q )
               {
               return std::lexicographical_compare( p->Begin(), p->End(), q->Begin(), q->End() );
               } );

  // Each face lies opposite of the vertex with the same number
  const int  verticesOfFaces[ 4 ][ 3 ] = { { 1, 2, 3 }, { 0, 2, 3 }, { 0, 1, 3 }, { 0, 1, 2 } };
  for ( int faceNumber = 0; faceNumber < 4; faceNumber++ )
    {
    const PointType&  p = *( vertices[ verticesOfFaces[ faceNumber ][ 0 ] ] );
    const PointType&  q = *( vertices[ verticesOfFaces[ faceNumber ][ 1 ] ] );
    const PointType&  r = *( vertices[ verticesOfFaces[ faceNumber ][ 2 ] ] );
    const double  u[ 3 ] = { q[ 0 ] - p[ 0 ], q[ 1 ] - p[ 1 ], q[ 2 ] - p[ 2 ] };
    const double  v[ 3 ] = { r[ 0 ] - p[ 0 ], r[ 1 ] - p[ 1 ], r[ 2 ] - p[ 2 ] };
    double*  normal = m_FaceNormals[ faceNumber ];
    normal[ 0 ] = u[ 1 ] * v[ 2 ] - u[ 2 ] * v[ 1 ];
    normal[ 1 ] = u[ 2 ] * v[ 0 ] - u[ 0 ] * v[ 2 ];
    normal[ 2 ] = u[ 0 ] * v[ 1 ] - u[ 1 ] * v[ 0 ];
    for ( int i = 0; i < 3; i++ )
      {
      m_FacePoints[ faceNumber ][ i ] = p[ i ];
      }
    }

  // How far a vertex lies from the plane of its opposite face is the same number for all four
  // vertices, except that the sign alternates because of the vertex order of the faces
  const PointType&  vertex1 = *( vertices[ 1 ] );
  const double  distanceOfVertex1 = m_FaceNormals[ 1 ][ 0 ] * ( vertex1[ 0 ] - m_FacePoints[ 1 ][ 0 ] ) + 
                                    m_FaceNormals[ 1 ][ 1 ] * ( vertex1[ 1 ] - m_FacePoints[ 1 ][ 1 ] ) + 
                                    m_FaceNormals[ 1 ][ 2 ] * ( vertex1[ 2 ] - m_FacePoints[ 1 ][ 2 ] );
  const double  infinity = std::numeric_limits< double >::infinity();
  m_HasFaceParallelToScanlines = false;
  for ( int faceNumber = 0; faceNumber < 4; faceNumber++ )
    {
    const bool  hasSameSignAsVertex1 = ( faceNumber % 2 );
    m_FaceHasInsideOnPositiveSide[ faceNumber ] = ( hasSameSignAsVertex1 == ( distanceOfVertex1 > 0 ) );

    const double  normalX = m_FaceNormals[ faceNumber ][ 0 ];
    if ( normalX == 0 )
      {
      m_HasFaceParallelToScanlines = true;
      m_FaceInverseNormalsX[ faceNumber ] = 0.0;
      m_FaceLowerBounds[ faceNumber ] = -infinity;
      m_FaceUpperBounds[ faceNumber ] = infinity;
      }
    else
      {
      const bool  hasInsideOnHighSide = ( m_FaceHasInsideOnPositiveSide[ faceNumber ] == ( normalX > 0 ) );
      m_FaceInverseNormalsX[ faceNumber ] = 1.0 / normalX;
      m_FaceLowerBounds[ faceNumber ] = hasInsideOnHighSide ? 0.0 : -infinity;
      m_FaceUpperBounds[ faceNumber ] = hasInsideOnHighSide ? infinity : 0.0;
      }
    }

  const int  verticesOfEdges[ 6 ][ 2 ] = { { 0, 1 }, { 0, 2 }, { 0, 3 }, { 1, 2 }, { 1, 3 }, { 2, 3 } };
  for ( int edgeNumber = 0; edgeNumber < 6; edgeNumber++ )
    {
    const PointType&  p = *( vertices[ verticesOfEdges[ edgeNumber ][ 0 ] ] );
    const PointType&  q = *( vertices[ verticesOfEdges[ edgeNumber ][ 1 ] ] );
    m_EdgeYs[ edgeNumber ] = p[ 1 ];
    m_EdgeZs[ edgeNumber ] = p[ 2 ];
    m_EdgeSlopes[ edgeNumber ] = ( q[ 2 ] != p[ 2 ] ) ? ( q[ 1 ] - p[ 1 ] ) / ( q[ 2 ] - p[ 2 ] ) : 0.0;
    m_EdgeLowerZs[ edgeNumber ] = std::min( p[ 2 ], q[ 2 ] );
    m_EdgeUpperZs[ edgeNumber ] = std::max( p[ 2 ], q[ 2 ] );
    }

}



//
//
//
template< typename TPixel >
void
TetrahedronInteriorConstIterator< TPixel >
::GoToNextScanline()
{

  m_Index[ 1 ]++;
  while ( true )
    {
    while ( m_Index[ 1 ] > m_LastScanlineOfSlice )
      {
      if ( m_Index[ 2 ] >= m_LastSlice )
        {
        m_IsAtEnd = true;
        return;
        }
      m_Index[ 2 ]++;
      this->FindScanlinesOfSlice();
      }

    if ( this->FindVoxelsOfScanline() )
      {
      break;
      }
    m_Index[ 1 ]++;
    }

  m_Position = m_Buffer + ( m_Index[ 0 ] - m_BufferBegin[ 0 ] )
                        + ( m_Index[ 1 ] - m_BufferBegin[ 1 ] ) * m_OffsetTable[ 1 ]
                        + ( m_Index[ 2 ] - m_BufferBegin[ 2 ] ) * m_OffsetTable[ 2 ];

  // Interpolating from the same reference voxel for every scanline keeps rounding errors from
  // accumulating across the tetrahedron
  const double  numberOfRows = m_Index[ 0 ] - m_ReferenceIndex[ 0 ];
  const double  numberOfColumns = m_Index[ 1 ] - m_ReferenceIndex[ 1 ];
  const double  numberOfSlices = m_Index[ 2 ] - m_ReferenceIndex[ 2 ];
  for ( int loadingNumber = 0; loadingNumber < m_NumberOfLoadings; loadingNumber++ )
    {
    m_InterpolatedValues[ loadingNumber ] = m_ReferenceValues[ loadingNumber ] +
                                            numberOfRows * m_NextRowAdditions[ loadingNumber ] +
                                            numberOfColumns * m_NextColumnAdditions[ loadingNumber ] +
                                            numberOfSlices * m_NextSliceAdditions[ loadingNumber ];
    }

}



//
//
//
template< typename TPixel >
void
TetrahedronInteriorConstIterator< TPixel >
::FindScanlinesOfSlice()
{

  const double  z = m_Index[ 2 ];
  for ( int faceNumber = 0; faceNumber < 4; faceNumber++ )
    {
    m_FaceDistancesOfSlice[ faceNumber ] = m_FaceNormals[ faceNumber ][ 2 ] * ( z - m_FacePoints[ faceNumber ][ 2 ] );
    }

  // The slice cuts a polygon out of the tetrahedron, with corners where it crosses the edges
  double  lowestY = std::numeric_limits< double >::infinity();
  double  highestY = -std::numeric_limits< double >::infinity();
  for ( int edgeNumber = 0; edgeNumber < 6; edgeNumber++ )
    {
    if ( ( z >= m_EdgeLowerZs[ edgeNumber ] ) && ( z <= m_EdgeUpperZs[ edgeNumber ] ) )
      {
      const double  y = m_EdgeYs[ edgeNumber ] + ( z - m_EdgeZs[ edgeNumber ] ) * m_EdgeSlopes[ edgeNumber ];
      lowestY = std::min( lowestY, y );
      highestY = std::max( highestY, y );
      }
    }

  // Only the test on the voxels of a scanline is one that neighboring tetrahedra agree on exactly,
  // so leave the decision about scanlines that are close to the polygon to that test
  const double  margin = 1e-6;
  m_Index[ 1 ] = this->GetFirstIndexFrom( lowestY - margin, 1 );
  m_LastScanlineOfSlice = this->GetLastIndexUpTo( highestY + margin, 1 );

}



//
//
//
template< typename TPixel >
bool
TetrahedronInteriorConstIterator< TPixel >
::FindVoxelsOfScanline()
{

  const double  y = m_Index[ 1 ];
  double  distances[ 4 ];
  double  lowest = m_BufferBegin[ 0 ];
  double  highest = m_BufferEnd[ 0 ];
  for ( int faceNumber = 0; faceNumber < 4; faceNumber++ )
    {
    distances[ faceNumber ] = m_FaceNormals[ faceNumber ][ 1 ] * ( y - m_FacePoints[ faceNumber ][ 1 ] ) + 
                              m_FaceDistancesOfSlice[ faceNumber ];
    const double  crossing = m_FacePoints[ faceNumber ][ 0 ] - distances[ faceNumber ] * m_FaceInverseNormalsX[ faceNumber ];
    lowest = std::max( lowest, crossing + m_FaceLowerBounds[ faceNumber ] );
    highest = std::min( highest, crossing + m_FaceUpperBounds[ faceNumber ] );
    }

  // A voxel lying exactly on a face belongs to the tetrahedron with higher x coordinates
  const double  begin = std::ceil( lowest );
  const double  end = std::ceil( highest );
  if ( !( begin < end ) )
    {
    return false;
    }

  if ( m_HasFaceParallelToScanlines )
    {
    for ( int faceNumber = 0; faceNumber < 4; faceNumber++ )
      {
      const double*  normal = m_FaceNormals[ faceNumber ];
      if ( normal[ 0 ] != 0 )
        {
        continue;
        }

      // A scanline lying exactly in a face belongs to the tetrahedron the normal points to
      double  side = distances[ faceNumber ];
      if ( side == 0 )
        {
        side = ( normal[ 1 ] != 0 ) ? normal[ 1 ] : normal[ 2 ];
        }
      if ( ( side > 0 ) != m_FaceHasInsideOnPositiveSide[ faceNumber ] )
        {
        return false;
        }
      }
    }

  m_Index[ 0 ] = static_cast< IndexValueType >( begin );
  m_ScanlineEnd = static_cast< IndexValueType >( end );
  return true;

}



//
//
//
template< typename TPixel >
typename TetrahedronInteriorConstIterator< TPixel >::IndexValueType
TetrahedronInteriorConstIterator< TPixel >
::GetFirstIndexFrom( double position, int axis ) const
{

  if ( !( position > m_BufferBegin[ axis ] ) )
    {
    return m_BufferBegin[ axis ];
    }
  if ( position > m_BufferEnd[ axis ] )
    {
    return m_BufferEnd[ axis ];
    }
  return static_cast< IndexValueType >( std::ceil( position ) );

}



//
//
//
template< typename TPixel >
typename TetrahedronInteriorConstIterator< TPixel >::IndexValueType
TetrahedronInteriorConstIterator< TPixel >
::GetLastIndexUpTo( double position, int axis ) const
{

  if ( !( position < m_BufferEnd[ axis ] - 1 ) )
    {
    return m_BufferEnd[ axis ] - 1;
    }
  if ( position < m_BufferBegin[ axis ] - 1 )
    {
    return m_BufferBegin[ axis ] - 1;
    }
  return static_cast< IndexValueType >( std::floor( position ) );

}


} // end namespace kvl

#endif
