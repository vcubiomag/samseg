#ifndef __kvlAtlasMeshCollection_h
#define __kvlAtlasMeshCollection_h

#include <array>
#include <cstdint>
#include <vector>

#include "itkAffineTransform.h"
#include "kvlAtlasMesh.h"

namespace kvl
{

class AtlasMeshCollection: public itk::Object
{
public :
  using Self = AtlasMeshCollection;
  using Superclass = itk::Object;
  using Pointer = itk::SmartPointer< Self >;
  using ConstPointer = itk::SmartPointer< const Self >;

  itkNewMacro( Self );
  itkOverrideGetNameOfClassMacro(AtlasMeshCollection);

  using PointsContainerType = AtlasMesh::PointsContainer;
  using PointDataContainerType = AtlasMesh::PointDataContainer;
  using CellsContainerType = AtlasMesh::CellsContainer;
  using CellDataContainerType = AtlasMesh::CellDataContainer;
  using TransformType = itk::AffineTransform< double, 3 >;

  CellsContainerType* GetCells()
    { return m_Cells; }

  void SetK( double K )
    { m_K = K; m_ReferenceTetrahedronInfos = nullptr; }
  double GetK() const
    { return m_K; }

  const CellDataContainerType* GetReferenceTetrahedronInfos() const;

  unsigned int GetNumberOfMeshes() const
    { return static_cast< unsigned int >( m_Positions.size() ); }

  AtlasMesh::ConstPointer GetReferenceMesh() const;

  bool Write( const char* fileName ) const;
  bool Read( const char* fileName );

  void Transform( int meshNumber, const TransformType* transform );

protected :
  AtlasMeshCollection() = default;
  ~AtlasMeshCollection() override;

private :
  void ReleaseCells();

  ITK_DISALLOW_COPY_AND_MOVE(AtlasMeshCollection);

  PointDataContainerType::Pointer  m_PointParameters;
  std::vector< PointsContainerType::Pointer >  m_Positions;
  CellsContainerType::Pointer  m_Cells;
  PointsContainerType::Pointer  m_ReferencePosition;
  double  m_K = 10;

  // Atlas files also hold vertices, lines and triangles, indexed here by their number of points minus one. Only the
  // tetrahedra are ever used, which are a small minority: the others only need to survive writing the collection again.
  std::array< std::vector< std::uint32_t >, 3 >  m_LowerDimensionalCells;

  mutable CellDataContainerType::Pointer  m_ReferenceTetrahedronInfos;
};

} // end namespace kvl

#endif
