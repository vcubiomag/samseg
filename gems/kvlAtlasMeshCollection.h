#ifndef __kvlAtlasMeshCollection_h
#define __kvlAtlasMeshCollection_h

#include "kvlAtlasMesh.h"
#include "itkAffineTransform.h"



namespace kvl
{


class AtlasMeshCollection: public itk::Object
{
public :
  
  /** Standard class typedefs */
  typedef AtlasMeshCollection  Self;
  typedef itk::Object  Superclass;
  typedef itk::SmartPointer< Self >  Pointer;
  typedef itk::SmartPointer< const Self >  ConstPointer;

  /** Method for creation through the object factory. */
  itkNewMacro( Self );

  /** Run-time type information (and related methods). */
  itkTypeMacro( AtlasMeshCollection, itk::Object );
  
  // Some typedefs
  typedef AtlasMesh::PointsContainer  PointsContainerType;
  typedef AtlasMesh::PointDataContainer  PointDataContainerType;
  typedef AtlasMesh::CellsContainer  CellsContainerType;
  typedef AtlasMesh::CellDataContainer  CellDataContainerType;

  //
  CellsContainerType*  GetCells()
    { return m_Cells; }

  //
  void SetK( double K )
    { m_K = K; m_ReferenceTetrahedronInfos = 0; m_Meshes.clear(); }
  float GetK() const
    { return m_K; }

  //
  const CellDataContainerType*  GetReferenceTetrahedronInfos() const;

  //
  unsigned int GetNumberOfMeshes() const
    { return static_cast< unsigned int >( m_Positions.size() ); }
    
  //
  AtlasMesh::ConstPointer  GetReferenceMesh() const;
  
  
  // Write out to file
  bool Write( const char* fileName ) const;
  
  // Read from file
  bool Read( const char* fileName );
  
  
  //
  typedef  itk::AffineTransform< double, 3 >  TransformType;
  void  Transform( int meshNumber, const TransformType* transform );

protected :
  // Constructor
  AtlasMeshCollection();
  
  // Destructor
  virtual ~AtlasMeshCollection();
  
  // Print
  void PrintSelf( std::ostream& os, itk::Indent indent ) const override;

private :
  AtlasMeshCollection(const Self&); //purposely not implemented
  void operator=(const Self&); //purposely not implemented

  // Data members
  // PointParameters have Alpha vector and flags to indicate whether 
  //  point can move in a given direction (see kvlAtlasMesh.h)
  PointDataContainerType::Pointer  m_PointParameters;

  // Vector of pointers to point containers, one for each mesh
  std::vector< PointsContainerType::Pointer >  m_Positions;

  CellsContainerType::Pointer  m_Cells; // m_Cells = mesh->GetCells();
  PointsContainerType::Pointer m_ReferencePosition; //m_ReferencePosition = mesh->GetPoints();
  double  m_K; // stiffness, applies to all meshes

  // This struct has info about the volume of a given tetrahron as well 
  // as matrix info. See kvlAtlasMesh.h
  mutable CellDataContainerType::Pointer  m_ReferenceTetrahedronInfos; // Cached

  mutable std::vector< AtlasMesh::Pointer >  m_Meshes;  // Cached

};



} // end namespace kvl


#endif
