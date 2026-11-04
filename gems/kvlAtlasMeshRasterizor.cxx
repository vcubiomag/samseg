#include "kvlAtlasMeshRasterizor.h"

#include <itkMultiThreaderBase.h>
#include <mutex>
static std::mutex rasterizorMutex;




namespace kvl
{

//
//
//
AtlasMeshRasterizor
::AtlasMeshRasterizor()
{
  m_NumberOfThreads = itk::MultiThreaderBase::GetGlobalDefaultNumberOfThreads();
}



//
//
//
void
AtlasMeshRasterizor
::Rasterize( const AtlasMesh* mesh )
{

  // Fill in the data structure to pass on to the threads
  ThreadStruct  str;
  str.m_Rasterizor = this;
  str.m_Mesh = mesh;
  for ( AtlasMesh::CellsContainer::ConstIterator  cellIt = mesh->GetCells()->Begin();
        cellIt != mesh->GetCells()->End(); ++cellIt )
    {
    if ( cellIt.Value()->GetType() == AtlasMesh::CellType::TETRAHEDRON_CELL )
      {
      str.m_TetrahedronIds.push_back( cellIt.Index() );
      //str.m_TetrahedronIds.insert( cellIt.Index() );
      }
    }

  // Set up the multithreader
  itk::MultiThreaderBase::Pointer  threader = itk::MultiThreaderBase::New();
  threader->SetNumberOfWorkUnits( this->GetNumberOfThreads() );
  threader->SetSingleMethod( this->ThreaderCallback, &str );

  // Let the beast go
  threader->SingleMethodExecute();

  
}




//
//
//
itk::ITK_THREAD_RETURN_TYPE
AtlasMeshRasterizor
::ThreaderCallback( void *arg )
{

  // Retrieve the input arguments
  const int  threadNumber = ((itk::MultiThreaderBase::WorkUnitInfo *)(arg))->WorkUnitID;
  const int  numberOfThreads = ((itk::MultiThreaderBase::WorkUnitInfo *)(arg))->NumberOfWorkUnits;
  ThreadStruct*  str = (ThreadStruct *)(((itk::MultiThreaderBase::WorkUnitInfo *)(arg))->UserData);

  
  // Compute up-front which tetrahedra this thread should be responsible for. This isn't a 
  // particularly good way of load-balancing, but it does allow us to get the exact same
  // round-off errors (by adding many floating-point contributions) every single time we
  // repeat the same computation on the same computer with the same number of threads.
  const int  numberOfTetrahedra = str->m_TetrahedronIds.size();
  // Rasterize all tetrahedra assigned to this thread  
  for ( int tetrahedronNumber = threadNumber; 
        tetrahedronNumber < numberOfTetrahedra; 
        tetrahedronNumber += numberOfThreads )
    {
    if ( !str->m_Rasterizor->RasterizeTetrahedron( str->m_Mesh, 
                                                   str->m_TetrahedronIds[ tetrahedronNumber ],
                                                   threadNumber ) )
      {
      // Something wrong with this tetrahedron; abort at least this thread
      break;
      }  
      
    }
    
  
  return itk::ITK_THREAD_RETURN_DEFAULT_VALUE;
}





} // end namespace kvl

