#ifndef GEMS_PYKVLMESH_H_H
#define GEMS_PYKVLMESH_H_H

#include <string>
#include <vector>
#include "kvlAtlasMeshCollection.h"
#include "kvlVoxelSelection.h"
#include "pyKvlMixture.h"
#include "pyKvlNumpy.h"
#include "pyKvlTransform.h"

using MeshPointer = kvl::AtlasMesh::ConstPointer;

class KvlMesh {

public:
    // Python accessible
    NumpyArray<double> GetPointSet() const;
    void SetPointSet(const Matrix &source);
    NumpyArray<double> GetAlphas() const;
    void SetAlphas(const nb::object &source);
    void Scale(const std::vector<double> &scaling);
    NumpyArray<uint16_t> RasterizeMesh(const std::vector<size_t> &size, int classNumber=-1);
    KvlSparsePriors *RasterizePriors(const kvl::VoxelSelection &voxels);
    template <typename TValue>
    NumpyArray<TValue> RasterizeValues(std::vector<size_t> size, const nb::ndarray<const TValue, nb::c_contig> &values);
    KvlMesh* GetSubmesh( const nb::ndarray<bool, nb::ndim<1>> &mask );

    // C++ Only
    explicit KvlMesh(const MeshPointer &aMesh) : mesh(aMesh) {}
    MeshPointer mesh;
};

class KvlMeshCollection {
    kvl::AtlasMeshCollection::Pointer meshCollection = kvl::AtlasMeshCollection::New();
public:
    // Python accessible
    void Read(const std::string &meshCollectionFileName);
    void Write(const std::string &meshCollectionFileName);
    double GetK() const;
    void SetK(double k);
    KvlMesh* GetReferenceMesh();
    void Transform(const KvlTransform &transform);
};

kvl::AtlasMesh::PointsContainer::Pointer PointsFromNumpy(const Matrix &source);

#endif //GEMS_PYKVLMESH_H_H
