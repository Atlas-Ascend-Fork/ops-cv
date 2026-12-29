# Voxelization

English | [简体中文](./README.md)

## Product Support

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

Operator function: the Voxelization operator divides 3D point clouds into a voxel grid according to the voxel size, and outputs the points of each voxel, the voxel coordinates, the number of points per voxel, and the number of valid voxels. The operator runs on the AI CPU and is semantically consistent with the mmcv Voxelization operator.

## Parameter Description

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output/Attr</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>points</td>
      <td>Input</td>
      <td>A 2D tensor of shape [M, C]. The first 3 columns are the x, y, z coordinates of a point, and the remaining columns are extra features.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>voxel_size</td>
      <td>Input</td>
      <td>A 1D tensor of shape [3], the voxel size along the x, y and z dimensions.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>coors_range</td>
      <td>Input</td>
      <td>A 1D tensor of shape [6]: xmin, ymin, zmin, xmax, ymax, zmax, which define the range of the voxel grid.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>voxels</td>
      <td>Output</td>
      <td>A 3D tensor of shape [M, max_points, C]. The i-th slice holds the points of the i-th voxel; unfilled positions keep the initial values of the caller buffer.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>coors</td>
      <td>Output</td>
      <td>A 2D tensor of shape [M, 3]. Each row contains the z, y, x coordinates of a voxel.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_points_per_voxel</td>
      <td>Output</td>
      <td>A 1D tensor of shape [M], the number of points in each voxel.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>voxel_num</td>
      <td>Output</td>
      <td>A 1D tensor of shape [1], the number of valid voxels.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max_points</td>
      <td>Attr</td>
      <td>Maximum number of points stored in one voxel, default 35. -1 means no limit.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>max_voxels</td>
      <td>Attr</td>
      <td>Maximum number of voxels to create, default 20000. -1 means no limit.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>deterministic</td>
      <td>Attr</td>
      <td>Whether to use the deterministic branch, default true. Only true is supported currently.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- The input points must be a 2D tensor, and the three inputs must have the same data type. voxel_size must contain at least 3 elements, coors_range must contain at least 6 elements, and points must have at least 3 features.
- Each element of voxel_size must be positive, the maximum of coors_range must be greater than the corresponding minimum, and the total grid size must not exceed 2147483647; otherwise the operator returns a parameter error.
- Points outside coors_range are discarded.
- Voxels are numbered in point order; no new voxel is created after max_voxels is reached, and at most max_points points are written into one voxel, with no limit when max_points is -1.
- Dynamic shape is supported on the first dimension (M).
- Buffers of the outputs voxels, coors and num_points_per_voxel are allocated by the caller as [M, max_points, C], [M, 3] and [M]; their capacity must cover the number of voxels and points that max_voxels and max_points allow to be written.
- The operator first clears num_points_per_voxel to 0 and then writes the data of the voxels actually created; the unwritten regions of voxels and coors keep the initial values of the caller buffer.

## Invocation Description

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph mode invocation | [test_geir_voxelization](./examples/test_geir_voxelization.cpp)   | Call the Voxelization operator by building a graph through [operator IR](./op_graph/voxelization_proto.h). |
