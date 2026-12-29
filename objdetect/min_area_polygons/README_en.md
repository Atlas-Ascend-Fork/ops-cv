# MinAreaPolygons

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

Operator function: the MinAreaPolygons operator computes the minimum-area enclosing rotated rectangle for each point set made of 9 2D points, and outputs the coordinates of the 4 rectangle corners. The operator runs on the AI CPU.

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
      <td>pointsets</td>
      <td>Input</td>
      <td>A 2D tensor of shape [N, 18]. Each row is one point set consisting of 9 points stored back to back, with the x and y coordinates of a point adjacent to each other.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>polygons</td>
      <td>Output</td>
      <td>A 2D tensor of shape [N, 8]. Each row is the minimum-area enclosing rotated rectangle of one point set, containing the x and y coordinates of 4 corners in order. The corners are (xmax, ymin), (xmin, ymin), (xmin, ymax), (xmax, ymax) in the local rectangle coordinates, rotated back to the original coordinates.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- The input pointsets must be a 2D tensor, and the second dimension is fixed to 18.
- The data type of the output polygons must be the same as that of the input pointsets.
- The order of points inside a point set is arbitrary; the operator computes the convex hull first and then the minimum enclosing rectangle.
- Dynamic shape is supported on the first dimension (N).

## Invocation Description

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph mode invocation | [test_geir_min_area_polygons](./examples/test_geir_min_area_polygons.cpp)   | Call the MinAreaPolygons operator by building a graph through [operator IR](./op_graph/min_area_polygons_proto.h). |
