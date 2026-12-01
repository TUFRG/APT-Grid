#!/bin/bash

sed -i "/^pointMergeTol/ s/pointMergeTol .*/pointMergeTol ${AG_POINT_MERGE_TOL:-0.7};/" constant/toleranceDict
sed -i "/^edgeMergeTol/ s/edgeMergeTol .*/edgeMergeTol ${AG_EDGE_MERGE_TOL:-0.00006};/" constant/toleranceDict
sed -i "/^integralAdjTol/ s/integralAdjTol .*/integralAdjTol ${AG_INTEGRAL_ADJ_TOL:-0.9};/" constant/toleranceDict
sed -i "/^nFacesPerSlaveEdge/ s/nFacesPerSlaveEdge .*/nFacesPerSlaveEdge ${AG_N_FACES_PER_SLAVE_EDGE:-5};/" constant/toleranceDict
sed -i "/^edgeFaceEscapeLimit/ s/edgeFaceEscapeLimit .*/edgeFaceEscapeLimit ${AG_EDGE_FACE_ESCAPE_LIMIT:-10};/" constant/toleranceDict
sed -i "/^edgeMasterCatchFraction/ s/edgeMasterCatchFraction .*/edgeMasterCatchFraction ${AG_EDGE_MASTER_CATCH_FRACTION:-0.4};/" constant/toleranceDict
sed -i "/^edgeCoPlanarTol/ s/edgeCoPlanarTol .*/edgeCoPlanarTol ${AG_EDGE_CO_PLANAR_TOL:-0.8};/" constant/toleranceDict
sed -i "/^edgeEndCutoffTol/ s/edgeEndCutoffTol .*/edgeEndCutoffTol ${AG_EDGE_END_CUTOFF_TOL:-0.0001};/" constant/toleranceDict
