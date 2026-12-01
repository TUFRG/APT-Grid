#!/bin/bash

# by Adekola Adeyemi, Oct. 2026
# generalized by Jeff Defoe

set -e

outputDir="$(cd "${AG_OUTPUT_DIR:-../outputData}" && pwd)"
templateDir="${AG_TEMPLATE_DIR:-../template}"
export outputDir templateDir

passages=$(ls -d "$outputDir"/passage[0-9]* | wc -l)
passagem1=$((passages - 1))
passagem2=$((passages - 2))

build_passage_mesh() {
	set -e
	i="$1"
	echo "Creating mesh for passage$i ..."
	mkdir -p passage$i
	cp -r "$templateDir"/* passage$i/
	cd passage$i
	cp "$outputDir"/passage$i/*.stl constant/geometry/
	cp "$outputDir"/passage$i/passageParameters system/
	./geomUpdate.sh
	sed -i "s/pCyclic/pCyclic$i/" system/blockMeshDict
	sed -i "s/nCyclic/nCyclic$i/" system/blockMeshDict
	blockMesh
	checkMesh
}
export -f build_passage_mesh

echo 'Creating meshes for each passage...'
seq 0 "$passagem1" | xargs -P "${AG_MAX_CORES:-$(nproc)}" -I {} bash -c 'build_passage_mesh "$@"' _ {}
echo 'All passage meshes created!'
echo ' '
cd passage0
./writeToleranceDict.sh
cd ..
echo 'Merging and stitching passage meshes together...'
for j in $(seq 0 "$passagem2"); do
	echo "Merging passage$j to passage0 ...";
	mergeMeshes passage0 passage$((j+1)) -overwrite;
	cd passage0
	rm -rf 0
	echo 'Stitching overlapping patches...'
	stitchMesh -toleranceDict toleranceDict -overwrite pCyclic$j nCyclic$((j+1));
	rm -rf 0
	cd ..
done
cd passage0
stitchMesh -toleranceDict toleranceDict -overwrite pCyclic$passagem1 nCyclic0
rm -rf 0
createPatch -overwrite
cd ..
rm -rf fullAnnulus
mv passage0 fullAnnulus

