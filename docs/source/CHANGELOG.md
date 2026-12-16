# Change Log
All notable changes to treillis will be documented in this file.
 
The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

## [1.5] - 2026 December version

### Fixed

- Improved some of the display functions for cleaner view, alpha control and other few details
- Fixed the nodes appearance in fast display so that they would not be humongus when the lattice is small
- Fixed an issue in mechanics where the elements would create an empty save file when memory was 'off'
- Fixed the Perlin mapping so that there isn't an error with the lattice size anymore
- Fixed an issue in random close packing where the element duplication would give back several indices where only one was needed
- Generates ball shaped domain in domain of given radius rather than domain of given diameter
- Solved issues with the density calculation which was not done properly and summed over the nodes and instead would give an array or an error
- Solved an issue in the geometrical density calculation where all nodes where counted as many times as there are nodes in the lattice, giving densities over 1
- Sorted elements in the second dimension of the array so that in (a, b), a<b for convenience in treatment, at Lattice initialization for all lattices

### Added

- Added a description of the pre-made lattices in the docs
- Added description for the isolate function to the docs

### To-Do

- Fix the issue with flat_bound where elements are cutting one another after flattening
- Fix the issue with add_element where the function is not doing what I am saying it should do

## [1.4.3] - 2026-11-02
 
Bugfixes 

### Fixed

- Fixd the swelling of tiny faces when making the "easy" Voronoi so that it stops breaking the lattice when it gets very large

### To-Do (still)

- simplify installation by doing a deep-dive in conda recipes and making one that works from the get-go
- add tomography-like visualization in 3D
- convince colleagues and students to learn Python and git so that I am not the only one maintaining this repo anymore
- add a change_box method to lattices to keep behavior consistent when flattening the boundaries instead of having to update all related parameters by hand
- would be great if I could find a way to encode them properly in some CAD software to play with and print without intersecting faces
- [major] update `fast_display` to the latest Datoviz OR Vispy when stable
 
## [1.4.2] - 2026-10
 
Trying to fix some bugs that impact cross-OS reproducibility and overall lattice generation.
 
### Added

- Added this changelog, sorry for not doing it earlier, and I can't guarantee I will update it consistantly!
- Added `tbb` to the environment.yml so that numba will work reproducibly between Windows and Unix systems 
 
### Changed


### Fixed

- array beam sections should not raise a syntax error anymore when manipulating the lattices

### To-Do

- simplify installation by doing a deep-dive in conda recipes and making one that works from the get-go
- add tomography-like visualization in 3D
- convince colleagues and students to learn Python and git so that I am not the only one maintaining this repo anymore
- add a change_box method to lattices to keep behavior consistent when flattening the boundaries instead of having to update all related parameters by hand
- would be great if I could find a way to encode them properly in some CAD software to play with and print without intersecting faces
- [major] update `fast_display` to the latest Datoviz OR Vispy when stable