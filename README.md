
## Structure
<pre> cuperpy/ # Top-level project folder (root of repo) 
    ├── cuperpy/ # Python package module (`import cuperpy`) 
    │   ├── __init__.py # Package initializer 
    │   ├── filtration.py # Assign filtration values to vertices, edges, and squares (lower-star) 
    │   ├── complex.py # Construct cubical complex and build boundary matrices 
    │   ├── diagrams.py # Format and process persistence diagrams 
    │   ├── utils.py # Shared utility functions 
    │   └── reduction/ # CUDA/C++ backend for matrix reduction (optional)   
    │       ├── __init__.py # Marks reduction as a subpackage  
    │       ├── reduction_cuda.cu # CUDA kernel source for matrix reduction 
    │       ├── cuda_backend.cpp # C++ interface to expose CUDA to Python 
    │       └── setup.py # Build script for compiling the CUDA extension 
    ├── tests/ 
    │   └── test_pipeline.py # Simple test script for end-to-end filtration logic 
    ├── requirements.txt # Python dependencies (torch, numpy, etc.) 
    ├── setup.py # Python package installer script 
    └── README.md # Project overview and usage instructions </pre>