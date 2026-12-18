# Base image with PyTorch and CUDA support pre-installed. Python 3.12 (Zeit needs 3.11 or
# newer); CUDA 12.6 runs on the drivers of most clusters. The runtime image, not the devel one:
# nothing here compiles CUDA code, and the devel image (~15 GB compressed) does not fit on a
# GitHub runner's disk.
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

# Set working directory
WORKDIR /app

# Install system dependencies for building the Rust core (a C linker) and GDAL (rasterio)
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    build-essential \
    cmake \
    gdal-bin \
    libgdal-dev \
    git \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Rust toolchain (stable) to build zeit's compiled core
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

# The image's Python is Ubuntu 24.04's (PEP 668: "externally managed"), with PyTorch installed into
# it by pip under /usr/local; the packages below go there too.
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Update pip
RUN pip install --upgrade pip

# Copy the entire project
COPY . .

# Install JupyterLab for interactive data science
RUN pip install jupyterlab

# Install the package in editable mode (compiles the Rust core), with zeit.ai's extra
RUN pip install -e ".[ai]"

# Expose Jupyter port for interactive sessions
EXPOSE 8888

# Default command: start a Jupyter server
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
