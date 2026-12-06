# Installing FSD

FSD (Fast Stokesian Dynamics) is a GPU solver for overdamped particle
simulations. It is a plugin for HOOMD-blue, so the order is:

1. Build and install HOOMD-blue.
2. Build FSD against that HOOMD installation.
3. Check that it works.

Both are built from source with cmake. Set aside some time for the first time.

Everything below assumes you install into `$HOME/codes/hoomd-blue`. If you use a
different directory, change it consistently in every command.

## What you need first

* cuda (recommend 12.9)

* gcc (needs to be a version your CUDA release accepts as a host compiler, e.g. 12)

* python, with numpy and pybind11 (this guide assumes python3.12, see below)

* openblas and lapacke (FSD calls `LAPACKE_sstedc` for the Lanczos square root in the Brownian code)

* libquadmath (FSD builds its far-field Ewald table in `__float128`, once at startup. Comes with GCC.)

* CUSP, a header-only sparse library (FSD uses its GMRES solver). Use the current version from GitHub; older releases do not build with CUDA 11 and later.

Appendix A has instructions for installing these.

## Step 1: HOOMD-blue

```bash
cd $HOME/codes
git clone --recursive https://github.com/glotzerlab/hoomd-blue.git
cd hoomd-blue
git checkout v5.4.0            # the version FSD is tested with
git submodule update --init --recursive

mkdir build && cd build

cmake .. \
-DCMAKE_INSTALL_PREFIX=$HOME/codes/hoomd-blue/lib/python \
-DCMAKE_BUILD_TYPE=Release \
-DCMAKE_C_COMPILER=/usr/local/gcc/bin/gcc \
-DCMAKE_CXX_COMPILER=/usr/local/gcc/bin/g++ \
-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
-DCMAKE_CUDA_HOST_COMPILER=/usr/local/gcc/bin/gcc \
-DCMAKE_INSTALL_RPATH="/usr/local/gcc/lib64;/usr/local/cuda/lib64" \
-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
-DPython_EXECUTABLE=/usr/local/bin/python3.12 \
-Dpybind11_DIR=$(python3.12 -m pybind11 --cmakedir) \
-DENABLE_GPU=ON \
-DHOOMD_LONGREAL_SIZE=32 \
-DCUDA_ARCH_LIST="86" \
-DBUILD_SHARED_LIBS=ON \
-DBUILD_METAL=OFF \
-DBUILD_MPCD=OFF \
-DCMAKE_CXX_VISIBILITY_PRESET=default \
-DCMAKE_VISIBILITY_INLINES_HIDDEN=OFF \
-DCMAKE_C_FLAGS=-march=native \
-DCMAKE_CXX_FLAGS=-march=native \
-DCMAKE_CUDA_FLAGS="-use_fast_math" \
-Wno-dev

make -j$(nproc) install
```

If something goes wrong, `make clean && make VERBOSE=1` shows the actual
compiler commands.

**What the less obvious flags do:**

* `HOOMD_LONGREAL_SIZE=32` makes HOOMD's `Scalar` type a 32-bit float.
  **FSD is written for single precision and expects this.** In older HOOMD this
  same setting was called `SINGLE_PRECISION=ON`.

* `CUDA_ARCH_LIST` is your GPU's compute capability without the dot. `86` is
  only an example. **Set it for your card** — see
  "Things you might need to change" below.

* `Python_EXECUTABLE` — note the capital `P`. HOOMD switched from
  `PYTHON_EXECUTABLE` to `Python_EXECUTABLE` at version 4.6. Using the old
  spelling on a new HOOMD silently does nothing, and cmake may then pick the
  wrong Python.

* `BUILD_MPCD=OFF` and `BUILD_METAL=OFF` skip HOOMD components FSD does not use.
  MPCD in particular can fail to build; turning it off avoids the problem.

* The visibility flags let the plugin see HOOMD's symbols at link time.

* `-march=native` optimises for this exact CPU. The resulting binary may crash
  on a machine with a different CPU, so drop it if you share the build.

* `-use_fast_math` trades accuracy for speed: it flushes denormals to zero and
  uses approximate division and square root. **This changes your numerical
  results, not just the runtime.** It is here because FSD has been developed and
  tested with it.

Finally, tell Python where HOOMD is. Put this in your `.bashrc`:

```bash
export PYTHONPATH=$HOME/codes/hoomd-blue/lib/python
```

Check it before continuing:

```bash
python3.12 -c "import hoomd; print(hoomd.version.version)"
```

## Step 2: FSD

Same idea, but pointed at the HOOMD you just installed.

```bash
cd $HOME/codes
git clone https://github.com/GeZhouyang/FSD.git
cd FSD
mkdir build && cd build

cmake .. \
-DCMAKE_INSTALL_PREFIX=$HOME/codes/hoomd-blue/lib/python/hoomd \
-DCMAKE_PREFIX_PATH=$HOME/codes/hoomd-blue/lib/python/lib/cmake/hoomd \
-DCMAKE_BUILD_TYPE=Release \
-DCMAKE_C_COMPILER=/usr/local/gcc/bin/gcc \
-DCMAKE_CXX_COMPILER=/usr/local/gcc/bin/g++ \
-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
-DCMAKE_CUDA_HOST_COMPILER=/usr/local/gcc/bin/gcc \
-DCMAKE_INSTALL_RPATH="/usr/local/gcc/lib64;/usr/local/cuda/lib64" \
-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
-DPython_EXECUTABLE=/usr/local/bin/python3.12 \
-Dpybind11_DIR=$(python3.12 -m pybind11 --cmakedir) \
-DHOOMD_LONGREAL_SIZE=32 \
-DCBLAS_LIBRARIES=/usr/lib/x86_64-linux-gnu/libopenblas.so \
-DCMAKE_C_FLAGS=-march=native \
-DCMAKE_CXX_FLAGS=-march=native \
-DCMAKE_CUDA_FLAGS="-use_fast_math" \
-Wno-dev

make -j$(nproc) install
```

Two CMake files are involved. The top-level `CMakeLists.txt` finds the
installed HOOMD (through `CMAKE_PREFIX_PATH`) and sets where the plugin goes;
`source/CMakeLists.txt` builds the plugin itself. With the install prefix above,
the plugin goes into HOOMD's package folder as `hoomd/PSEv3`, which is why
Python imports it as `hoomd.PSEv3`.

**One FSD-specific flag:**

* `CBLAS_LIBRARIES` points straight at openblas. On Ubuntu 24.04 the `cblas`
  and `lapacke` packages conflict — installing one removes the other. openblas
  contains both, just under a different library name, so overriding the path
  here sidesteps the whole problem.

Use the same `-march=native` and `-use_fast_math` as you used for HOOMD.

## Step 3: check it worked

```bash
python3.12 -c "import hoomd, hoomd.PSEv3; print('ok')"
```

If that prints `ok`, the plugin is installed and importable. Congrats!

You can run simulations from any folder: Python finds HOOMD, and the plugin
inside it, through `PYTHONPATH`. The FSD source and build folders are not needed
at run time. Running `make install` again (for example after updating FSD)
replaces the installed plugin.

## Things you might need to change

The commands above assume one particular setup. Check each one.

**1. GPU architecture.** Find your card's compute capability:

```bash
nvidia-smi --query-gpu=compute_cap --format=csv
```

If it prints `8.6`, use `-DCUDA_ARCH_LIST="86"`. Getting this wrong produces a
build that runs no GPU code.

**2. Compiler paths.** Everything above assumes GCC is at `/usr/local/gcc` and
CUDA at `/usr/local/cuda`, both symlinks to the real versioned directories.
If you use your distribution's compilers instead, drop the
`CMAKE_*_COMPILER` and `CMAKE_INSTALL_RPATH` lines entirely.

**3. openblas path.** `/usr/lib/x86_64-linux-gnu/libopenblas.so` is where Ubuntu
puts it. Confirm with `ls` before you trust it.

***

# Appendix A: installing the prerequisites

Only needed if your system does not already have these.

## openblas, lapacke

```bash
sudo apt install libopenblas-dev liblapacke-dev
```

As noted above, these two packages fight each other on Ubuntu 24.04. The
`CBLAS_LIBRARIES` override in step 2 is the workaround.

## CUSP

CUSP is header-only, so there is nothing to build. Clone it and copy the
headers to where nvcc already looks:

```bash
git clone https://github.com/cusplibrary/cusplibrary.git
sudo cp -r cusplibrary/cusp /usr/local/cuda/include/
```

Since `/usr/local/cuda` points to a versioned directory, repeat the copy when
you install a new CUDA.

## Python

Your distribution's Python is usually fine, as long as numpy and pybind11 are
recent enough. HOOMD needs a fairly new pybind11, and Ubuntu's packaged version
is often too old — install it with pip instead:

```bash
python3.12 -m pip install --user numpy pybind11
```

To build Python from source instead:

```bash
tar -xf Python-3.12.x.tar.xz
cd Python-3.12.x
./configure --enable-optimizations --enable-shared
make -j$(nproc)
sudo make altinstall        # installs to /usr/local/bin, leaves system python alone
sudo ldconfig
```

## GCC

Only needed if your system GCC is too new or too old for your CUDA release.
Each CUDA version supports a specific range of GCC versions.

```bash
tar -xf gcc-N.N.N.tar.xz
cd gcc-N.N.N
./contrib/download_prerequisites
mkdir build && cd build
../configure --prefix=/usr/local/gcc-N --enable-languages=c,c++ \
             --disable-multilib --disable-libsanitizer
make -j$(nproc)
sudo make install
```

Then make the symlink that every cmake command above depends on:

```bash
sudo ln -s /usr/local/gcc-N /usr/local/gcc
```

## CUDA

Download from <https://developer.nvidia.com/cuda-toolkit-archive>.

Install the **toolkit only, not the driver** — you already have a working
driver, and the bundled one is usually older. Pass `--override` if the
installer complains about your compiler.

Then symlink and export:

```bash
sudo ln -s /usr/local/cuda-12.9 /usr/local/cuda

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

If you built your own GCC, let nvcc find it:

```bash
sudo ln -s /usr/local/gcc/bin/gcc /usr/local/cuda/bin/gcc
sudo ln -s /usr/local/gcc/bin/g++ /usr/local/cuda/bin/g++
```
