cmake_minimum_required(VERSION 3.22)
project(rapidtt LANGUAGES C CXX)

# What a host computes besides the cards. tools/native.py builds it for the jobs. librapidfabric.so (native/fabric.cpp)
# belongs to the runtime of the hosts and is built with the headers of TT-Metal by tools/build-fabric.
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
# native/ uses AVX2 on x86 (-march=x86-64-v3, <immintrin.h>); other hosts (aarch64) go through native/avx2neon_min.h.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(RAPIDTT_ARCH_FLAGS -march=x86-64-v3)
    # It is built on one machine and used on others. GCC 16 reaches the variables of a thread in a way that no C library before 2.42 can be trusted with.
    add_compile_options(-mtls-dialect=gnu)
    set(RAPIDTT_EXTRA_SOURCES "")
    set(RAPIDTT_EXTRA_LIBS "")
else()
    set(RAPIDTT_ARCH_FLAGS "")
    # aarch64 glibc libmvec lacks the 8-wide float vectors GCC emits calls to; native/mvec_stub.c provides them.
    set(RAPIDTT_EXTRA_SOURCES native/mvec_stub.c)
    set(RAPIDTT_EXTRA_LIBS m)
endif()
# The last bits of the sampler depend on these flags: with others it draws other tokens from the same seed.
add_library(sampler OBJECT native/sampler.cpp)
target_compile_options(sampler PRIVATE -std=c++17 -O3 ${RAPIDTT_ARCH_FLAGS} -fPIC -Wall -Wextra)
add_library(rapidtt SHARED ${RAPIDTT_EXTRA_SOURCES} native/rows.cpp native/vector.cpp native/hyper.cpp native/ngram.cpp native/ldlq.cpp native/tiles.cpp native/ngrams.cpp
            native/packets.cpp native/patches.cpp native/drafts.cpp native/mail.cpp native/engram.cpp native/live.cpp native/places.cpp $<TARGET_OBJECTS:sampler>)
target_compile_features(rapidtt PRIVATE cxx_std_20)
# Nothing there can go on without memory. With exceptions a late GCC needs a function that the C++ library of older hosts lacks.
set_source_files_properties(native/engram.cpp PROPERTIES COMPILE_OPTIONS -fno-exceptions)
target_compile_options(rapidtt PRIVATE -O3 ${RAPIDTT_ARCH_FLAGS} -ffp-contract=off -Wall -Wextra)
target_link_libraries(rapidtt PRIVATE OpenMP::OpenMP_CXX Threads::Threads ${RAPIDTT_EXTRA_LIBS})
