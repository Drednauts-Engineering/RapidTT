cmake_minimum_required(VERSION 3.22)
project(rapidtt LANGUAGES CXX)

# What a host computes besides the cards. tools/native.py builds it for the jobs. librapidfabric.so (native/fabric.cpp)
# belongs to the runtime of the hosts and is built with the headers of TT-Metal by tools/build-fabric.
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
# It is built on one machine and used on others. GCC 16 reaches the variables of a thread in a way that no C library before 2.42 can be trusted with.
add_compile_options(-mtls-dialect=gnu)
# The last bits of the sampler depend on these flags: with others it draws other tokens from the same seed.
add_library(sampler OBJECT native/sampler.cpp)
target_compile_options(sampler PRIVATE -std=c++17 -O3 -march=x86-64-v3 -fPIC -Wall -Wextra)
add_library(rapidtt SHARED native/rows.cpp native/vector.cpp native/hyper.cpp native/ngram.cpp native/ldlq.cpp native/tiles.cpp native/ngrams.cpp
            native/packets.cpp native/patches.cpp native/drafts.cpp native/mail.cpp native/engram.cpp native/live.cpp native/places.cpp $<TARGET_OBJECTS:sampler>)
target_compile_features(rapidtt PRIVATE cxx_std_20)
# Nothing there can go on without memory. With exceptions a late GCC needs a function that the C++ library of older hosts lacks.
set_source_files_properties(native/engram.cpp PROPERTIES COMPILE_OPTIONS -fno-exceptions)
target_compile_options(rapidtt PRIVATE -O3 -march=x86-64-v3 -ffp-contract=off -Wall -Wextra)
target_link_libraries(rapidtt PRIVATE OpenMP::OpenMP_CXX Threads::Threads)
