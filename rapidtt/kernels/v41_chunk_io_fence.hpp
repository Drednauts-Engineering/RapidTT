#pragma once
#include "v41_graph.hpp"
// That a credit has come does not say that the core sees the new data: these functions invalidate its cache. Only programs of the chunks include them.
#define cb_wait_front(...) do { cb_wait_front(__VA_ARGS__); invalidate_l1_cache(); } while(false)
