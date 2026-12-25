#pragma once
// The SDK's read_tile_value dereferences L1 only on UNPACK and then
// broadcasts over its TRISC mailboxes. Fence *after* the CB credit wait,
// before that scalar read, including inside the pinned compute sources.
// Never change decode's kernels or globally visible header digests.
#include "api/compute/common.h"
#include "internal/tt-1xx/cache.h"
#ifdef TRISC_UNPACK
#define read_tile_value(...) (invalidate_l1_cache(), read_tile_value(__VA_ARGS__))
#endif
