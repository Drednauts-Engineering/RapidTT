#include "nn_io.hpp"
#include "nn_context.hpp"

// On NoC 0: keys and values from the line x, and to the cache. Common arguments: the table of the rows, x, then for every layer the tile of x
// where its keys begin, the tile where its values do, the cache of the keys and that of the values.
using namespace context;

void kernel_main() {
    constexpr uint32_t tile_bytes = rows*64;                // in BF16
    const past::Table table(get_common_arg_val<uint32_t>(0), NN_MOST);
    const uint32_t x = get_common_arg_val<uint32_t>(1), layer = nn::me()/kv, head = nn::me()%kv, mine = 2+4*layer;
    for (uint32_t what = 0; what < 2; ++what) {
        const uint32_t cb = what ? cb_value : cb_key, first = get_common_arg_val<uint32_t>(mine+what)+4*head;
        cb_reserve_back(cb, 4);
        for (uint32_t t = 0; t < 4; ++t)
            noc_async_read(nn::at((first+t)/NN_EACH, x+(first+t)%NN_EACH*tile_bytes), get_write_ptr(cb)+t*tile_bytes, tile_bytes);
        noc_async_read_barrier();
        cb_push_back(cb, 4);
    }
    cb_wait_front(cb_out, 8);
    invalidate_l1_cache();
    const past::Cache cache(0, 0, NN_WINDOW, kv);
    past::Run run = table.run(0);
    for (uint32_t i = 0; i < table.runs(); ++i, run = table.next(run))
        past::put(run, run.first, cache, get_common_arg_val<uint32_t>(mine+2), get_common_arg_val<uint32_t>(mine+3), head, 1,
                  get_read_ptr(cb_out), get_write_ptr(cb_lines), rows);
    noc_async_write_barrier();
}
