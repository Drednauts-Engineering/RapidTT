#define MIRROR_VEC_TAIL 1
// The matmul of the router (VEC_HC 0) or of the hyper-connections (1) on the host: 110 workers with both movers and the math
// as fibers, on the real descriptors, and then the readers that take its rows from their L1.
#include <cassert>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <ucontext.h>
#include <vector>
using U=uint32_t;
using H=uint16_t;
using B=unsigned char;
constexpr U width=VEC_HC?20480:5120, n=VEC_HC?32:384;
U b,core,count,progress;
alignas(64) B scratch[110][8384],zero[64],src[8*width*4],weights[VEC_HC?983040:3932160],out[8*n*4];
struct Core {
    U args[6],filled[19],rptr[19],wptr[19];
    alignas(64) B data[19][65536];
    B* buf(U i){return data[i==4?1:i];}
} cores[110];
#define cb cores[core].data
#define filled cores[core].filled
#define rptr cores[core].rptr
#define wptr cores[core].wptr
struct Copy {U a,d,size;};
struct Fiber {ucontext_t ctx;alignas(64) char stack[65536];std::vector<Copy> reads,writes;bool done;U issued;};
Fiber fs[330], *task;
ucontext_t scheduler;
void block(){assert(swapcontext(&task->ctx,&scheduler)==0);}
U cap[19],page[19];
U addr(void* a) {assert(uintptr_t(a)<=UINT32_MAX);return uintptr_t(a);}
U get_write_ptr(U i){return addr(cores[core].buf(i))+page[i]*wptr[i];}
U get_read_ptr(U i){return addr(cores[core].buf(i))+page[i]*rptr[i];}
void cb_reserve_back(U i,U q){assert(filled[i]+q<=cap[i] && wptr[i]+q<=cap[i]);}
void cb_push_back(U i,U q){assert(task->reads.empty());cb_reserve_back(i,q);filled[i]+=q;wptr[i]=(wptr[i]+q)%cap[i];++progress;}
void cb_wait_front(U i,U q){assert(q<=cap[i]&&rptr[i]+q<=cap[i]);while(q>filled[i])block();}
void cb_pop_front(U i,U q){assert(task->writes.empty());assert(filled[i]>=q);filled[i]-=q;rptr[i]=(rptr[i]+q)%cap[i];}
template<class T>T get_arg_val(U i){assert(i<6);return cores[core].args[i];}
template<int>struct TensorAccessorArgs{};
struct TensorAccessor {
    U base,pitch;
    template<int N>TensorAccessor(TensorAccessorArgs<N>,U a,U p):base(a),pitch(p){}
    U get_noc_addr(U i,U off=0)const{assert(off<pitch);return base+i*pitch+off;}
};
struct Coord{U x,y;};
Coord get_virtual_coord_from_worker_logical_coord(U x,U y){assert(x<11&&y*11+x<110);return{x,y};}
constexpr U MEM_ZEROS_BASE=0x90000;
U get_noc_addr(U x,U y,U a){assert(a>=addr(scratch[core])&&a<addr(scratch[core])+8384);return addr(scratch[x+y*11])+a-addr(scratch[core]);}
U get_noc_addr(U a){return a==MEM_ZEROS_BASE?addr(zero):a;}
bool inside(U p,U bytes,B* base,U len){return p>=addr(base)&&p+bytes<=addr(base)+len;}
bool local(U p,U size){for(int i=0;i<19;++i)if(inside(p,size,cb[i],page[i]*cap[i]))return true;return false;}
void noc_async_read(U a,U d,U bytes){
    assert(!(a%64||d%64||bytes%64));assert(local(d,bytes));
    if(inside(a,bytes,scratch[0],sizeof(scratch)))assert((a-addr(scratch[0]))%8384+bytes<=8320);
    else assert(inside(a,bytes,weights,sizeof(weights))||inside(a,bytes,src,b*width*4)||inside(a,bytes,zero,64)||local(a,bytes));
    task->reads.push_back({a,d,bytes});assert(task->reads.size()<=128);
}
void noc_async_read_one_packet_set_state(U,U size){assert(size==64);}
template<bool>void noc_async_read_one_packet_with_state(U a,U d){noc_async_read(get_noc_addr(a),d,64);++task->issued;}
void noc_async_read_inc_num_issued(U n){assert(n==task->issued);task->issued=0;}
void noc_async_write(U a,U d,U bytes){
    assert(!(a%64||d%64||bytes%64));assert(local(a,bytes));
    assert(inside(d,bytes,out,b*n*4)||inside(d,bytes,scratch[0],sizeof scratch));
    task->writes.push_back({a,d,bytes});
}
void drain(std::vector<Copy>& copies){for(auto p:copies)memcpy((void*)uintptr_t(p.d),(void*)uintptr_t(p.a),p.size);copies.clear();++progress;block();}
void noc_async_read_barrier(){assert(!task->issued);drain(task->reads);}
void noc_async_write_barrier(){drain(task->writes);}
#define tt_l1_ptr
void noc_semaphore_wait(volatile U* p,U want){while(*p!=want){assert(core<(VEC_HC?84:104) && *p<want);block();}}
void noc_semaphore_set(volatile U* p,U val){*p=val;}
void noc_semaphore_inc(U a,U inc){assert((a-addr(scratch[0]))%8384>=8320);*(U*)uintptr_t(a)+=inc;++progress;}
void noc_async_atomic_barrier(){block();}
#define TRISC_MATH
#define MATH(x) x
#define sfpi_inline inline
namespace sfpi {
enum class DataLayout{F32};
U mask=~0u;
struct vUInt{U u[32];void operator=(U n){for(U j=0;j<32;j++)if(mask>>j&1)u[j]=n;}};
#define OP(op) vUInt operator op(vUInt a,U n){for(auto& k:a.u)k=k op n;return a;}
OP(+) OP(&) OP(>>)
vUInt operator+(vUInt a,vUInt b){for(U j=0;j<32;j++)a.u[j]+=b.u[j];return a;}
struct vFloat{float x[32];vFloat(float a=0){std::fill_n(x,32,a);}void operator=(float n){for(U j=0;j<32;j++)if(mask>>j&1)x[j]=n;}template<DataLayout> vFloat& mode(){return *this;} void operator+=(vFloat b){for(U j=0;j<32;j++)x[j]+=b.x[j];}}dst_reg[96];
vFloat subvec_shflror1(vFloat a){for(int i=0;i<32;i+=8)std::rotate(a.x+i,a.x+i+7,a.x+i+8);return a;}
vFloat operator-(vFloat a,vFloat b){for(U j=0;j<32;j++)a.x[j]-=b.x[j];return a;}
template<class T,class S>T as(S x){return std::bit_cast<T>(x);}
struct Check{U m;U operator!(){return m;}};
Check is_finite(vFloat a){U m=0;for(U j=0;j<32;j++)if(!std::isfinite(a.x[j]))m|=1u<<j;return{m};}
#define v_if(c) sfpi::mask=(c);
#define v_endif sfpi::mask=~0u
}
void _llk_math_eltwise_sfpu_start_(int){} void _llk_math_eltwise_sfpu_done_(){}
enum class SrcOrder{Reverse};template<SrcOrder>void compute_kernel_hw_startup(U,U,U){}
void compute_kernel_hw_startup(U,U){} void copy_init(U){} void mul_binary_tile_init(){}
void tile_regs_acquire(){memset(sfpi::dst_reg,0,sizeof(sfpi::dst_reg));}
void tile_regs_commit(){}void tile_regs_wait(){}void tile_regs_release(){}
float& lane(U i,U j){return sfpi::dst_reg[i*32+j/64*2+j%2].x[j%64/2];}
void copy_tile(U c,U i,U d){assert(i<filled[c]);for(U j=0;j<1024;j++)lane(d,j)=((float*)cb[c])[(rptr[c]+i)*1024+j];}
U packed;
void pack_tile(U i,U c){
    if(c==17){for(U j=0;j<1024;j++)((H*)cb[c])[(wptr[c]+i)*1024+j]=(std::bit_cast<U>(lane(i,j))+32768u)>>16;}
    else for(U j=0;j<page[c]/4;j++)((float*)cb[c])[j]=lane(i,j);
}
void matmul_init(U,U,U tr){assert(tr==1);}
float bf(H u){return (u&0x7f80)==0x7f80 ? 0.f : std::bit_cast<float>(U(u)<<16);}
U face(U m,U r,U c){return ((r/16*2+c/16)*std::min(16u,m)+r%16)*16+c%16;}
void matmul_tiles(U a,U w,U i,U j,U dst){
    assert(i<filled[a]&&j<filled[w]);
    for(U r=0;r<8;r++)for(U c=0;c<32;c++)for(U k=0;k<32;k++)
        lane(dst,face(8,r,c))+=bf(((H*)cb[a])[256*i+face(8,r,k)])*bf(((H*)cb[w])[1024*j+face(32,c,k)]);
}
#undef cb
#define get_compile_time_arg_val(i) 0
namespace rd {
#include "v41_fpu_products_io.cpp"
}
#undef get_compile_time_arg_val
#define get_compile_time_arg_val(i) 1
namespace wr {
#include "v41_fpu_products_io.cpp"
}
namespace math {
#include "v41_fpu_products_compute.cpp"
}

#undef get_compile_time_arg_val
namespace consumer {
alignas(64) B tile[20*4096],bias[4096];
unsigned writes,read_front;
U get_write_ptr(U id){return addr(tile)+read_front*4096;}
U get_read_ptr(U){abort();}
void cb_wait_front(U,U){abort();}
void cb_pop_front(U,U){abort();}
void cb_reserve_back(U,U){}
void cb_push_back(U id,U q){
    U row=core-(VEC_HC?84:104)+writes*(VEC_HC?8:6);
    if(!id){
        assert(row<b);
        memcpy(out+row*n*4,tile+(VEC_HC?192*4:0),n*4);
        ++writes;
    }else read_front+=q;
}
void noc_async_read(U a,U d,U bytes){
    assert(!(a%64||d%64||bytes%64));
    memcpy((void*)uintptr_t(d),(void*)uintptr_t(a),bytes);
}
void noc_async_read_barrier(){}
template<class T>T get_arg_val(U i){
    U args[]={core-(VEC_HC?84u:104u),VEC_HC?8u:6u,b,addr(src),addr(bias),VEC_HC?addr(bias):addr(out),VEC_HC?addr(out):addr(scratch[core]),addr(scratch[core])};
    return args[i];
}
#define GRAPH_SIDE 0
#define RAPIDTT_HC_BURST 5
#if VEC_HC
#include "v41_hyper_gates_io.cpp"
#else
#include "v41_expert_router_io.cpp"
#endif
}
void launch(int id){
    if(id%3==0)rd::kernel_main();else if(id%3==1)wr::kernel_main();else math::kernel_main();
    assert(task->reads.empty()&&task->writes.empty());task->done=true;++progress;
}
void read(void* a,U bytes){assert(fread(a,1,bytes,stdin)==bytes);}
int main(){
    while(fread(&b,4,1,stdin)){
        read(weights,sizeof(weights));read(src,b*width*4);memset(out,255,sizeof(out));
        read(&count,4);read(cap,sizeof(cap));read(page,sizeof(page));
        for(core=0;core<count;core++){
            auto& c=cores[core];auto* args=c.args;read(args,24);assert(args[0]==core);
            args[1]=addr(weights);args[2]=addr(scratch[core]);args[3]=addr(src);args[4]=addr(out);
            for(int i=0;i<19;i++){assert(page[i]*cap[i]<=65536);memset(c.data[i],255,page[i]*cap[i]);wptr[i]=rptr[i]=filled[i]=0;}
        }
        count=VEC_HC?84:104;
        for(U i=0;i<count*3;i++){
            auto& f=fs[i];f.done=false;getcontext(&f.ctx);f.ctx.uc_stack.ss_sp=f.stack;f.ctx.uc_stack.ss_size=sizeof(f.stack);
            f.ctx.uc_link=&scheduler;makecontext(&f.ctx,(void(*)())launch,1,i);
        }
        for(;;){U active=0;progress=0;
            for(U i=0;i<count*3;i++)if(!fs[i].done){task=fs+i;core=i/3;active++;assert(swapcontext(&scheduler,&task->ctx)==0);}
            if(!active)break;assert(progress);
        }
        for(core=0;core<count;core++){
            for(U x:filled)assert(!x);
        }
        for(core=VEC_HC?84:104;core<(VEC_HC?92:110);++core){
            consumer::writes=consumer::read_front=0;
            consumer::kernel_main();
        }
        for(core=0;core<110;++core){
            for(U i=8320;i<8384;i++)assert(!scratch[core][i]);
        }
        fwrite(out,1,b*n*4,stdout);
    }
}
