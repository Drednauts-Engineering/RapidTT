"""The links of the prefill: its own sockets. It neither resizes nor replaces a connection of the decoder."""
from .chunk_send import LOCAL, WIDE, program
from .edges import Edges as Base
from ..spec import HUB, LAYOUT, LEAF


def sides(rank):
    """The shards of the cards of `rank` and of the other host, each as [hub, leaf]."""
    return [[LAYOUT.shard(r,c) for c in (HUB,LEAF)] for r in (rank,1-rank)]


def local_pairs(dev):
    tt=dev.tt;pairs={}
    for c in range(LAYOUT.cards) if LAYOUT.cards>1 else ():
        links=[]
        for x,y in LOCAL[c]:
            pos=tt.MeshCoreCoord(tt.MeshCoordinate(0,0),tt.CoreCoord(x,y))
            links.append(tt.SocketConnection(pos,pos))
        cfg=tt.SocketConfig(links,tt.SocketMemoryConfig(tt.BufferType.L1,128))
        pairs[c,2048]=tt.create_socket_pair(dev.cards[c],dev.cards[1-c],cfg)
    return pairs


class Edges(Base):
    def __init__(self,e):
        self.tt,self.rank=e.edges.tt,e.edges.rank
        self.host=e.chunk_sockets
        self.local=e.chunk_local
        self.duplex_host,self.duplex_local_pair=e.chunk_duplex,e.chunk_duplex_local     # opened by chunk_fifos.reserve

    @staticmethod
    def packet(g,x,key,send):
        """The pages of a socket for a buffer that has other ones."""
        page=x.buffer_page_size()
        if page==2048:return x
        size=page*x.shape[0]
        if size%2048:raise ValueError('incomplete fabric page')
        buf=g.temp(('wire',key),size//2048,512)
        if send:g.copy(x,buf)
        return buf

    def edge(self,g,sender,packet,pipe=None):
        if packet.buffer_page_size()!=2048:raise ValueError('unexpected transfer page')
        program(g,self.host[g.card,sender],packet,LAYOUT.shard(sender,g.card),LAYOUT.shard(1-sender,g.card),pipe=pipe)

    def across(self,g,sender,data,key):
        x=self.packet(g,data,key,sender==g.rank)
        self.edge(g,sender,x)
        if sender!=g.rank and x is not data:g.copy(x,data)

    def between(self,a,b,x,y,key,co=None):
        src,dst=self.packet(a,x,key,True),self.packet(b,y,key,False)
        if a.card==b.card or src.shape[0]!=dst.shape[0]:raise ValueError('mismatched local edge')
        sa,sb=self.local[a.card,2048]
        for q,s,t in ((a,sa,src),(b,sb,dst)):
            program(q,s,t,LAYOUT.shard(a.rank,a.card),LAYOUT.shard(b.rank,b.card),co=co and co[q.card])
        if dst is not y:b.copy(dst,y)

    def duplex(self,g,out_packet,in_packet,*,pages=None,pipe=None,co=None,defer=False):
        """Bidirectional cross-host transfer on WIDE[0]=(10,0),(10,1) (A<->C or B<->D)."""
        from . import chunk_exchange
        c=g.card;r=g.rank
        fwd=self.host[c,0];rev=self.duplex_host[c]
        tx_sock,rx_sock=(rev,fwd) if r else (fwd,rev)
        peer=LAYOUT.shard(1-r,c)
        return chunk_exchange.program(g,tx_sock,rx_sock,out_packet,in_packet,WIDE[0],peer,pages=pages,pipe=pipe,co=co,defer=defer)

    def duplex_local(self,g,out_packet,in_packet,*,co=None,defer=False):
        """Bidirectional local transfer on LOCAL[1]=(10,8),(10,9) (c0<->c1)."""
        from . import chunk_exchange
        c1_tx,c0_rx=self.local[1,2048]
        c0_tx,c1_rx=self.duplex_local_pair
        tx_sock,rx_sock=(c1_tx,c1_rx) if g.card else (c0_tx,c0_rx)
        peer=LAYOUT.shard(g.rank,1-g.card)
        return chunk_exchange.program(g,tx_sock,rx_sock,out_packet,in_packet,LOCAL[1],peer,co=co,defer=defer)

    def duplex_sparse(self,g,y,inv,in_packet,*,co=None,defer=False):
        """Bidirectional local sparse LivePages EP return on LOCAL[1]=(10,8),(10,9) (c0<->c1)."""
        from . import chunk_exchange
        c1_tx,c0_rx=self.local[1,2048]
        c0_tx,c1_rx=self.duplex_local_pair
        tx_sock,rx_sock=(c1_tx,c1_rx) if g.card else (c0_tx,c0_rx)
        peer=LAYOUT.shard(g.rank,1-g.card)
        return chunk_exchange.sparse_program(g,tx_sock,rx_sock,y,inv,in_packet,LOCAL[1],peer,co=co,defer=defer)

    def allgather_duplex(self,qs,planes,co):
        """All four cards get the parts of all: a card starts with its own, Panel(planes[c], me, 4), and ends with four. In two rounds,
        over the links of both kinds in both directions, which takes 1.04 times what the links need at least.

        Round 1: LOCAL[1] duplex (me<->loc) || WIDE[0] duplex (me<->xrs) [+ optional co[0][c]].
        Round 2: LOCAL[1] duplex (xrs.lo<->diag.lo) || WIDE[0] duplex (loc.hi<->diag.hi) [+ optional co[1][c]].
        `co`: for each round {card: (io, desc)} of programs that share its launches (chunk_send), or None.
        """
        from .chunk_views import Panel
        if len(qs)!=2 or len(planes)!=2:
            raise ValueError('expected 2 card queues and 2 planes')
        if any(t.buffer_page_size()!=2048 or t.shape[0]%64 for t in planes):
            raise ValueError('allgather_duplex requires 2 KiB-paged planes divisible by 64 pages')
        near,far=sides(qs[0].rank)
        co0,co1=co or ({},{})
        def shard(c,k):return Panel(planes[c],k,LAYOUT.shards)
        def half(t,h):return Panel(t,h,2)
        # Round 1: full local & cross shards simultaneously
        for q in qs:
            c=q.card;me=near[c];loc=near[1-c];xrs=far[c]
            loc_desc=self.duplex_local(q,shard(c,me),shard(c,loc),defer=True)
            self.duplex(q,shard(c,me),shard(c,xrs),pipe=loc_desc,co=co0.get(c))
        # Round 2: split diagonal shard 50/50 across LOCAL[1] (lo half) & WIDE[0] (hi half)
        for q in qs:
            c=q.card;loc=near[1-c];xrs=far[c];diag=far[1-c]
            loc_desc=self.duplex_local(q,half(shard(c,xrs),0),half(shard(c,diag),0),defer=True)
            self.duplex(q,half(shard(c,loc),1),half(shard(c,diag),1),pipe=loc_desc,co=co1.get(c))

    def scatter_duplex(self,qs,planes,outs,scratch=None):
        """Every card sends every other one a part: Panel(planes[i], D, 4) of card i goes to card D, which copies it into column quarter
        i of outs[D] (parallel.copy). It takes 20 MiB of scratch, [q.locals['zpf.mid'] for q in qs] if nobody says another one.

        Round 1: 7.5 MiB over LOCAL[1], and at the same time 7.5 MiB over WIDE[0].
        Round 2: 2.5 MiB over each. What comes by way of another card lands in one piece.
        """
        from . import parallel
        from .chunk_views import Panel, View
        if len(qs)!=2 or len(planes)!=2 or len(outs)!=2:
            raise ValueError('expected 2 card queues, 2 planes and 2 outs')
        if any(t.buffer_page_size()!=2048 or t.shape[0]%64 for t in planes):
            raise ValueError('scatter_duplex requires 2 KiB-paged planes divisible by 64 pages')
        near,far=sides(qs[0].rank);n=LAYOUT.shards
        H_pages=planes[0].shape[0]//(2*n)
        H_bytes=H_pages*2048
        S_bytes=2*H_bytes
        M=outs[0].shape[0]
        if S_bytes%M:
            raise ValueError('scatter_duplex shard bytes must be divisible by output rows')
        width=S_bytes//M
        if scratch is None:
            scratch=[q.locals['scratch.mid'] for q in qs]
        for s in scratch:
            if s.shape[0]*s.buffer_page_size()<11*H_bytes:
                raise MemoryError(('scatter_duplex scratch too small',s.shape,s.buffer_page_size(),11*H_bytes))
        def sview(c,start_h,n_h):
            return View(scratch[c],n_h*H_pages,512,qs[c].tt.uint32,2048,start_h*H_bytes)
        def pview(c,start_h,n_h):
            return View(planes[c],n_h*H_pages,512,qs[c].tt.uint32,2048,start_h*H_bytes)
        # Step 0: self-copy P_me[me] -> outs[me], and assemble 7.5 MiB LOCAL TX into scratch[8..11]
        # (keeps planes[c] 100% read-only / idempotent across trace capture & replay!).
        for q in qs:
            c=q.card;me=near[c];loc=near[1-c];diag=far[1-c]
            parallel.copy(q,Panel(planes[c],me,n),outs[c],dst_rows=width*me,width=width,count=S_bytes)
            if c==HUB:
                parallel.copy(q,Panel(planes[c],2*diag+1,2*n),sview(c,8,1),width=2048,count=H_bytes)
                parallel.copy(q,Panel(planes[c],loc,n),sview(c,9,2),width=2048,count=S_bytes)
            else:
                parallel.copy(q,Panel(planes[c],loc,n),sview(c,8,2),width=2048,count=S_bytes)
                parallel.copy(q,Panel(planes[c],2*diag,2*n),sview(c,10,1),width=2048,count=H_bytes)
        # Round 1: 7.5 MiB LOCAL[1] duplex (from scratch[8..11]) || 7.5 MiB WIDE[0] duplex (direct from planes)
        for q in qs:
            c=q.card
            xrs_start=2*far[HUB]+c
            tx_loc=sview(c,8,3);tx_xrs=pview(c,xrs_start,3)
            rx_loc=sview(c,0,3);rx_xrs=sview(c,3,3)
            loc_desc=self.duplex_local(q,tx_loc,rx_loc,defer=True)
            self.duplex(q,tx_xrs,rx_xrs,pipe=loc_desc)
        # Round 2: 2.5 MiB LOCAL[1] duplex || 2.5 MiB WIDE[0] duplex -> P_diag[me] lands contiguous at slots 6..8
        for q in qs:
            c=q.card
            if c==HUB:
                loc_desc=self.duplex_local(q,sview(0,5,1),sview(0,7,1),defer=True)
                self.duplex(q,sview(0,2,1),sview(0,6,1),pipe=loc_desc)
            else:
                loc_desc=self.duplex_local(q,sview(1,3,1),sview(1,6,1),defer=True)
                self.duplex(q,sview(1,0,1),sview(1,7,1),pipe=loc_desc)
        # Step 3: unpack 3 remote 5 MiB shards into column quarters of outs[c]
        for q in qs:
            c=q.card;loc=near[1-c];xrs=far[c];diag=far[1-c]
            parallel.copy(q,sview(c,c,2),outs[c],dst_rows=width*loc,width=width,count=S_bytes)
            parallel.copy(q,sview(c,3+c,2),outs[c],dst_rows=width*xrs,width=width,count=S_bytes)
            parallel.copy(q,sview(c,6,2),outs[c],dst_rows=width*diag,width=width,count=S_bytes)

    def fan(self,g,p,owner,hub,leaf,co=(None,None)):
        """The owner's hub to all cards in two rounds of half the packet, one direction per edge and round, as in
        chunk_front.broadcast. The first leg of a pair is on LOCAL[0], the second on WIDE[owner]. co: for each round a program
        (io, desc) that shares the launch of the owner's hub."""
        from .chunk_views import Panel
        a,b=Panel(hub,0,2),Panel(hub,1,2);x,y=Panel(leaf,0,2),Panel(leaf,1,2)
        if hub.buffer_page_size()!=2048 or leaf.buffer_page_size()!=2048 or hub.shape[0]!=leaf.shape[0]:
            raise ValueError('mismatched fan')
        own,far=sides(owner)
        def pair(q,loc_pkt,xrs_pkt,co=None):
            sock=self.local[HUB,2048][q.card]
            desc=program(q,sock,loc_pkt,LAYOUT.shard(q.rank,HUB),LAYOUT.shard(q.rank,LEAF),defer=True)
            program(q,self.host[q.card,owner],xrs_pkt,own[q.card],far[q.card],pipe=desc,co=co)
        # Round 1: owner hub pipes (b -> owner leaf.y) + (a -> other hub.a)
        if owner==g.rank:
            pair(g,b,a,co[0])
            program(p,self.local[HUB,2048][LEAF],y,own[HUB],own[LEAF])
        else:
            program(g,self.host[HUB,owner],a,own[HUB],far[HUB])
        # Round 2: all 4 cards pipe LOCAL[0] + WIDE[owner] -> all 4 cards hold [a, b]
        pair(g,a,b,co[1] if owner==g.rank else None)
        pair(p,x,y)

    def bring(self,qs,parts,pages,scratch):
        """The reverse, with a packet of `pages` pages from every other card: to the hub of host 0. parts: those of the cards of
        this host, None on the hubs if they have none. That of the far leaf comes half over the near leaf and half over the far
        hub, so this takes two rounds as well. Returns the packets on the hub of host 0: near leaf, far hub, far leaf."""
        from .chunk_views import Panel, View
        g,p=qs;own,far=sides(0);tx,rx=self.local[LEAF,2048];hubs=parts[HUB] is not None
        def view(q,first,n):                            # in halves of a packet
            return View(scratch[q.card],n*pages//2,512,q.tt.uint32,2048,first*pages*1024)
        def pair(q,near,wide):
            """What the hub or the leaf does in round 1: one leg along the host, one between the hosts."""
            desc=program(q,*near,defer=wide is not None)
            if wide:program(q,*wide,pipe=desc)
        if g.rank==0:
            into=[view(g,0,2),view(g,2,2) if hubs else None,view(g,4 if hubs else 2,2)];relay=view(p,0,1)
            pair(g,(rx,into[0],own[LEAF],own[HUB]),(self.host[HUB,1],into[1],far[HUB],own[HUB]) if hubs else None)
            pair(p,(tx,parts[LEAF],own[LEAF],own[HUB]),(self.host[LEAF,1],relay,far[LEAF],own[LEAF]))
            pair(g,(rx,Panel(into[2],0,2),own[LEAF],own[HUB]),(self.host[HUB,1],Panel(into[2],1,2),far[HUB],own[HUB]))
            program(p,tx,relay,own[LEAF],own[HUB])
            return into
        relay=view(g,0,1)
        pair(g,(rx,relay,far[LEAF],far[HUB]),(self.host[HUB,1],parts[HUB],far[HUB],own[HUB]) if hubs else None)
        pair(p,(tx,Panel(parts[LEAF],1,2),far[LEAF],far[HUB]),(self.host[LEAF,1],Panel(parts[LEAF],0,2),far[LEAF],own[LEAF]))
        program(g,self.host[HUB,1],relay,far[HUB],own[HUB])

    def collect(self,qs,parts,out,scratch=None):
        """The columns that each card has of some rows, side by side into `out` on the hub of host 0 (scatter_duplex for one card)."""
        from . import parallel
        pages=parts[HUB].shape[0];size=2048*pages
        packets=self.bring(qs,parts,pages,scratch or [q.locals['scratch.mid'] for q in qs])
        if packets:
            for i,x in enumerate((parts[HUB],*packets)):        # in the order of the shards
                parallel.copy(qs[HUB],x,out,dst_rows=size//out.shape[0]*i,width=size//out.shape[0],count=size)
