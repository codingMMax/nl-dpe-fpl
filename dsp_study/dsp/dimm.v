// dimm.v of dsp_study/dsp/ and dsp_study/hybrid/ — the DIMM kernel on DSPs.
// The two files are identical: the DSP-only head and the Hybrid head use this kernel. scripts/check_modules.py checks it.
// Function: one job computes C = A B on DSPs. The operands arrive as streams. The output is in row order.
// Top module: dsp_dimm. It is the only module in this file.
// A head has two instances: QK^T (int8 scores) and PV (sums of 21 bits).
// Hardware at BERT-Tiny (128, 128, 64) with the 128x64 crossbar: 128 DSPs for each instance.
// Speed: two jobs are 135 cycles apart. A larger copy width (CPW) makes this 131, 129 or 128.
// Test: tb/check_dimm.py. Simulate with tb/int_sop_4.v.

// dsp_dimm: The DIMM on DSPs. One job computes C = A B. The operands arrive as streams. The output is in row order.
module dsp_dimm #(                       // one parameter on each line: the top generator reads this header
    parameter M = 64,
    parameter K = 64,
    parameter N = 16,
    parameter TN = 8,                    // lanes = values in one output word
    parameter CH = 4,                    // DSPs in one chain
    parameter Q = 8,                     // bytes in one input word
    parameter A_SLOTS = 2,               // A matrices held; 0: the rows stream through a FIFO
    parameter B_SLOTS = 8,               // B blocks held
    parameter TRANS_B = 1,               // 1 = a row of the B stream is a column of B; 0 = it is a row of B
    parameter SHIFT = 5,                 // OW = 0: the right shift before saturating to int8
    parameter OW = 0,                    // 0: int8 output values; else the raw sum, OW bits in one value
    parameter A_UNS = 0,                 // 1 = an A value is an unsigned byte (the PV DIMM); 0 = an int8
    parameter CPW = 1,                   // copy width: stream words in one memory word (the copy is RW / CPW cycles)
    parameter CW = (OW > 0) ? OW : 8,    // derived: bits in one output value
    parameter LJA = (A_SLOTS > 1) ? $clog2(A_SLOTS) : 1,   // derived: j_a width
    parameter LJB = (B_SLOTS > 1) ? $clog2(B_SLOTS) : 1    // derived: j_b width
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              a_v,        // A rows, K/Q words each
    input  wire [Q*8-1:0]    a_d,
    output wire              a_rdy,
    input  wire              b_v,        // B rows, RW words each
    input  wire [Q*8-1:0]    b_d,
    output wire              b_rdy,
    input  wire              j_v,        // a job
    input  wire [LJA-1:0]    j_a,
    input  wire [LJB-1:0]    j_b,
    output wire              j_rdy,
    output wire              c_v,        // C, row-major: NT words in one row, M rows in one job
    output reg  [TN*CW-1:0]  c_d,
    output wire              busy,
    output reg               done
);
    localparam NT  = N / TN;                        // words in one row
    localparam LT  = (NT > 1) ? $clog2(NT) : 1;
    localparam G   = K / 4;                         // DSPs in one lane = A banks
    localparam NC  = G / CH;                        // chains in one lane
    localparam SW  = 17 + $clog2(K);                // width of a sum of K products
    localparam LM  = $clog2(M);
    localparam AWN = K / Q;                         // words in one A row
    localparam LAW = (AWN > 1) ? $clog2(AWN) : 1;
    localparam RB  = TRANS_B ? K : N;               // bytes in one B stream row
    localparam RW  = RB / Q;                        // stream words in one B stream row
    localparam LRW = (RW > 1) ? $clog2(RW) : 1;
    localparam LC  = (CPW > 1) ? $clog2(CPW) : 0;   // a memory word of the B banks is CPW stream words
    localparam RWC = RW / CPW;                      // memory words in one B stream row = copy cycles
    localparam LRC = (RWC > 1) ? $clog2(RWC) : 1;
    localparam NR  = TRANS_B ? N : K;               // rows in one B block = B banks
    localparam LNR = (NR > 1) ? $clog2(NR) : 1;
    localparam AF_ROWS = 8;                         // rows in the A FIFO (A_SLOTS = 0)
    localparam LAF = $clog2(AF_ROWS);
    localparam LAD = (A_SLOTS > 0) ? LJA + LM : LAF;        // A bank address width
    localparam AD  = (A_SLOTS > 0) ? A_SLOTS * M : AF_ROWS; // A bank depth
    localparam LBD = LJB + ((RWC > 1) ? LRC : 0);   // address width of a B bank: {slot, memory word}
    localparam BD  = B_SLOTS * RWC;                 // B bank depth, memory words
    localparam VL  = CH + 3;                        // a present cycle gives its word of C VL cycles later

    // Guard: the elaboration stops outside the domain of the module.
    // It checks the chains, the word sizes, the powers of two, the B slots, the output shift, A_UNS and CPW.
    generate
        if (K % 8 != 0 || K % (4 * CH) != 0 || K % Q != 0 || Q % 4 != 0 || N % TN != 0 || (TN & (TN - 1)) != 0
            || (NT & (NT - 1)) != 0 || M < 2 || (M & (M - 1)) != 0 || K * N > 2048 || RB % Q != 0 || (RW & (RW - 1)) != 0
            || B_SLOTS < 1 || BD < 2 || (OW == 0 && SHIFT + 8 > SW) || OW > 64 || (A_UNS != 0 && A_UNS != 1)
            || CPW < 1 || (CPW & (CPW - 1)) != 0 || RW % CPW != 0 || LBD > 16)
        begin : g_bad_param
            dsp_dimm_parameters_outside_domain u_bad ();
        end
    endgenerate

    function [8:0] sx;                              // an int8 on a 9-bit DSP port
        input [7:0] v;
        sx = {v[7], v};
    endfunction
    function [8:0] sa;                              // an A value on a 9-bit DSP port: a byte 0 .. 255 when A_UNS
        input [7:0] v;                              // (the port is signed, so the ninth bit is 0), else an int8
        sa = {(A_UNS != 0) ? 1'b0 : v[7], v};
    endfunction

    genvar g, j, r, w, tt, kk, l, n;

    // The job queue and the block copy.
    // The copy reads its first word in the start cycle and its other words under cp_v.
    // cp_last is the cycle of the last read. It starts the run: the first row comes two cycles later.
    reg            jq_v;                            // a job queued
    reg [LJA-1:0]  jq_a;
    reg [LJB-1:0]  jq_b;
    reg            cp_v;                            // copy reads 1 .. RWC-1 in progress
    reg [LRC-1:0]  cp_w;
    reg [LJB-1:0]  cp_b;
    reg [LJA-1:0]  cp_a;
    reg            rn_v;                            // a job owns the address stage (rows left to claim or in hold)
    reg [LJA-1:0]  rn_a;
    reg            av;                              // the address stage holds a row
    reg [LT-1:0]   ta;                              // its word count (the row is held NT cycles)
    reg            alast;                           // it is the job's last row
    reg [LAD-1:0]  a_ra;                            // its A bank address
    reg [LM:0]     mr;                              // rows of the job claimed so far
    wire           a_ok, b_ok, a_avail;
    reg  [B_SLOTS-1:0] b_val;                      // B slots filled once
    wire [LAD-1:0] a_next;
    assign j_rdy = ~jq_v;
    assign b_ok  = (B_SLOTS > 1) ? b_val[jq_b] : b_val[0];
    wire pre_last = rn_v & av & (ta == NT - 1) & (mr == M);          // the last row's last hold cycle
    wire cp_start = jq_v & a_ok & b_ok & ~cp_v & (~rn_v | pre_last);
    wire cp_last  = (RWC == 1) ? cp_start : (cp_v & (cp_w == RWC - 1));
    wire rd_v = cp_start | cp_v;                                     // a copy read this cycle
    wire [LRC-1:0] rd_w = cp_start ? {LRC{1'b0}} : cp_w;
    wire [LJB-1:0] rd_b = cp_start ? jq_b : cp_b;
    wire [LJA-1:0] cp_slot = cp_start ? jq_a : cp_a;
    always @(posedge clk) begin
        if (reset) begin
            jq_v <= 1'b0; jq_a <= {LJA{1'b0}}; jq_b <= {LJB{1'b0}};
            cp_v <= 1'b0; cp_w <= {LRC{1'b0}}; cp_b <= {LJB{1'b0}}; cp_a <= {LJA{1'b0}};
        end else begin
            if (j_v & j_rdy) begin jq_v <= 1'b1; jq_a <= j_a; jq_b <= j_b; end
            if (cp_start) begin
                jq_v <= 1'b0; cp_b <= jq_b; cp_a <= jq_a;
                if (RWC > 1) begin cp_v <= 1'b1; cp_w <= 1'b1; end
            end else if (cp_v) begin
                cp_w <= cp_w + 1'b1;
                if (cp_last) begin cp_v <= 1'b0; cp_w <= {LRC{1'b0}}; end
            end
        end
    end

    // The address stage: the row to give next. It holds the row for NT cycles.
    wire [LM-1:0]  mrow  = cp_last ? {LM{1'b0}} : mr[LM-1:0];        // the row a claim would take
    wire           a_claim = a_avail & (cp_last | (rn_v & (~av | (ta == NT - 1)) & (mr != M)));
    always @(posedge clk) begin
        if (reset) begin
            av <= 1'b0; ta <= {LT{1'b0}}; alast <= 1'b0; a_ra <= {LAD{1'b0}}; mr <= {(LM+1){1'b0}};
            rn_v <= 1'b0; rn_a <= {LJA{1'b0}};
        end else begin
            if (av) begin
                if (ta == NT - 1) av <= 1'b0; else ta <= ta + 1'b1;
            end
            if (av && ta == NT - 1 && mr == M) rn_v <= 1'b0;         // the last row leaves the address stage
            if (a_claim) begin
                av <= 1'b1; ta <= {LT{1'b0}}; a_ra <= a_next; alast <= (mrow == M - 1); mr <= {1'b0, mrow} + 1'b1;
            end
            if (cp_last) begin                                       // the next job's run (priority over the end above)
                rn_v <= 1'b1; rn_a <= cp_slot;
                if (!a_claim) mr <= {(LM+1){1'b0}};
            end
        end
    end

    // The present stage: a_q holds the row and t counts its words. cur_v marks a valid cycle.
    reg          cur_v, clast;
    reg [LT-1:0] t;
    always @(posedge clk) begin
        if (reset) begin cur_v <= 1'b0; t <= {LT{1'b0}}; clast <= 1'b0; end
        else begin cur_v <= av; t <= ta; clast <= alast; end
    end

    // The A stream: word aw of a row goes into the banks at address a_wa.
    reg  [LAW-1:0] aw;
    wire           a_take = a_v & a_rdy;
    wire           a_last = a_take & (aw == AWN - 1);                // a row completes
    wire [LAD-1:0] a_wa;
    always @(posedge clk) begin
        if (reset) aw <= {LAW{1'b0}};
        else if (a_take) aw <= a_last ? {LAW{1'b0}} : aw + 1'b1;
    end
    generate
        if (A_SLOTS > 0) begin : a_slots
            reg [LJA-1:0]     as_;                                   // the slot being filled
            reg [LM-1:0]      am;                                    // the row being filled
            reg [A_SLOTS-1:0] a_val;                                 // slots filled once
            always @(posedge clk) begin
                if (reset) begin as_ <= {LJA{1'b0}}; am <= {LM{1'b0}}; a_val <= {A_SLOTS{1'b0}}; end
                else if (a_last) begin
                    if (am == M - 1) begin
                        am <= {LM{1'b0}};
                        a_val[as_] <= 1'b1;
                        as_ <= (as_ == A_SLOTS - 1) ? {LJA{1'b0}} : as_ + 1'b1;
                    end else am <= am + 1'b1;
                end
            end
            assign a_wa    = {as_, am};
            assign a_rdy   = 1'b1;
            assign a_avail = 1'b1;
            assign a_next  = {cp_last ? cp_slot : rn_a, mrow};
            assign a_ok    = (A_SLOTS > 1) ? a_val[jq_a] : a_val[0];
        end else begin : a_fifo
            reg [LAF-1:0] wr, rd;                                    // the row being written; the next unclaimed row
            reg [LAF-1:0] cnt;                                       // complete rows not yet claimed, <= AF_ROWS - 1
            wire full = (cnt == AF_ROWS - 1);                        // the slot before rd may still be read: keep it
            always @(posedge clk) begin
                if (reset) begin wr <= {LAF{1'b0}}; rd <= {LAF{1'b0}}; cnt <= {LAF{1'b0}}; end
                else begin
                    if (a_last) wr <= wr + 1'b1;
                    if (a_claim) rd <= rd + 1'b1;
                    cnt <= cnt + {{(LAF-1){1'b0}}, a_last} - {{(LAF-1){1'b0}}, a_claim};
                end
            end
            assign a_wa    = wr;
            assign a_rdy   = ~full;
            assign a_avail = (cnt != {LAF{1'b0}});
            assign a_next  = rd;
            assign a_ok    = 1'b1;
        end
    endgenerate

    // The A banks: bank g holds bytes 4g to 4g+3 of each row.
    wire [K*8-1:0] a_row;
    generate
        for (g = 0; g < G; g = g + 1) begin : abank
            localparam W_OF = (4 * g) / Q;                          // the word of the row carrying bytes 4g .. 4g+3
            localparam B_OF = (4 * g) % Q;                          // their byte offset in it
            reg [31:0] mem [0:AD-1];
            reg [31:0] q;
            always @(posedge clk) if (a_take && aw == W_OF) mem[a_wa] <= a_d[B_OF*8 +: 32];
            always @(posedge clk) q <= mem[a_ra];
            assign a_row[g*32 +: 32] = q;
        end
    endgenerate

    // The B stream: word bw of row br of the block in slot bs. Bank r holds stream row r of each block.
    reg [LRW-1:0] bw;
    reg [LNR-1:0] br;
    reg [LJB-1:0] bs;
    assign b_rdy = 1'b1;
    always @(posedge clk) begin
        if (reset) begin bw <= {LRW{1'b0}}; br <= {LNR{1'b0}}; bs <= {LJB{1'b0}}; b_val <= {B_SLOTS{1'b0}}; end
        else if (b_v) begin
            if (bw == RW - 1) begin
                bw <= {LRW{1'b0}};
                if (br == NR - 1) begin
                    br <= {LNR{1'b0}};
                    b_val[bs] <= 1'b1;
                    bs <= (bs == B_SLOTS - 1) ? {LJB{1'b0}} : bs + 1'b1;
                end else br <= br + 1'b1;
            end else bw <= bw + 1'b1;
        end
    end
    wire [LBD-1:0] b_wa, b_ra;                                       // the stream's write, the copy's read
    wire               b_we;                                         // the stream word completes a memory word
    wire [CPW*Q*8-1:0] b_wd;                                         // that memory word, its first stream word low
    generate
        if (RWC > 1) begin : baddr
            assign b_wa = {bs, bw[LRW-1:LC]};
            assign b_ra = {rd_b, rd_w};
        end else begin : baddr1
            assign b_wa = bs;
            assign b_ra = rd_b;
        end
        if (CPW == 1) begin : bw1
            assign b_we = b_v;
            assign b_wd = b_d;
        end else begin : bwn                                         // the memory word's earlier stream words wait in
            reg [(CPW-1)*Q*8-1:0] hold;                              // hold, the first at the low end
            if (CPW == 2) begin : two
                always @(posedge clk) if (b_v) hold <= b_d;
            end else begin : more
                always @(posedge clk) if (b_v) hold <= {b_d, hold[(CPW-1)*Q*8-1:Q*8]};
            end
            assign b_we = b_v & (&bw[LC-1:0]);
            assign b_wd = {b_d, hold};
        end
    endgenerate
    // The B slot memory: one bank for each B row. A bank holds B_SLOTS blocks of RWC memory words. A read takes one
    // cycle.
    wire [NR*CPW*Q*8-1:0] bq;                                        // the copy word of every row
    generate
        for (r = 0; r < NR; r = r + 1) begin : bbank
            wire we = b_we && br == r;
            reg [CPW*Q*8-1:0] mem [0:BD-1];
            reg [CPW*Q*8-1:0] q;
            always @(posedge clk) if (we) mem[b_wa] <= b_wd;
            always @(posedge clk) q <= mem[b_ra];
            assign bq[r*CPW*Q*8 +: CPW*Q*8] = q;
        end
    endgenerate

    // The block registers: they hold one block of B. The copy writes memory word w of each row together.
    reg            cq_v;
    reg [LRC-1:0]  cq_w;
    always @(posedge clk) begin cq_v <= ~reset & rd_v; cq_w <= rd_w; end
    reg [K*N*8-1:0] blk;
    generate
        for (r = 0; r < NR; r = r + 1) begin : brow
            for (w = 0; w < RWC; w = w + 1) begin : bword
                always @(posedge clk) if (cq_v && cq_w == w)
                    blk[(r*RB + w*CPW*Q)*8 +: CPW*Q*8] <= bq[r*CPW*Q*8 +: CPW*Q*8];
            end
        end
    endgenerate

    // The A skew: position p of a chain gets its part of the row p cycles late.
    wire [K*8-1:0] a_sk;
    generate
        for (g = 0; g < G; g = g + 1) begin : askew
            localparam P = g % CH;
            if (P == 0) begin : now
                assign a_sk[g*32 +: 32] = a_row[g*32 +: 32];
            end else begin : late
                reg [P*32-1:0] q;
                always @(posedge clk) q <= (P == 1) ? a_row[g*32 +: 32] : {q, a_row[g*32 +: 32]};
                assign a_sk[g*32 +: 32] = q[(P-1)*32 +: 32];
            end
        end
    endgenerate

    // The valid chain: a word of C comes VL cycles after its row. done comes one cycle after the last word.
    reg [VL-1:0] vp, lp;
    always @(posedge clk) begin
        vp   <= reset ? {VL{1'b0}} : {vp, cur_v};
        lp   <= reset ? {VL{1'b0}} : {lp, cur_v & clast & (t == NT - 1)};
        done <= ~reset & lp[VL-1];
    end
    assign c_v  = vp[VL-1];
    assign busy = rd_v | cq_v | rn_v | av | cur_v | (|vp);

    // The lanes: lane j computes column t TN + j of the row in a_q.
    generate
        for (j = 0; j < TN; j = j + 1) begin : lane
    // The NT columns that lane j can use: j, j + TN, ... Each column has K bytes.
            wire [NT*K*8-1:0] cols;
            for (tt = 0; tt < NT; tt = tt + 1) begin : col
                localparam CN = tt * TN + j;
                if (TRANS_B) begin : tr                              // stream row CN is the column: contiguous
                    assign cols[tt*K*8 +: K*8] = blk[CN*K*8 +: K*8];
                end else begin : nt                                  // byte CN of every stream row k
                    for (kk = 0; kk < K; kk = kk + 1) begin : byt
                        assign cols[(tt*K + kk)*8 +: 8] = blk[(kk*N + CN)*8 +: 8];
                    end
                end
            end
    // The column of word t: a tree of 2:1 multiplexers on the bits of t.
            wire [K*8-1:0] colsel;
            if (NT == 1) begin : one
                assign colsel = cols;
            end else begin : tree
                wire [(2*NT-1)*K*8-1:0] tr;
                assign tr[NT*K*8-1:0] = cols;
                for (l = 1; l <= LT; l = l + 1) begin : lvl
                    localparam OFF  = 2 * NT - 2 * (NT >> l);        // this level's first node
                    localparam OFFP = 2 * NT - 2 * (NT >> (l - 1));  // the level below
                    for (n = 0; n < (NT >> l); n = n + 1) begin : node
                        assign tr[(OFF+n)*K*8 +: K*8] = t[l-1] ? tr[(OFFP+2*n+1)*K*8 +: K*8] : tr[(OFFP+2*n)*K*8 +: K*8];
                    end
                end
                assign colsel = tr[(2*NT-2)*K*8 +: K*8];
            end
    // The B skew: position p of a chain gets its part of the column p cycles late.
    // Thus the copy of the next job can start immediately after the last row.
            wire [K*8-1:0] b_sk;
            for (g = 0; g < G; g = g + 1) begin : bskew
                localparam P = g % CH;
                if (P == 0) begin : now
                    assign b_sk[g*32 +: 32] = colsel[g*32 +: 32];
                end else begin : late
                    reg [P*32-1:0] q;
                    always @(posedge clk) q <= (P == 1) ? colsel[g*32 +: 32] : {q, colsel[g*32 +: 32]};
                    assign b_sk[g*32 +: 32] = q[(P-1)*32 +: 32];
                end
            end
    // The chains. The first chainin of a chain is open.
            wire [63:0] link [0:G];
            wire [63:0] res  [0:G-1];
            for (g = 0; g < G; g = g + 1) begin : d
                if (g % CH == 0) begin : head
                    int_sop_4 u (.clk(clk), .reset(reset), .mode_sigs(12'd0),
                        .ax(sa(a_sk[(4*g+0)*8 +: 8])), .ay(sx(b_sk[(4*g+0)*8 +: 8])),
                        .bx(sa(a_sk[(4*g+1)*8 +: 8])), .by(sx(b_sk[(4*g+1)*8 +: 8])),
                        .cx(sa(a_sk[(4*g+2)*8 +: 8])), .cy(sx(b_sk[(4*g+2)*8 +: 8])),
                        .dx(sa(a_sk[(4*g+3)*8 +: 8])), .dy(sx(b_sk[(4*g+3)*8 +: 8])),
                        .result(res[g]), .chainout(link[g+1]));
                end else begin : tail
                    int_sop_4 u (.clk(clk), .reset(reset), .mode_sigs(12'd0),
                        .ax(sa(a_sk[(4*g+0)*8 +: 8])), .ay(sx(b_sk[(4*g+0)*8 +: 8])),
                        .bx(sa(a_sk[(4*g+1)*8 +: 8])), .by(sx(b_sk[(4*g+1)*8 +: 8])),
                        .cx(sa(a_sk[(4*g+2)*8 +: 8])), .cy(sx(b_sk[(4*g+2)*8 +: 8])),
                        .dx(sa(a_sk[(4*g+3)*8 +: 8])), .dy(sx(b_sk[(4*g+3)*8 +: 8])),
                        .chainin(link[g]), .result(res[g]), .chainout(link[g+1]));
                end
            end
    // The sum of the chain results, in CLBs. Then the output form.
            reg signed [SW-1:0] sum;
            integer i;
            reg signed [SW-1:0] acc;
            always @(*) begin
                acc = 0;
                for (i = 0; i < NC; i = i + 1) acc = acc + $signed(res[(i+1)*CH-1][SW-1:0]);
            end
            always @(posedge clk) sum <= acc;
            if (OW == 0) begin : sat                                 // sat8(sum >> SHIFT)
                wire signed [SW-1:0] sh = sum >>> SHIFT;
                wire over  = !sh[SW-1] && |sh[SW-2:7];
                wire under =  sh[SW-1] && !(&sh[SW-2:7]);
                always @(posedge clk) c_d[j*8 +: 8] <= over ? 8'h7f : under ? 8'h80 : sh[7:0];
            end else if (CW <= SW) begin : raw                       // the exact sum, its low CW bits
                always @(posedge clk) c_d[j*CW +: CW] <= sum[CW-1:0];
            end else begin : rawx                                    // the exact sum, sign-extended to CW bits
                always @(posedge clk) c_d[j*CW +: CW] <= {{(CW-SW){sum[SW-1]}}, sum};
            end
        end
    endgenerate
endmodule
