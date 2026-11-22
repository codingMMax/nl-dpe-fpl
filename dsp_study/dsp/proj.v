// dsp_study/dsp/proj.v — the projection of the DSP-only head.
// Function: Y = sat8(X W >> SHIFT) on DSPs. X and W are in memories.
// Weights: W is in its BRAMs before the run. No logic loads W. The w_we port writes one bank word directly, and it
//   keeps the BRAMs in the netlist. A simulation puts W in the memories at time zero.
// Top module: dsp_proj. Other module: dsp_gemm, the engine.
// Order of the work: the engine takes TN columns of W, then it reads all rows of X. Thus Y is complete only at the
// end, and a buffer sends Y in row order after the GEMM.
// Hardware at BERT-Tiny (128, 128, 64) with the 128x64 crossbar: 256 DSPs (2 d_model). Cycles: 2,138 from start to
//   done.
// Limit: the number of columns must be a power of two.
// Test: tb/check_proj.py, and tb/check_gemm.py for the engine. Simulate with tb/int_sop_4.v.

// dsp_gemm: The GEMM engine on DSPs: C = sat8(A B >> SHIFT). A and B are in memories. It takes TN columns of B at a
//   time. B is in its memory before the run: the b_we port writes one bank word, with no logic before the memory.
module dsp_gemm #(                      // one parameter on each line: the top generator reads this header
    parameter M = 64,
    parameter K = 64,
    parameter N = 16,
    parameter TN = 8,                   // lanes = columns in one tile
    parameter CH = 4,                   // DSPs in one chain
    parameter SHIFT = 5,                // the right shift before saturating to int8
    parameter G = K / 4,                // DSPs in one lane = memory banks
    parameter LG = $clog2(G),
    parameter LA = $clog2(M),
    parameter LN = $clog2(N)
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              start,
    input  wire              a_v,       // a row of A: 8 words of K bits
    input  wire [K-1:0]      a_d,
    output wire              a_rdy,
    input  wire [G-1:0]      b_we,      // the B memory: one write enable for each bank
    input  wire [LN-1:0]     b_wa,      // the column of B
    input  wire [31:0]       b_wd,      // the 4 bytes of the bank: bytes 4g to 4g+3 of the column
    output wire              c_v,       // the words of C: tile by tile, row by row
    output reg  [TN*8-1:0]   c_d,
    output wire              done
);
    localparam NT = N / TN;             // column tiles
    localparam NC = G / CH;             // chains in one lane
    localparam LT = (NT > 1) ? $clog2(NT) : 1;
    localparam LL = (TN > 1) ? $clog2(TN) : 1;
    localparam SW = 17 + $clog2(K);     // a sum of K products of two int8
    localparam DR = (CH > 2) ? CH - 2 : 0;   // cycles between a tile's last row and the next fetch
    localparam LD = (DR > 1) ? $clog2(DR + 1) : 1;
    localparam TL = (NC > 1) ? $clog2(NC) : 0;   // levels of the registered adder tree over the chains' results
    localparam NCP = 1 << TL;           // its leaves: the chains, zero-padded to a power of two
    localparam VL = CH + 4 + ((TL > 1) ? TL - 1 : 0);   // a row read at t gives its word of C at t + VL
    localparam WB = K / 8;              // bytes in one load word

    // Guard: K is a multiple of 4 CH and of 8; N = NT TN with TN and NT powers of two; M >= 2; N >= 2.
    generate
        if (K % (4 * CH) != 0 || K % 8 != 0 || N % TN != 0 || (TN & (TN - 1)) != 0 || (NT & (NT - 1)) != 0 || M < 2 || N < 2)
        begin : g_bad_param
            dsp_gemm_parameters_outside_domain u_bad ();
        end
    endgenerate

    function [8:0] sx;                  // an int8 on a 9-bit DSP port
        input [7:0] v;
        sx = {v[7], v};
    endfunction

    // The load of A: word aw of row am.
    reg [2:0]    aw;
    reg [LA-1:0] am;
    assign a_rdy = 1'b1;
    always @(posedge clk) begin
        if (reset) begin
            aw <= 3'd0; am <= {LA{1'b0}};
        end else if (a_v) begin
            aw <= aw + 3'd1;
            if (aw == 3'd7) am <= am + 1'b1;
        end
    end
    // K < 32: the 4 bytes of a bank of A arrive in 32/K words. The first words wait here.
    wire [31:0] a_st;
    generate
        if (WB < 4) begin : stage
            reg [31:0] a_q;
            always @(posedge clk) if (a_v) a_q <= {a_d, a_q[31:K]};
            assign a_st = a_q;
        end else begin : no_stage
            assign a_st = 32'd0;
        end
    endgenerate

    // The two loops: the columns of one tile, then all rows.
    reg          fetching, streaming, draining;
    reg [LD-1:0] dr;
    reg [LT-1:0] tile;
    reg [LL-1:0] ld;
    reg [LA-1:0] m;
    always @(posedge clk) begin
        if (reset) begin
            fetching <= 0; streaming <= 0; draining <= 0; dr <= 0; tile <= 0; ld <= 0; m <= 0;
        end else if (fetching) begin
            ld <= ld + 1'b1;
            if (ld == TN - 1) begin fetching <= 0; streaming <= 1; ld <= 0; end
        end else if (streaming) begin
            m <= m + 1'b1;
            if (m == M - 1) begin
                m <= 0;
                streaming <= 0;
                if (tile != NT - 1) begin
                    tile <= tile + 1'b1;
                    if (DR == 0) fetching <= 1; else begin draining <= 1; dr <= 0; end
                end else tile <= 0;
            end
        end else if (draining) begin
            dr <= dr + 1'b1;
            if (dr == DR - 1) begin draining <= 0; fetching <= 1; end
        end else if (start) fetching <= 1;
    end
    wire [LN-1:0] b_rd = (NT > 1) ? {tile, ld} : ld;

    // The memories: bank g holds bytes 4g to 4g+3 of each row of A and of each column of B.
    // The A stream fills the A banks. The b_we port writes a B bank directly: B is in the banks before the run.
    wire [K*8-1:0] a_row, b_col;
    genvar g, j, c;
    genvar k;                           // the adder tree's nodes (the lanes)
    generate
        for (g = 0; g < G; g = g + 1) begin : mem
            reg [31:0] a_mem [0:M-1];
            reg [31:0] b_mem [0:N-1];
            reg [31:0] a_q, b_q;
            if (WB >= 4) begin : wide                  // bank g is bits 32 g .. 32 g + 31 of the row = word 32 g / K
                localparam W_OF = (32 * g) / K;
                localparam B_OF = (32 * g) % K;
                always @(posedge clk) if (a_v && aw == W_OF) a_mem[am] <= a_d[B_OF +: 32];
            end else begin : narrow                    // bank g completes with word (g + 1) 32/K - 1
                localparam W_LAST = (g + 1) * (32 / K) - 1;
                always @(posedge clk) if (a_v && aw == W_LAST) a_mem[am] <= {a_d, a_st[31:K]};
            end
            always @(posedge clk) if (b_we[g]) b_mem[b_wa] <= b_wd;
            always @(posedge clk) begin
                a_q <= a_mem[m];
                b_q <= b_mem[b_rd];
            end
            assign a_row[g*32 +: 32] = a_q;
            assign b_col[g*32 +: 32] = b_q;
        end
    endgenerate

    // The A skew: position p of a chain gets its part of the row p cycles late.
    wire [K*8-1:0] a_sk;
    generate
        for (g = 0; g < G; g = g + 1) begin : skew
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

    // The valid chain: a word of C comes VL cycles after the read of its row.
    reg          ld_v;
    reg [LL-1:0] ld_d;
    reg [VL-1:0] vp, lp;
    wire         last0 = streaming && m == M - 1 && tile == NT - 1;
    always @(posedge clk) begin
        ld_v <= !reset && fetching;
        ld_d <= ld;
        vp <= reset ? {VL{1'b0}} : {vp, streaming};
        lp <= reset ? {VL{1'b0}} : {lp, last0};
    end
    assign c_v  = vp[VL-1];
    assign done = lp[VL-1];

    // The lanes.
    generate
        for (j = 0; j < TN; j = j + 1) begin : lane
            reg  [K*8-1:0] b_t;                       // this lane's column of the tile
            always @(posedge clk) if (ld_v && ld_d == j) b_t <= b_col;
            wire [63:0] link [0:G];
            wire [63:0] res  [0:G-1];
            for (g = 0; g < G; g = g + 1) begin : d
                if (g % CH == 0) begin : head         // the first chainin of a chain is open (no routing on chain pins)
                    int_sop_4 u (.clk(clk), .reset(reset), .mode_sigs(12'd0),
                        .ax(sx(a_sk[(4*g+0)*8 +: 8])), .ay(sx(b_t[(4*g+0)*8 +: 8])),
                        .bx(sx(a_sk[(4*g+1)*8 +: 8])), .by(sx(b_t[(4*g+1)*8 +: 8])),
                        .cx(sx(a_sk[(4*g+2)*8 +: 8])), .cy(sx(b_t[(4*g+2)*8 +: 8])),
                        .dx(sx(a_sk[(4*g+3)*8 +: 8])), .dy(sx(b_t[(4*g+3)*8 +: 8])),
                        .result(res[g]), .chainout(link[g+1]));
                end else begin : tail
                    int_sop_4 u (.clk(clk), .reset(reset), .mode_sigs(12'd0),
                        .ax(sx(a_sk[(4*g+0)*8 +: 8])), .ay(sx(b_t[(4*g+0)*8 +: 8])),
                        .bx(sx(a_sk[(4*g+1)*8 +: 8])), .by(sx(b_t[(4*g+1)*8 +: 8])),
                        .cx(sx(a_sk[(4*g+2)*8 +: 8])), .cy(sx(b_t[(4*g+2)*8 +: 8])),
                        .dx(sx(a_sk[(4*g+3)*8 +: 8])), .dy(sx(b_t[(4*g+3)*8 +: 8])),
                        .chainin(link[g]), .result(res[g]), .chainout(link[g+1]));
                end
            end
    // The sum of the chain results: a binary tree with a register at each level.
    // A sum with no register was too slow (79 MHz with 8 chains, the build of 2026-11-10).
    // Then the shift and the saturation.
            wire signed [SW-1:0]   sum;
            wire [SW*(2*NCP-1)-1:0] tr;
            for (k = 0; k < NCP; k = k + 1) begin : leaf
                if (k < NC) begin : chain_k
                    assign tr[(NCP-1+k)*SW +: SW] = res[(k+1)*CH-1][SW-1:0];
                end else begin : zero
                    assign tr[(NCP-1+k)*SW +: SW] = {SW{1'b0}};
                end
            end
            for (k = 0; k < NCP - 1; k = k + 1) begin : node
                reg signed [SW-1:0] s;
                always @(posedge clk) s <= $signed(tr[(2*k+1)*SW +: SW]) + $signed(tr[(2*k+2)*SW +: SW]);
                assign tr[k*SW +: SW] = s;
            end
            if (NCP == 1) begin : one
                reg signed [SW-1:0] s;
                always @(posedge clk) s <= $signed(tr[SW-1:0]);
                assign sum = s;
            end else begin : root
                assign sum = $signed(tr[SW-1:0]);
            end
            wire signed [SW-1:0] sh = sum >>> SHIFT;
            wire over  = !sh[SW-1] && |sh[SW-2:7];
            wire under =  sh[SW-1] && !(&sh[SW-2:7]);
            always @(posedge clk) c_d[j*8 +: 8] <= over ? 8'h7f : under ? 8'h80 : sh[7:0];
        end
    endgenerate
endmodule

// dsp_proj: One projection on DSPs: dsp_gemm, and a buffer that sends Y in row order after the GEMM.
module dsp_proj #(                       // one parameter on each line: the top generator reads this header
    parameter NTOK = 128,                // n: the token rows of X
    parameter DM = 128,                  // d_model: the inner dimension
    parameter D = 64,                    // d: the columns of W
    parameter TN = 8,                    // lanes = values in one output word; TN = Q
    parameter CH = 4,                    // DSPs in one chain
    parameter SHIFT = $clog2(DM),        // right shift before the saturation to int8
    parameter Q = 8                      // bytes in one output word
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              x_v,        // a row of X: 8 words of DM bits
    input  wire [DM-1:0]     x_d,
    output wire              x_rdy,
    input  wire [DM/4-1:0]   w_we,       // the W memory: one write enable for each bank. W is there before the run.
    input  wire [$clog2(D)-1:0] w_a,     // the column of W
    input  wire [31:0]       w_d,        // the 4 bytes of the bank: bytes 4g to 4g+3 of the column
    input  wire              start,
    output reg               y_v,        // the rows of Y: D/Q words of Q bytes each, push
    output reg  [Q*8-1:0]    y_d,
    output reg               done
);
    localparam NT = D / TN;              // words in one row = the engine's column tiles
    localparam LT = (NT > 1) ? $clog2(NT) : 1;
    localparam LM = $clog2(NTOK);
    localparam YD = NTOK * NT;           // words in the Y buffer
    localparam LY = $clog2(YD);

    // Guard: TN = Q, D is a multiple of TN, NT is a power of two, and the buffer has two words or more.
    generate
        if (TN != Q || D % TN != 0 || (NT & (NT - 1)) != 0 || NTOK < 2 || YD < 2) begin : g_bad_param
            dsp_proj_parameters_outside_domain u_bad ();
        end
    endgenerate

    // The engine: x is its A and w is its B. Its words of C come in tile order.
    wire            c_v, gemm_done;
    wire [TN*8-1:0] c_d;
    dsp_gemm #(.M(NTOK), .K(DM), .N(D), .TN(TN), .CH(CH), .SHIFT(SHIFT)) u_gemm (
        .clk(clk), .reset(reset), .start(start),
        .a_v(x_v), .a_d(x_d), .a_rdy(x_rdy),
        .b_we(w_we), .b_wa(w_a), .b_wd(w_d),
        .c_v(c_v), .c_d(c_d), .done(gemm_done));

    // The write side: the word of tile wt and row wm goes to the address {wm, wt}.
    reg [LM-1:0] wm;
    reg [LT-1:0] wt;
    always @(posedge clk) begin
        if (reset) begin
            wm <= {LM{1'b0}}; wt <= {LT{1'b0}};
        end else if (c_v) begin
            if (wm == NTOK - 1) begin
                wm <= {LM{1'b0}};
                wt <= (wt == NT - 1) ? {LT{1'b0}} : wt + 1'b1;
            end else wm <= wm + 1'b1;
        end
    end
    wire [LY-1:0] wa;
    generate
        if (NT > 1) begin : addr
            assign wa = {wm, wt};
        end else begin : addr1
            assign wa = wm;
        end
    endgenerate

    // The read side: after gemm_done it reads the YD words in address order, one in each cycle.
    reg          rd_v;
    reg [LY-1:0] rp;
    wire         rd_last = rd_v & (rp == YD - 1);
    always @(posedge clk) begin
        if (reset) begin
            rd_v <= 1'b0; rp <= {LY{1'b0}};
        end else if (gemm_done) begin
            rd_v <= 1'b1; rp <= {LY{1'b0}};
        end else if (rd_v) begin
            rp <= rd_last ? {LY{1'b0}} : rp + 1'b1;
            if (rd_last) rd_v <= 1'b0;
        end
    end

    // The buffer: one memory. The engine writes it and the output stream reads it.
    reg [Q*8-1:0] ybuf [0:YD-1];
    always @(posedge clk) if (c_v) ybuf[wa] <= c_d;
    always @(posedge clk) y_d <= ybuf[rp];

    // The output valid, the last word, and done one cycle after the last word.
    reg y_last;
    always @(posedge clk) begin
        y_v    <= ~reset & rd_v;
        y_last <= ~reset & rd_last;
        done   <= ~reset & y_last;
    end
endmodule
