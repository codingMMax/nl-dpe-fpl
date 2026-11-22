// dsp_study/dpe/softmax.v — the online softmax of the DPE-based head, with its accumulator.
// Function: the softmax over the scores, block by block, and the sum of P V. EXP and LOG are on crossbars.
// Top module: dpe_online_softmax. It connects softmax_online_top and softmax_online_acc as att_head does.
// Source: the text of rtl/vtr/ (softmax_online_top.v, softmax_online_acc.v, att_fifo.v), plus the top module.
// Difference from rtl/vtr: softmax_online_xfeed and softmax_online_carry write two clamps as bit tests.
// scripts/check_modules.py checks that the other modules are identical, and it permits these two.
// Hardware at BERT-Tiny (128, 128, 64) with the 128x64 crossbar: 20 crossbars.
// Cycles: from the legacy simulator (scripts/dpe_cycles.py). This study does not simulate this file in iverilog.
// The full description is in rtl/spec/softmax.md and rtl/spec/softmax_acc.md.

// att_fifo: A first-in first-out buffer between two stages of the head. It has one write port and one read port.
`timescale 1ns / 1ps
module att_fifo #(
    parameter W     = 40,
    parameter DEPTH = 512,                     // >= 2
    parameter AW    = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input  wire          clk,
    input  wire          reset,
    input  wire          wr_en,
    input  wire [W-1:0]  wr_data,
    input  wire          rd_en,
    output reg  [W-1:0]  rd_data,
    output reg  [AW:0]   count,
    output reg           overflow,
    output reg           underflow
);
    generate
        if (DEPTH < 2) begin : g_bad_param
            att_fifo_parameter_outside_domain u_bad ();
        end
    endgenerate
    reg [W-1:0]  mem [0:DEPTH-1];
    reg [AW-1:0] wp, rp;
    always @(posedge clk) begin
        if (wr_en) mem[wp] <= wr_data;
        if (rd_en) rd_data <= mem[rp];
    end
    always @(posedge clk) begin
        if (reset) begin
            wp <= 0; rp <= 0; count <= 0; overflow <= 1'b0; underflow <= 1'b0;
        end
        else begin
            if (wr_en) wp <= (wp == DEPTH - 1) ? {AW{1'b0}} : wp + 1'b1;
            if (rd_en) rp <= (rp == DEPTH - 1) ? {AW{1'b0}} : rp + 1'b1;
            count <= count + (wr_en ? 1'b1 : 1'b0) - (rd_en ? 1'b1 : 1'b0);
            if (wr_en && !rd_en && count == DEPTH) overflow <= 1'b1;
            if (rd_en && count == 0) underflow <= 1'b1;
        end
    end
endmodule

// softmax_online_dpe: One crossbar with identity weights and a fixed ACAM mode.
`timescale 1ns / 1ps
module softmax_online_dpe #(
    parameter R = 256,
    parameter C = 256,
    parameter P = 8,
    parameter [1:0] MODE = 2'b10,
    parameter RU = R,                  // P29 pass extent: rows loaded, columns drained
    parameter CU = C
) (
    input  wire         clk,
    input  wire         reset,
    input  wire [R-1:0] data_in,
    input  wire         w_buf_en,
    output wire         ready,
    output wire [C-1:0] data_out,
    output wire         done,
    output wire         full
);
    dpe u_dpe (
        .clk(clk), .reset(reset),
        .data_in(data_in), .nl_dpe_control(MODE),
        .shift_add_control(1'b0), .w_buf_en(w_buf_en),
        .shift_add_bypass(1'b0), .load_output_reg(1'b0),
        .load_input_reg(1'b0),
        .MSB_SA_Ready(ready), .data_out(data_out), .dpe_done(done),
        .reg_full(full)
    );
endmodule

// softmax_online_ohmux: A one-hot select of N words.
module softmax_online_ohmux #(
    parameter N = 4,
    parameter W = 8
) (
    input  wire [N-1:0]   sel,
    input  wire [N*W-1:0] in,
    output wire [W-1:0]   out
);
    genvar k, n;
    generate
        for (k = 0; k < W; k = k + 1) begin : g_bit
            wire [N-1:0] col;
            for (n = 0; n < N; n = n + 1) begin : g_n
                assign col[n] = sel[n] & in[n*W + k];
            end
            assign out[k] = |col;
        end
    endgenerate
endmodule

// softmax_online_popcnt: The number of set bits of a word, as an adder tree.
module softmax_online_popcnt #(
    parameter W = 16
) (
    input  wire [W-1:0]         x,
    output wire [$clog2(W):0]   n
);
    localparam L = $clog2(W);
    function integer off;                      // the first bit of level l (level l: W >> l counts of l + 1 bits)
        input integer l;
        integer i;
        begin
            off = 0;
            for (i = 0; i < l; i = i + 1) off = off + (W >> i) * (i + 1);
        end
    endfunction
    wire [off(L + 1)-1:0] t;
    assign t[0 +: W] = x;
    genvar gl, gk;
    generate
        for (gl = 0; gl < L; gl = gl + 1) begin : g_lvl
            localparam OI = off(gl), OO = off(gl + 1), NO = W >> (gl + 1), WI = gl + 1;
            for (gk = 0; gk < NO; gk = gk + 1) begin : g_k
                assign t[OO + gk*(WI+1) +: WI+1] = t[OI + 2*gk*WI +: WI] + t[OI + (2*gk+1)*WI +: WI];
            end
        end
    endgenerate
    assign n = t[off(L) +: L+1];
endmodule

// softmax_online_instage: The input stage of the softmax: one FIFO for each input channel, and the reader of the
//   tiles.
module softmax_online_instage #(
    parameter S_CH = 1,
    parameter I    = 64,
    parameter P    = 8,
    parameter NWB  = 2,
    parameter DFW  = 5
) (
    input  wire              clk,
    input  wire              reset,
    input  wire [S_CH-1:0]   s_v,
    input  wire [S_CH*I-1:0] s_d,
    input  wire              open_ok,
    output wire              open,
    output reg               s_cr,
    output wire              out_v,
    output wire [I-1:0]      out_d
);
    localparam Q_W = I / 8;
    localparam PW  = $clog2(P);
    localparam NWW = $clog2(NWB + 1);

    // ---------------- FIFOs ----------------------------------------------
    wire [S_CH-1:0]   ne, rd_ch;
    wire [S_CH*I-1:0] rq_all;
    genvar gc;
    generate
        for (gc = 0; gc < S_CH; gc = gc + 1) begin : g_f
            reg [DFW:0] wp, rp;
            reg [I-1:0] mem [0:(1 << DFW) - 1];
            reg [I-1:0] rq;
            always @(posedge clk) begin
                if (reset) begin wp <= 0; rp <= 0; end
                else begin
                    if (s_v[gc])   wp <= wp + 1'b1;
                    if (rd_ch[gc]) rp <= rp + 1'b1;
                end
            end
            always @(posedge clk) begin
                if (s_v[gc]) mem[wp[DFW-1:0]] <= s_d[gc*I +: I];
                rq <= mem[rp[DFW-1:0]];
            end
            assign ne[gc] = (wp != rp);
            assign rq_all[gc*I +: I] = rq;
        end
    endgenerate

    // ---------------- reader ----------------------------------------------
    reg            act;
    reg [PW-1:0]   c;
    reg [NWW-1:0]  w;
    reg [S_CH-1:0] fsel;                       // one-hot: the FIFO of window w
    wire [S_CH-1:0] fnext = (fsel << 1) | (fsel >> (S_CH - 1));
    wire           rd     = act && (|(ne & fsel));
    wire           c_last = (c == P - 1);
    wire           w_last = (w == NWB - 1);
    assign open  = !act && open_ok && ne[0];
    assign rd_ch = rd ? fsel : {S_CH{1'b0}};
    always @(posedge clk) begin
        if (reset) begin
            act <= 1'b0; c <= 0; w <= 0; fsel <= 1; s_cr <= 1'b0;
        end
        else begin
            s_cr <= rd && c_last && w_last;
            if (open) begin
                act <= 1'b1; c <= 0; w <= 0; fsel <= 1;
            end
            else if (rd) begin
                if (c_last) begin
                    c <= 0;
                    fsel <= fnext;
                    if (w_last) begin act <= 1'b0; w <= 0; end
                    else w <= w + 1'b1;
                end
                else c <= c + 1'b1;
            end
        end
    end

    // ---------------- the registered read: the word read at r is the core's word at r + 1 (RD_LAT) -------------
    // E4 carries value words (the trims of 2026-10-23): word c of a window is bytes c*Q_W .. of the window, as the
    // core takes them, so no corner-turn
    reg            p_v;
    reg [S_CH-1:0] p_sel;
    always @(posedge clk) begin
        p_v   <= !reset && rd;
        p_sel <= fsel;
    end
    softmax_online_ohmux #(.N(S_CH), .W(I)) u_sel (.sel(p_sel), .in(rq_all), .out(out_d));
    assign out_v = p_v;
endmodule

// softmax_online_store: The store of the score blocks: a ring of memory banks.
module softmax_online_store #(
    parameter I   = 64,
    parameter P   = 8,
    parameter NB  = 2,
    parameter DW  = 4,
    parameter BAW = 5
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              ld_valid,
    input  wire [I-1:0]      ld_data,
    input  wire [NB*BAW-1:0] rd_addr,
    output wire [NB*I-1:0]   rd_data
);
    localparam LNB = $clog2(NB);
    localparam LDW = $clog2(DW);
    localparam PW  = $clog2(P);
    localparam GW  = LNB + LDW + 1;
    reg [GW-1:0] t_g;                          // the incoming word's window (low bits)
    reg [PW-1:0] t_c;                          // its word in the window
    always @(posedge clk) begin
        if (reset) begin t_g <= 0; t_c <= 0; end
        else if (ld_valid) begin
            t_c <= t_c + 1'b1;
            if (t_c == P - 1) t_g <= t_g + 1'b1;
        end
    end
    wire [BAW-1:0] addr = (((t_g >> LNB) & (DW - 1)) << PW) | t_c;
    reg            w_we;
    reg [LNB-1:0]  w_b;
    reg [BAW-1:0]  w_a;
    reg [I-1:0]    w_d;
    always @(posedge clk) begin
        w_we <= !reset && ld_valid;
        w_b  <= t_g[LNB-1:0];
        w_a  <= addr;
        w_d  <= ld_data;
    end
    genvar gb;
    generate
        for (gb = 0; gb < NB; gb = gb + 1) begin : g_b
            reg [I-1:0] mem [0:DW*P-1];
            reg [I-1:0] rq;
            always @(posedge clk) begin
                if (w_we && w_b == gb) mem[w_a] <= w_d;
                rq <= mem[rd_addr[gb*BAW +: BAW]];
            end
            assign rd_data[gb*I +: I] = rq;
        end
    endgenerate
endmodule

// softmax_online_loadmax: The row maxima of a block. The module computes them while the block arrives.
module softmax_online_loadmax #(
    parameter S   = 64,
    parameter BKV = 16,
    parameter Q_W = 8,
    parameter MCW = 3
) (
    input  wire             clk,
    input  wire             reset,
    input  wire             ld_valid,
    input  wire [8*Q_W-1:0] ld_data,
    output reg  [8*S-1:0]   mn0,
    output reg  [8*S-1:0]   mn1,
    output reg  [9*S-1:0]   la0,
    output reg  [9*S-1:0]   la1,
    output reg  [MCW-1:0]   max_cnt,
    output reg              blk_done,
    output reg              blk_par,
    output reg              blk_first
);
    localparam G      = (Q_W < BKV) ? Q_W : BKV;
    localparam L      = $clog2(G);
    localparam NGR    = Q_W / G;                // rows completed by a row's last word
    localparam WPR    = BKV / G;                // words per row
    localparam STREAM = (S * BKV) / Q_W;        // words per block
    localparam SW     = $clog2(STREAM + 1);
    localparam NRG    = S / NGR;                // row groups (written together)

    function signed [7:0] smax;
        input signed [7:0] a, b;
        smax = (a > b) ? a : b;
    endfunction
    function integer lo;                        // the first bit of tree level l
        input integer l;
        integer i;
        begin
            lo = 0;
            for (i = 0; i < l; i = i + 1) lo = lo + 8 * (Q_W >> i);
        end
    endfunction

    // the input register
    reg             m0_v, m0_first, m0_last, m0_blast;
    reg [8*Q_W-1:0] m0_d;
    reg [SW-1:0]    t_i;                         // the incoming word's index in the block
    always @(posedge clk) begin
        if (reset) begin m0_v <= 1'b0; t_i <= 0; end
        else begin
            m0_v <= ld_valid;
            if (ld_valid) t_i <= (t_i == STREAM - 1) ? {SW{1'b0}} : t_i + 1'b1;
        end
        m0_d     <= ld_data;
        m0_first <= ((t_i & (WPR - 1)) == 0);
        m0_last  <= ((t_i & (WPR - 1)) == WPR - 1);
        m0_blast <= (t_i == STREAM - 1);
    end

    // the max tree: level l holds Q_W >> l maxima; the control travels with it
    wire [lo(L + 1)-1:0] tv;
    wire [L:0]           cv, cf, cl, cb;
    assign tv[0 +: 8*Q_W] = m0_d;
    assign cv[0] = m0_v;
    assign cf[0] = m0_first;
    assign cl[0] = m0_last;
    assign cb[0] = m0_blast;
    genvar gl;
    generate
        for (gl = 0; gl < L; gl = gl + 1) begin : g_lvl
            localparam OI = lo(gl), OO = lo(gl + 1), NO = Q_W >> (gl + 1);
            reg [8*NO-1:0] r;
            reg            v_q, f_q, l_q, b_q;
            integer k;
            always @(posedge clk) begin
                for (k = 0; k < NO; k = k + 1)
                    r[k*8 +: 8] <= smax(tv[OI + 2*k*8 +: 8], tv[OI + (2*k+1)*8 +: 8]);
                v_q <= !reset && cv[gl];
                f_q <= cf[gl];
                l_q <= cl[gl];
                b_q <= cb[gl];
            end
            assign tv[OO +: 8*NO] = r;
            assign cv[gl+1] = v_q;
            assign cf[gl+1] = f_q;
            assign cl[gl+1] = l_q;
            assign cb[gl+1] = b_q;
        end
    endgenerate

    // the running max with m
    wire           f_v = cv[L], f_first = cf[L], f_last = cl[L], f_blast = cb[L];
    reg [MCW-1:0]  cb3;                          // the block in the run
    wire           bfirst = (cb3 == 0);
    wire           par    = cb3[0];
    reg  [8*S-1:0] m_q;                          // the ring: the completing rows at the head
    reg  signed [7:0] run;                       // the running max of the row in progress (WPR > 1)
    reg  [NRG-1:0] rp_oh;                        // the completing row group (one-hot)
    wire [8*NGR-1:0] mnv;
    wire [9*NGR-1:0] lav;
    genvar gj, gr;
    generate
        for (gj = 0; gj < NGR; gj = gj + 1) begin : g_r
            wire signed [7:0] gm   = tv[lo(L) + gj*8 +: 8];
            wire signed [7:0] mo   = m_q[gj*8 +: 8];
            wire signed [7:0] prev = f_first ? (bfirst ? 8'sh80 : mo) : run;
            wire signed [7:0] nv   = smax(prev, gm);
            assign mnv[gj*8 +: 8] = nv;
            assign lav[gj*9 +: 9] = bfirst ? 9'sd0 : ($signed({mo[7], mo}) - $signed({nv[7], nv}));
        end
        for (gr = 0; gr < S; gr = gr + 1) begin : g_w
            always @(posedge clk)
                if (f_v && f_last && rp_oh[gr / NGR]) begin
                    if (par) begin
                        mn1[gr*8 +: 8] <= mnv[(gr % NGR)*8 +: 8];
                        la1[gr*9 +: 9] <= lav[(gr % NGR)*9 +: 9];
                    end
                    else begin
                        mn0[gr*8 +: 8] <= mnv[(gr % NGR)*8 +: 8];
                        la0[gr*9 +: 9] <= lav[(gr % NGR)*9 +: 9];
                    end
                end
        end
    endgenerate
    always @(posedge clk) begin
        if (reset) begin
            cb3 <= 0; max_cnt <= 0; rp_oh <= 1; blk_done <= 1'b0;
        end
        else begin
            blk_done <= 1'b0;
            if (f_v) begin
                run <= mnv[7:0];
                if (f_last) begin
                    m_q   <= {mnv, m_q[8*S-1:8*NGR]};                  // rotate: the next rows to the head
                    rp_oh <= rp_oh[NRG-1] ? {{(NRG-1){1'b0}}, 1'b1} : rp_oh << 1;
                    if (f_blast) begin
                        cb3       <= cb3 + 1'b1;
                        max_cnt   <= max_cnt + 1'b1;
                        blk_done  <= 1'b1;
                        blk_par   <= par;
                        blk_first <= bfirst;
                    end
                end
            end
        end
    end
endmodule

// softmax_online_xfeed: The feed of one EXP crossbar. It starts each window of scores when the row maxima of its
//   block are done.
module softmax_online_xfeed #(
    parameter CX    = 0,
    parameter N_EXP = 1,
    parameter S     = 64,
    parameter BKV   = 16,
    parameter R     = 256,
    parameter C     = 256,
    parameter P     = 8,
    parameter NWB   = 4,
    parameter B     = 4,
    parameter NB    = 2,
    parameter DW    = 4,
    parameter BAW   = 5,
    parameter MCW   = 3,
    parameter SPW   = 12
) (
    input  wire                         clk,
    input  wire                         reset,          // run clear (re-arm) + power-on reset
    input  wire                         dpe_reset,      // power-on reset of the crossbar and of the pass spacing
    input  wire [MCW-1:0]               max_cnt,
    input  wire [8*S-1:0]               mn0,
    input  wire [8*S-1:0]               mn1,
    output wire [BAW-1:0]               rd_addr,
    input  wire [(NB/N_EXP)*((R < C) ? R : C)-1:0] rd_data,
    output wire                         lp_valid,
    output wire [((R < C) ? R : C)-1:0] lp_data,
    output wire                         sp_we,
    output wire                         sp_par,
    output wire [$clog2(NWB+1)-1:0]     sp_w,
    output wire [(((R < C) ? R : C) / BKV)*SPW-1:0] sp_sum
);
    localparam I     = (R < C) ? R : C;
    localparam Q_W   = I / 8;
    localparam LQ    = $clog2(Q_W);
    localparam PWR   = B * NWB;                    // windows per run
    localparam NWC   = PWR / N_EXP;                // this crossbar's windows per run
    localparam LNB   = $clog2(NB);
    localparam LNWB  = $clog2(NWB);
    localparam LB    = $clog2(BKV);
    localparam RWIN  = I / BKV;                    // rows per window
    localparam GW    = $clog2(PWR + N_EXP + 1);
    localparam NBX   = NB / N_EXP;                 // banks this crossbar reads (2 when N_EXP = 1)
    localparam PWB   = $clog2(P);
    localparam NWW   = $clog2(NWB + 1);

    // ---------------- the crossbar --------------------------------------------
    wire           x_ready, x_done, x_full;
    wire [C-1:0]   x_out;
    wire           bv;
    wire [I-1:0]   bplane;
    wire [R-1:0]   x_in = bplane;                   // rows >= I read 0
    softmax_online_dpe #(.R(R), .C(C), .P(P), .MODE(2'b10), .RU(I), .CU(I)) u_x (
        .clk(clk), .reset(dpe_reset), .data_in(x_in), .w_buf_en(bv),
        .ready(x_ready), .data_out(x_out), .done(x_done), .full(x_full));
    assign lp_valid = bv;
    assign lp_data  = bplane;

    // ---------------- the window reader ----------------------------------------
    reg            p_act;                           // windows remain in this run
    reg [GW-1:0]   p_g;                             // the next window
    reg            rd_on;
    reg [PWB-1:0]  rd_c;                            // the next word
    reg [3:0]      cool;                            // cycles until the next window may start
    wire [GW-1:0]  p_blk = p_g >> LNWB;
    wire           go_rd = p_act && !rd_on && (cool == 0) && (max_cnt > p_blk);
    wire           r_v   = go_rd || rd_on;
    wire [PWB-1:0] c_now = rd_on ? rd_c : {PWB{1'b0}};
    wire [BAW-1:0] base  = ((p_g >> LNB) & (DW - 1)) << PWB;
    assign rd_addr = base | c_now;
    always @(posedge clk) begin
        if (reset) begin
            p_act <= (NWC > 0); p_g <= CX; rd_on <= 1'b0; rd_c <= 0;
        end
        else if (r_v) begin
            if (c_now == P - 1) begin
                rd_on <= 1'b0;
                rd_c  <= 0;
                p_g   <= p_g + N_EXP;
                if (p_g + N_EXP >= PWR) p_act <= 1'b0;
            end
            else begin
                rd_on <= 1'b1;
                rd_c  <= c_now + 1'b1;
            end
        end
    end
    always @(posedge clk) begin
        if (dpe_reset)       cool <= 0;
        else if (go_rd)      cool <= P + 1;         // the next window at s + P + 2 at the earliest
        else if (cool != 0)  cool <= cool - 1'b1;
    end
    // the window's rows' m_new, registered at s
    reg  [8*RWIN-1:0] slice, slice_n;
    integer jw;
    always @(*) begin
        slice_n = 0;
        for (jw = 0; jw < NWB; jw = jw + 1)
            if ((p_g & (NWB - 1)) == jw)
                slice_n = p_blk[0] ? mn1[jw*RWIN*8 +: RWIN*8] : mn0[jw*RWIN*8 +: RWIN*8];
    end
    always @(posedge clk) if (go_rd) slice <= slice_n;

    // ---------------- s - m_new, the clamp (FEED_REG: the registered read, the registered result) -------------
    reg            a_v;
    reg [PWB-1:0]  a_c;
    reg            a_bk;                            // the bank (NBX = 2)
    always @(posedge clk) begin
        a_v  <= !reset && r_v;
        a_c  <= c_now;
        a_bk <= p_g[0];
    end
    wire [I-1:0] rword = (NBX > 1 && a_bk) ? rd_data[(NBX-1)*I +: I] : rd_data[0 +: I];
    reg  [8*Q_W-1:0] sub_w;
    reg  signed [8:0] dd;
    reg  signed [7:0] mrow;
    integer js, jr;
    always @(*) begin
        sub_w = 0;
        for (js = 0; js < Q_W; js = js + 1) begin
            mrow = 0;
            for (jr = 0; jr < RWIN; jr = jr + 1)
                if (((({{(LB+LQ){1'b0}}, a_c} << LQ) | js) >> LB) == jr) mrow = slice[jr*8 +: 8];
            dd = $signed(rword[js*8 +: 8]) - mrow;
            sub_w[js*8 +: 8] = (dd[8] && !dd[7]) ? 8'h80 : dd[7:0];   // side study: bit test, the same function; Parmys folds the compare
        end
    end
    reg            b_v;
    reg [PWB-1:0]  b_c;
    reg [8*Q_W-1:0] sq;
    always @(posedge clk) begin
        b_v <= !reset && a_v;
        b_c <= a_c;
        sq  <= sub_w;
    end

    // ---------------- the corner-turn: two buffers of I bytes; the burst shifts its buffer one bit per plane --------
    reg            fb;                              // the buffer being filled
    wire [1:0]     on_w;
    wire [2*I-1:0] pl_w;
    always @(posedge clk) begin
        if (reset) fb <= 1'b0;
        else if (b_v && b_c == P - 1) fb <= !fb;
    end
    genvar gb, ge;
    generate
        for (gb = 0; gb < 2; gb = gb + 1) begin : g_ct
            reg [8*I-1:0] by;                       // byte e of the window at bits e*8 +: 8
            reg           on;                       // bursting
            reg [PWB-1:0] k;                        // the burst's plane
            wire          wr = b_v && (fb == gb);
            integer q;
            always @(posedge clk) begin
                if (dpe_reset) begin on <= 1'b0; k <= 0; end
                else if (wr && b_c == P - 1) begin on <= 1'b1; k <= 0; end
                else if (on) begin
                    if (k == P - 1) on <= 1'b0;
                    k <= k + 1'b1;
                end
                for (q = 0; q < P; q = q + 1)
                    if (wr && b_c == q) by[q*Q_W*8 +: Q_W*8] <= sq;
                if (on) by <= by >> 1;              // plane b: bit b of every byte at the byte's bit 0
            end
            for (ge = 0; ge < I; ge = ge + 1) begin : g_e
                assign pl_w[gb*I + ge] = by[ge*8];
            end
            assign on_w[gb] = on;
        end
    endgenerate
    assign bv     = |on_w;
    assign bplane = on_w[1] ? pl_w[I +: I] : pl_w[0 +: I];

    // ---------------- the drain's row sums ----------------------------------------------------------------------
    reg [PWB-1:0]  db;                              // the drain plane
    reg [GW-1:0]   dg;                              // the window being drained
    always @(posedge clk) begin
        if (reset) begin db <= 0; dg <= CX; end
        else if (x_full) begin
            db <= db + 1'b1;
            if (db == P - 1) dg <= dg + N_EXP;
        end
    end
    wire [GW-1:0] dg_blk = dg >> LNWB;
    // the count register: per row of the window, its set bits in the plane
    wire [RWIN*(LB+1)-1:0] cnt_w;
    genvar gc;
    generate
        for (gc = 0; gc < RWIN; gc = gc + 1) begin : g_cnt
            softmax_online_popcnt #(.W(BKV)) u_pc (.x(x_out[gc*BKV +: BKV]), .n(cnt_w[gc*(LB+1) +: LB+1]));
        end
    endgenerate
    reg                   c_v, c_last, c_par;
    reg [PWB-1:0]         c_b;
    reg [NWW-1:0]         c_w;
    reg [RWIN*(LB+1)-1:0] cnt;
    always @(posedge clk) begin
        c_v    <= !reset && x_full;
        c_b    <= db;
        c_last <= (db == P - 1);
        c_par  <= dg_blk[0];
        c_w    <= dg & (NWB - 1);
        cnt    <= cnt_w;
    end
    // the weighted add: sum += count << b (the sum restarts at plane 0)
    reg                 s_v, s_last, s_par;
    reg [NWW-1:0]       s_w;
    reg [RWIN*SPW-1:0]  acc;
    reg [SPW-1:0]       cx, cs;
    integer ja;
    always @(posedge clk) begin
        s_v    <= !reset && c_v;
        s_last <= c_last;
        s_par  <= c_par;
        s_w    <= c_w;
        if (c_v)
            for (ja = 0; ja < RWIN; ja = ja + 1) begin
                cx = cnt[ja*(LB+1) +: LB+1];
                case (c_b)
                    3'd0:    cs = cx;
                    3'd1:    cs = cx << 1;
                    3'd2:    cs = cx << 2;
                    3'd3:    cs = cx << 3;
                    3'd4:    cs = cx << 4;
                    3'd5:    cs = cx << 5;
                    3'd6:    cs = cx << 6;
                    default: cs = cx << 7;
                endcase
                acc[ja*SPW +: SPW] <= ((c_b == 0) ? {SPW{1'b0}} : acc[ja*SPW +: SPW]) + cs;
            end
    end
    // the window add: the window's row sums, written into the block's sp table by the top
    assign sp_we  = s_v && s_last;
    assign sp_par = s_par;
    assign sp_w   = s_w;
    assign sp_sum = acc;
endmodule

// softmax_online_wfeed: One carry crossbar. Its input planes come from the carry register. Its output planes go to
//   the carry tables.
module softmax_online_wfeed #(
    parameter S   = 64,
    parameter R   = 256,
    parameter C   = 256,
    parameter P   = 8,
    parameter [1:0] MODE = 2'b10
) (
    input  wire         clk,
    input  wire         dpe_reset,
    input  wire [S-1:0] d,
    input  wire         v,
    output wire         full,
    output wire [S-1:0] q
);
    wire         ready, ddone;
    wire [C-1:0] dout;
    wire [R-1:0] din = d;                           // rows >= S read 0
    softmax_online_dpe #(.R(R), .C(C), .P(P), .MODE(MODE), .RU(S), .CU(S)) u_x (
        .clk(clk), .reset(dpe_reset), .data_in(din), .w_buf_en(v),
        .ready(ready), .data_out(dout), .done(ddone), .full(full));
    assign q = dout[S-1:0];
endmodule

// softmax_online_carry: The carry update of each block, in block order.
module softmax_online_carry #(
    parameter S   = 64,
    parameter B   = 4,
    parameter R   = 256,
    parameter C   = 256,
    parameter P   = 8,
    parameter SPW = 12,
    parameter MCW = 3,
    parameter LN  = 6                  // log2 of the key length N (mean shift)
) (
    input  wire             clk,
    input  wire             reset,
    input  wire             dpe_reset,
    input  wire [MCW-1:0]   max_cnt,
    input  wire [1:0]       sp_full,
    input  wire [SPW*S-1:0] sp0,
    input  wire [SPW*S-1:0] sp1,
    input  wire [9*S-1:0]   la0,
    input  wire [9*S-1:0]   la1,
    output reg  [1:0]       sp_clr,
    output reg  [MCW-1:0]   ret_cnt,
    output wire [8*S-1:0]   ll_q,
    output reg              done
);
    localparam [1:0] ST_WAIT = 2'd0, ST_CEXP = 2'd1, ST_LOG = 2'd2, ST_END = 2'd3;
    localparam PWB = $clog2(P);

    reg [1:0]     st;
    reg [MCW-1:0] cb;
    wire          par = cb[0];
    wire [MCW-1:0] cb1 = cb + 1'b1;

    // ---- the carry crossbars, fed by one plane register --------------------
    reg  [S-1:0]  pl;                  // the input plane
    reg           pv, pe;              // a plane this cycle; it goes to the carry-EXP (else the carry-LOG)
    wire          ce_full, cl_full;
    wire [S-1:0]  ce_out, cl_out;
    softmax_online_wfeed #(.S(S), .R(R), .C(C), .P(P), .MODE(2'b10)) u_cexp (
        .clk(clk), .dpe_reset(dpe_reset), .d(pl), .v(pv && pe), .full(ce_full), .q(ce_out));
    softmax_online_wfeed #(.S(S), .R(R), .C(C), .P(P), .MODE(2'b11)) u_clog (
        .clk(clk), .dpe_reset(dpe_reset), .d(pl), .v(pv && !pe), .full(cl_full), .q(cl_out));

    // ---- the drains: e and log_l, written plane by plane (LSB first) -------
    reg [PWB-1:0] ce_b, cl_b;
    reg [8*S-1:0] e_q, l_q;
    reg           e_done;              // e is whole (the cycle after the carry-EXP's last drain plane)
    wire          ret_now = cl_full && (cl_b == P - 1);
    integer jd;
    always @(posedge clk) begin
        if (dpe_reset) begin ce_b <= 0; cl_b <= 0; end
        else begin
            if (ce_full) ce_b <= ce_b + 1'b1;
            if (cl_full) cl_b <= cl_b + 1'b1;
        end
        e_done <= !reset && ce_full && (ce_b == P - 1);
        for (jd = 0; jd < S; jd = jd + 1) begin
            if (ce_full) e_q[jd*8 +: 8] <= {ce_out[jd], e_q[jd*8 + 1 +: 7]};
            if (cl_full) l_q[jd*8 +: 8] <= {cl_out[jd], l_q[jd*8 + 1 +: 7]};
        end
    end
    assign ll_q = l_q;

    // ---- the sequencer -------------------------------------------------------
    wire ok_cb  = sp_full[cb[0]] && (max_cnt > cb);
    wire ok_cb1 = sp_full[cb1[0]] && (max_cnt > cb1);
    wire dec_w  = (st == ST_WAIT) && ok_cb;                                  // block cb decided now
    wire dec_r  = (st == ST_LOG) && ret_now && (cb != B - 1) && ok_cb1;     // block cb + 1, at cb's retire
    reg  go_q;                         // the decision registered: the `wait` cycle of block cb
    always @(posedge clk) begin
        if (reset) begin
            st <= ST_WAIT; cb <= 0; ret_cnt <= 0; sp_clr <= 2'b00; done <= 1'b0; go_q <= 1'b0;
        end
        else begin
            sp_clr <= 2'b00;
            done   <= 1'b0;
            go_q   <= dec_w || dec_r;
            case (st)
                ST_WAIT:
                    if (ok_cb) st <= (cb == 0) ? ST_LOG : ST_CEXP;
                ST_CEXP:
                    if (e_done) st <= ST_LOG;
                ST_LOG:
                    if (ret_now) begin
                        sp_clr[par] <= 1'b1;
                        ret_cnt <= ret_cnt + 1'b1;
                        cb <= cb1;
                        if (cb == B - 1) begin st <= ST_END; done <= 1'b1; end
                        else if (ok_cb1) st <= ST_CEXP;
                        else st <= ST_WAIT;
                    end
                default: ;
            endcase
        end
    end

    // ---- the carry inputs: computed from the tables, registered, then planes -------------------------------------
    wire          ld_t  = go_q && (cb != 0);                  // the carry-EXP input (b > 0) at `wait`
    wire          ld_lq = (go_q && (cb == 0)) || e_done;     // the carry-LOG input at `wait` (b = 0) or e whole
    wire [9*S-1:0]   la = par ? la1 : la0;
    wire [SPW*S-1:0] sp = par ? sp1 : sp0;
    reg  [8*S-1:0]   t_vec, lq_vec;
    reg  signed [9:0] ts;
    reg  [SPW:0]     ls;
    integer jv;
    always @(*) begin
        for (jv = 0; jv < S; jv = jv + 1) begin
            ts = $signed(la[jv*9 +: 9]) + $signed(l_q[jv*8 +: 8]);
            t_vec[jv*8 +: 8] = (ts[9] && !(ts[8] && ts[7])) ? 8'h80 : ((!ts[9] && (ts[8] || ts[7])) ? 8'h7f : ts[7:0]);   // side study: bit tests
            ls = ((cb == 0) ? {(SPW+1){1'b0}} : {{(SPW-7){1'b0}}, e_q[jv*8 +: 8]}) + (sp[jv*SPW +: SPW] >> LN);
            lq_vec[jv*8 +: 8] = (ls > 127) ? 8'd127 : ls[7:0];
        end
    end
    reg [8*S-1:0] cin_q;               // the input bytes; the plane register takes their bit 0, then they shift
    reg           lg, lg_e;            // cin_q was loaded in the previous cycle (for the carry-EXP)
    reg [PWB-1:0] pk;
    integer jp;
    always @(posedge clk) begin
        if (ld_t)       cin_q <= t_vec;
        else if (ld_lq) cin_q <= lq_vec;
        else if (lg || pv) cin_q <= cin_q >> 1;
        if (lg || pv)
            for (jp = 0; jp < S; jp = jp + 1) pl[jp] <= cin_q[jp*8];
        if (reset) begin lg <= 1'b0; lg_e <= 1'b0; pv <= 1'b0; pk <= 0; end
        else begin
            lg   <= ld_t || ld_lq;
            lg_e <= ld_t;
            if (lg) begin pv <= 1'b1; pk <= 0; pe <= lg_e; end
            else if (pv) begin
                if (pk == P - 1) pv <= 1'b0;
                pk <= pk + 1'b1;
            end
        end
    end
endmodule

// softmax_online_top: The online softmax: the input stage, the EXP crossbars, the carry, and the store.
module softmax_online_top #(
    parameter S      = 64,
    parameter BKV    = 16,
    parameter N      = S,
    parameter R      = 256,
    parameter C      = 256,
    parameter P      = 8,
    parameter N_EXP  = 2,
    parameter S_CH   = 1,
    parameter LP_CAP = 2,
    parameter LA_CAP = 2,
    parameter LL_CAP = 1,
    // derived (port widths; do not override)
    parameter I      = (R < C) ? R : C
) (
    input  wire               clk,
    input  wire               reset,
    input  wire               start,
    output wire               busy,
    output reg                done,
    input  wire [S_CH-1:0]    s_v,
    input  wire [S_CH*I-1:0]  s_d,
    output wire               s_cr,
    output wire [N_EXP-1:0]   lp_v,
    output wire [N_EXP*I-1:0] lp_d,
    input  wire               lp_cr,
    output wire               la_v,
    output wire [2*S-1:0]     la_d,
    input  wire               la_cr,
    output wire               ll_v,
    output wire [S-1:0]       ll_d,
    input  wire               ll_cr
);
    localparam LS     = $clog2(S);
    localparam MCW    = $clog2(N / BKV + 2);
    localparam B      = N / BKV;
    localparam LN     = $clog2(N);
    localparam LB     = $clog2(BKV);
    localparam BLKEL  = S * BKV;
    localparam NWB    = BLKEL / I;
    localparam PW     = B * NWB;
    localparam Q_W    = I / 8;
    localparam NB     = (N_EXP < 2) ? 2 : N_EXP;
    localparam NBX    = NB / N_EXP;
    localparam DW     = (2 * NWB >= NB) ? (2 * NWB) / NB : 1;
    localparam BDEPTH = DW * P;
    localparam BAW    = $clog2(BDEPTH);
    localparam SPW    = 8 + LB;
    localparam T_W    = NWB / S_CH;
    localparam DFW    = $clog2(2 * T_W * P);
    localparam LPW    = $clog2(LP_CAP + 1);
    localparam LAW    = $clog2(LA_CAP + 1);
    localparam LLW    = $clog2(LL_CAP + 1);
    localparam RWIN   = I / BKV;                     // rows per window
    localparam LRW    = $clog2(RWIN);
    localparam NWW    = $clog2(NWB + 1);
    localparam PWB    = $clog2(P);

    // ---------------- domain guards ------------------------------------------
    generate
        if ((S & (S - 1)) != 0 || (BKV & (BKV - 1)) != 0 || (I & (I - 1)) != 0
            || (N & (N - 1)) != 0 || (N_EXP & (N_EXP - 1)) != 0 || (S_CH & (S_CH - 1)) != 0
            || BKV < 8 || BKV > N || BKV > I || S < 8 || S > I || P != 8
            || BLKEL < I || S_CH > NWB || (PW % N_EXP) != 0
            || LP_CAP < 1 || LA_CAP < 1 || LL_CAP < 1)
        begin : g_bad_param
            softmax_online_parameter_outside_domain u_bad ();
        end
    endgenerate

    // ---------------- run control ------------------------------------------------
    // `start` while not busy is registered into `rearm`; clr = power-on reset | rearm clears the run state of the
    // core (the crossbars, the input stage and the credit counters keep theirs). The run is armed from 2 cycles
    // after `start` until `done`; busy = rearm | armed (busy falling is the start port's credit).
    reg  rearm, started, done_seen;
    wire clr   = reset || rearm;
    wire armed = started && !done_seen;
    assign busy = rearm || armed;
    always @(posedge clk) begin
        if (reset) begin rearm <= 1'b0; started <= 1'b0; end
        else begin
            rearm <= start && !busy;
            if (rearm) started <= 1'b1;
        end
    end
    always @(posedge clk) begin
        if (clr) done_seen <= 1'b0;
        else if (done) done_seen <= 1'b1;
    end

    // ---------------- tile gate + credit counters --------------------------------
    wire [MCW-1:0] ret_cnt;
    wire           open, e7_go;
    reg  [MCW-1:0] rb;                         // tiles opened in this run
    reg  [LPW-1:0] lp_cnt;
    reg  [LAW-1:0] la_cnt;
    reg  [LLW-1:0] ll_cnt;
    wire           rb0     = (rb == 0);
    wire           open_ok = armed && (rb < B) && (rb < ret_cnt + 2) && (lp_cnt != 0) && (rb0 || (la_cnt != 0));
    always @(posedge clk) begin
        if (clr) rb <= 0;
        else if (open) rb <= rb + 1'b1;
    end
    always @(posedge clk) begin
        if (reset) begin lp_cnt <= LP_CAP; la_cnt <= LA_CAP; ll_cnt <= LL_CAP; end
        else begin
            lp_cnt <= lp_cnt + lp_cr - open;
            la_cnt <= la_cnt + la_cr - (open && !rb0);
            ll_cnt <= ll_cnt + ll_cr - e7_go;
        end
    end

    // ---------------- input stage ------------------------------------------------
    wire         ld_valid;
    wire [I-1:0] ld_data;
    softmax_online_instage #(.S_CH(S_CH), .I(I), .P(P), .NWB(NWB), .DFW(DFW)) u_in (
        .clk(clk), .reset(reset), .s_v(s_v), .s_d(s_d), .open_ok(open_ok), .open(open), .s_cr(s_cr),
        .out_v(ld_valid), .out_d(ld_data));

    // ---------------- store + block max --------------------------------------
    wire [NB*BAW-1:0] st_raddr;
    wire [NB*I-1:0]   st_rdata;
    softmax_online_store #(.I(I), .P(P), .NB(NB), .DW(DW), .BAW(BAW)) u_store (
        .clk(clk), .reset(clr), .ld_valid(ld_valid), .ld_data(ld_data),
        .rd_addr(st_raddr), .rd_data(st_rdata));

    wire [8*S-1:0] mn0, mn1;
    wire [9*S-1:0] la0, la1;
    wire [MCW-1:0] max_cnt;
    wire           blk_done, blk_par, blk_first;
    softmax_online_loadmax #(.S(S), .BKV(BKV), .Q_W(Q_W), .MCW(MCW)) u_lmax (
        .clk(clk), .reset(clr), .ld_valid(ld_valid), .ld_data(ld_data),
        .mn0(mn0), .mn1(mn1), .la0(la0), .la1(la1), .max_cnt(max_cnt),
        .blk_done(blk_done), .blk_par(blk_par), .blk_first(blk_first));

    // ---------------- E6: a block b >= 1's log a, one window of S rows, from the cycle after its last m_new ---------
    reg            e6_v, e6_p;
    reg  [PWB:0]   e6_k;                       // the next plane
    reg  [2*S-1:0] e6_q;
    wire           e6_go = blk_done && !blk_first;
    wire [9*S-1:0] e6_t  = (e6_go ? blk_par : e6_p) ? la1 : la0;
    wire [PWB:0]   e6_b  = e6_go ? {(PWB+1){1'b0}} : e6_k;
    wire [2*S-1:0] e6_pl;                      // plane e6_b: lane 0 = bit b of every row, lane 1 = bit 8 + b
    genvar g6;
    generate
        for (g6 = 0; g6 < S; g6 = g6 + 1) begin : g_e6
            wire [8:0] v9 = e6_t[g6*9 +: 9];
            assign e6_pl[g6]     = v9[e6_b[PWB-1:0]];
            assign e6_pl[S + g6] = (e6_b == 0) ? v9[8] : 1'b0;
        end
    endgenerate
    always @(posedge clk) begin
        if (clr) begin e6_v <= 1'b0; e6_k <= 0; end
        else if (e6_go) begin e6_v <= 1'b1; e6_k <= 1; e6_p <= blk_par; e6_q <= e6_pl; end
        else if (e6_v) begin
            if (e6_k == P) e6_v <= 1'b0;
            else begin e6_q <= e6_pl; e6_k <= e6_k + 1'b1; end
        end
    end
    assign la_v = e6_v;
    assign la_d = e6_q;

    // ---------------- EXP crossbars ------------------------------------------
    wire [N_EXP*BAW-1:0]       fx_raddr;
    wire [N_EXP-1:0]           sp_we;
    wire [N_EXP-1:0]           sp_par;
    wire [N_EXP*NWW-1:0]       sp_w;
    wire [N_EXP*RWIN*SPW-1:0]  sp_sum;
    genvar gc, gb;
    generate
        for (gc = 0; gc < N_EXP; gc = gc + 1) begin : gen_exp
            wire [NBX*I-1:0] own;
            for (gb = 0; gb < NBX; gb = gb + 1) begin : g_own
                assign own[gb*I +: I] = st_rdata[(gb*N_EXP + gc)*I +: I];
            end
            softmax_online_xfeed #(.CX(gc), .N_EXP(N_EXP), .S(S), .BKV(BKV), .R(R), .C(C), .P(P), .NWB(NWB), .B(B),
                                   .NB(NB), .DW(DW), .BAW(BAW), .MCW(MCW), .SPW(SPW)) u_feed (
                .clk(clk), .reset(clr), .dpe_reset(reset), .max_cnt(max_cnt), .mn0(mn0), .mn1(mn1),
                .rd_addr(fx_raddr[gc*BAW +: BAW]), .rd_data(own),
                .lp_valid(lp_v[gc]), .lp_data(lp_d[gc*I +: I]),
                .sp_we(sp_we[gc]), .sp_par(sp_par[gc]), .sp_w(sp_w[gc*NWW +: NWW]),
                .sp_sum(sp_sum[gc*RWIN*SPW +: RWIN*SPW]));
        end
        for (gb = 0; gb < NB; gb = gb + 1) begin : g_bank
            assign st_raddr[gb*BAW +: BAW] = fx_raddr[(gb % N_EXP)*BAW +: BAW];
        end
    endgenerate

    // ---------------- row sums (sp) per block, ping-pong by parity -----------
    wire [2*SPW*S-1:0] sp_both;
    wire [1:0]         sp_full;
    wire [1:0]         sp_clr;
    genvar gp, gr;
    generate
        for (gp = 0; gp < 2; gp = gp + 1) begin : g_sp
            for (gr = 0; gr < S; gr = gr + 1) begin : g_r
                reg [SPW-1:0] v;
                integer q;
                always @(posedge clk)
                    for (q = 0; q < N_EXP; q = q + 1)
                        if (sp_we[q] && (sp_par[q] == gp) && (sp_w[q*NWW +: NWW] == (gr >> LRW)))
                            v <= sp_sum[(q*RWIN + (gr & (RWIN - 1)))*SPW +: SPW];
                assign sp_both[(gp*S + gr)*SPW +: SPW] = v;
            end
            // completed rows of the slot
            reg [LS:0] cnt;
            reg [LS:0] n;
            integer q2;
            always @(*) begin
                n = 0;
                for (q2 = 0; q2 < N_EXP; q2 = q2 + 1)
                    if (sp_we[q2] && (sp_par[q2] == gp)) n = n + RWIN;
            end
            always @(posedge clk) begin
                if (clr || sp_clr[gp]) cnt <= 0;
                else cnt <= cnt + n;
            end
            assign sp_full[gp] = (cnt == S);
        end
    endgenerate
    wire [SPW*S-1:0] sp0 = sp_both[0 +: SPW*S];
    wire [SPW*S-1:0] sp1 = sp_both[SPW*S +: SPW*S];

    // ---------------- carry ---------------------------------------------------
    wire [8*S-1:0] ll_q;
    wire           core_done;
    softmax_online_carry #(.S(S), .B(B), .R(R), .C(C), .P(P), .SPW(SPW), .MCW(MCW), .LN(LN)) u_carry (
        .clk(clk), .reset(clr), .dpe_reset(reset), .max_cnt(max_cnt), .sp_full(sp_full),
        .sp0(sp0), .sp1(sp1), .la0(la0), .la1(la1),
        .sp_clr(sp_clr), .ret_cnt(ret_cnt), .ll_q(ll_q), .done(core_done));

    // ---------------- E7: the final log l, one window of S rows; done -------------------------------------------
    // Decided when the core is done (or later, when an ll credit arrives); the decision register, then the plane
    // register: plane b of every row's log l two cycles after the decision, one plane per cycle; done one cycle after
    // the last plane.
    reg           ll_pend, e7_act, e7_v;
    reg [PWB:0]   e7_k;
    reg [S-1:0]   e7_q;
    assign e7_go = (core_done || ll_pend) && !e7_act && (ll_cnt != 0);
    wire [S-1:0]  e7_pl;
    genvar g7;
    generate
        for (g7 = 0; g7 < S; g7 = g7 + 1) begin : g_e7
            wire [7:0] v8 = ll_q[g7*8 +: 8];
            assign e7_pl[g7] = v8[e7_k[PWB-1:0]];
        end
    endgenerate
    always @(posedge clk) begin
        if (clr) begin
            ll_pend <= 1'b0; e7_act <= 1'b0; e7_k <= 0; e7_v <= 1'b0; done <= 1'b0;
        end
        else begin
            done <= e7_v && !e7_act;
            if (e7_go) begin
                ll_pend <= 1'b0; e7_act <= 1'b1; e7_k <= 0;
            end
            else if (core_done) ll_pend <= 1'b1;
            if (e7_act) begin
                e7_q <= e7_pl;
                e7_v <= 1'b1;
                if (e7_k == P - 1) e7_act <= 1'b0;
                e7_k <= e7_k + 1'b1;
            end
            else e7_v <= 1'b0;
        end
    end
    assign ll_v = e7_v;
    assign ll_d = e7_q;
endmodule

// softmax_online_acc: The accumulator of the online softmax. It adds the partial sums of P V and gives the final O
//   values.
`timescale 1ns / 1ps
module softmax_online_acc #(
    parameter S    = 16,
    parameter D    = 8,
    parameter R    = 64,
    parameter C    = 64,
    parameter P    = 8,
    parameter N_OC = 2,
    parameter NBLK = 2,
    parameter SO   = 4,
    parameter LN   = 4,
    parameter P_CH = 2,
    parameter VWP  = 13,
    // derived (port widths; do not override)
    parameter I    = (R < C) ? R : C,
    parameter L_P  = (VWP + 7) / 8                      // lanes of an E8 plane word
) (
    input  wire                  clk,
    input  wire                  reset,
    // E8 o_part (the PV DIMM's output stream)
    input  wire [P_CH-1:0]       p_v,
    input  wire [P_CH*L_P*I-1:0] p_d,
    output reg                   p_cr,
    // E6 log alpha (9 bit: lane 1 carries bit 8), E7 log l
    input  wire                  la_v,
    input  wire [2*S-1:0]        la_d,
    output reg                   la_cr,
    input  wire                  ll_v,
    input  wire [S-1:0]          ll_d,
    output reg                   ll_cr,
    // E9 the final O8 planes: crossbar i at bits i*I +: I
    output reg                   o_v,
    output reg  [N_OC*I-1:0]     o_d,
    output reg                   run_done
);

    localparam P_OC = (S * D) / I;                      // windows per run
    localparam W    = (P_OC + N_OC - 1) / N_OC;         // waves
    localparam LS   = $clog2(S);
    localparam WSW  = (W > 1) ? $clog2(W) : 1;
    localparam PW   = $clog2(P);                        // plane index bits
    localparam NJ   = NBLK * W;                         // jobs per group per run
    localparam JW   = $clog2(NJ + 1) + 1;
    localparam MAW  = WSW + PW;                         // lo_mem / e_mem address {w, plane}
    localparam LWC  = P_OC - (W - 1) * N_OC;            // windows of the last wave
    localparam SHL  = (SO > LN) ? SO - LN : 0;          // epilogue scale 2^(SO-LN)
    localparam SHR  = (SO < LN) ? LN - SO : 0;
    localparam RPW  = I / D;                            // rows per window
    localparam LD   = $clog2(D);
    localparam Q_W  = I / 8;                            // the LOG feed's lanes
    localparam NRS  = (NBLK - 1) * W;                   // rescale jobs per run
    localparam ETW  = WSW + 3;                          // EXP tag {lastw, slot, epi, w}
    localparam LTW  = WSW + 2;                          // LOG tag {lastw, bnz, w}
    localparam NRT  = N_OC % P_CH;                      // FIFO rotation from one wave to the next
    localparam OW   = ((9 + SO > VWP) ? 9 + SO : VWP) + 1;   // o' bits: |(+-e) << SO| + |o_part| < 2^(OW-1)
    localparam TWP  = P_OC / P_CH;                      // windows per channel per tile
    localparam FD   = 1 << $clog2(2 * TWP * P);         // FIFO depth: two tiles of o_part planes
    localparam FAW  = $clog2(FD);
    localparam PL   = L_P * I;                          // an E8 plane word
    localparam EEW  = 8 + SHL;                          // e_E bits

    generate
        if ((S & (S - 1)) != 0 || (D & (D - 1)) != 0 || (I & (I - 1)) != 0 || (P_CH & (P_CH - 1)) != 0
            || S < 8 || S > I || D > I || ((S * D) % I) != 0 || N_OC < 1 || N_OC > P_OC || N_OC > P_CH
            || (P_OC % P_CH) != 0 || NBLK < 1 || P != 8 || SO < 0 || LN < 0 || VWP < 1 || VWP > 16)
        begin : g_bad_param
            softmax_online_acc_parameter_outside_domain u_bad ();
        end
    endgenerate

    // ---- E6 / E7: the alpha ring (2 slots) and the log l table, written plane by plane ------------------------------
    reg            la_ws;                               // slot of the alpha unit being received (unit mod 2)
    reg  [PW-1:0]  la_pc, ll_pc;                        // the plane of the unit being received
    reg  [1:0]     la_ok;                               // the slot holds a complete unit not yet used up
    reg            ll_ok;
    reg            la_rs;                               // slot of the unit the next rescale job uses
    reg  [2*S*9-1:0] la_flat;                           // slot s, row m at ((s*S + m)*9) +: 9
    reg  [S*8-1:0]   ll_flat;
    genvar ga;
    generate
        for (ga = 0; ga < 2 * S; ga = ga + 1) begin : g_la
            localparam integer SL = ga / S, RW = ga % S;
            always @(posedge clk)
                if (la_v && la_ws == SL) begin
                    la_flat[ga*9 +: 8] <= {la_d[RW], la_flat[ga*9 + 1 +: 7]};      // bits 0 .. 7, LSB plane first
                    if (la_pc == 0) la_flat[ga*9 + 8] <= la_d[S + RW];              // bit 8: lane 1 of plane 0
                end
        end
        for (ga = 0; ga < S; ga = ga + 1) begin : g_ll
            always @(posedge clk)
                if (ll_v) ll_flat[ga*8 +: 8] <= {ll_d[ga], ll_flat[ga*8 + 1 +: 7]};
        end
    endgenerate

    // ---- o_part FIFO state, as one-hot vectors over the FIFOs (window p of a tile is in FIFO p mod P_CH; the LOG job
    // of wave w reads windows w*N_OC + i on crossbar i): nb1 / rb1 = the FIFO of crossbar 0 for the next job / the job
    // being read; need_l / need_r = the FIFOs the next job / the job being read uses
    wire            fifo_ok, fifo_err;
    reg  [P_CH-1:0] nb1, rb1, need_l, need_r;
    wire [P_CH-1:0] m_first, m_last, nb1_rot, need_rot;
    wire [P_CH*PL-1:0] fq;                              // FIFO read data (one cycle after the pop)

    // ---- run state: job indices, drained counts ----------------------------------------------------------------
    reg  [JW-1:0]  lj, ej;                              // next LOG / EXP job (linear index in the run)
    reg  [WSW-1:0] lw, ew;                              // its wave
    reg  [JW-1:0]  lb;                                  // the LOG job's block
    reg  [JW-1:0]  ld_cnt, ed_cnt;                      // LOG / EXP jobs drained this run
    wire           e_epi = (ej >= NRS);
    reg  [4:0]     lcool, ecool;                        // cycles until the group may decide again (LOG_GAP, EXP_GAP)
    wire           lg_job = (lj < NJ) && fifo_ok && (lb == 0 || ed_cnt + W > lj);
    wire           ex_job = (ej < NJ) && (ld_cnt > ej) && (e_epi ? ll_ok : la_ok[la_rs]);
    wire           lg_dec = lg_job && (lcool == 0);
    wire           ex_dec = ex_job && (ecool == 0);
    wire [LTW-1:0] lg_tag = {lw == W - 1, lb != 0, lw};
    wire [ETW-1:0] ex_tag = {ew == W - 1, la_rs, e_epi, ew};

    // ---- the LOG group's phases: R (e, so reads, d .. d+7), F (fill A, d+1 .. d+8), the o_part word pops
    //      (d+8 .. d+15), G (arithmetic, d+9 .. d+16), B (burst, d+17 .. d+24); one buffer each, so the next decision
    //      waits LOG_GAP = 16; the drain follows the leader's reg_full, its tag handed over at the burst's end ---------
    reg            lr_on, lf_v, lgv, lbv;
    reg  [PW-1:0]  lr_c, lf_c, lg_c, lb_c;
    reg  [LTW-1:0] lr_tag, lf_tag, lg_tg, lb_tag, ld_tag;
    wire           l_rv   = lg_dec || lr_on;
    wire [PW-1:0]  l_rc   = lg_dec ? {PW{1'b0}} : lr_c;
    wire [LTW-1:0] l_rtag = lg_dec ? lg_tag : lr_tag;
    wire           l_pop  = (lf_v && lf_c == P - 1) || (lgv && lg_c != P - 1);   // the o_part words: d+8 .. d+15
    wire           lg_so_rd = l_rv && (l_rc == 0) && l_rtag[WSW];       // the so plane read (b >= 1)
    wire           lg_full, lg_done;                    // the leader's drain plane valid, its drain end
    reg  [PW-1:0]  ldc;                                 // the LOG drain's plane
    wire           l_dlast = lg_full && (ldc == P - 1);
    always @(posedge clk) begin
        if (reset) begin
            lr_on <= 1'b0; lr_c <= 0; lf_v <= 1'b0; lgv <= 1'b0; lg_c <= 0; lbv <= 1'b0; lb_c <= 0; ldc <= 0;
            lcool <= 0;
        end
        else begin
            lcool <= lg_dec ? 2 * P - 1 : ((lcool != 0) ? lcool - 1'b1 : 5'd0);
            // R
            if (l_rv) begin
                lr_on <= (l_rc != P - 1);
                lr_c  <= l_rc + 1'b1;
            end
            // F = R one cycle later
            lf_v <= l_rv;
            // G after F's last plane
            if (lf_v && lf_c == P - 1) begin lgv <= 1'b1; lg_c <= 0; end
            else if (lgv) begin
                if (lg_c == P - 1) lgv <= 1'b0;
                lg_c <= lg_c + 1'b1;
            end
            // B after G's last group
            if (lgv && lg_c == P - 1) begin lbv <= 1'b1; lb_c <= 0; end
            else if (lbv) begin
                if (lb_c == P - 1) lbv <= 1'b0;
                lb_c <= lb_c + 1'b1;
            end
            if (lg_full) ldc <= ldc + 1'b1;
        end
        if (l_rv) lr_tag <= l_rtag;
        lf_c <= l_rc; lf_tag <= l_rtag;
        if (lf_v && lf_c == P - 1) lg_tg <= lf_tag;
        if (lgv && lg_c == P - 1) lb_tag <= lg_tg;
        if (lbv && lb_c == P - 1) ld_tag <= lb_tag;
    end

    // ---- the EXP group's phases: R (lo reads, d .. d+7), F (bit-serial sums, d+1 .. d+8), the clamp flags (d+9),
    //      B (burst, d+10 .. d+17); the drain follows the leader; the epilogue's O8 stage after its drain -------------
    reg            er_on, ef_v, efl, ebv;
    reg  [PW-1:0]  er_c, ef_c, eb_c;
    reg  [ETW-1:0] er_tag, ef_tag, efl_tag, eb_tag, ed_tag, eo_tag;
    wire           e_rv   = ex_dec || er_on;
    wire [PW-1:0]  e_rc   = ex_dec ? {PW{1'b0}} : er_c;
    wire [ETW-1:0] e_rtag = ex_dec ? ex_tag : er_tag;
    wire           ex_full, ex_done;
    reg  [PW-1:0]  edc;                                 // the EXP drain's plane
    wire           e_dlast = ex_full && (edc == P - 1);
    reg            eo_f;                                // the O8 flags this cycle (ds + 8)
    reg            eo_v;                                // an O8 plane computed this cycle (ds + 9 .. ds + 16)
    reg  [PW-1:0]  eo_c;
    always @(posedge clk) begin
        if (reset) begin
            er_on <= 1'b0; er_c <= 0; ef_v <= 1'b0; efl <= 1'b0; ebv <= 1'b0; eb_c <= 0; edc <= 0;
            ecool <= 0; eo_f <= 1'b0; eo_v <= 1'b0; eo_c <= 0;
        end
        else begin
            ecool <= ex_dec ? 2 * P : ((ecool != 0) ? ecool - 1'b1 : 5'd0);   // EXP_GAP 17: the hold bursts to d+17
            if (e_rv) begin
                er_on <= (e_rc != P - 1);
                er_c  <= e_rc + 1'b1;
            end
            ef_v <= e_rv;
            efl  <= ef_v && (ef_c == P - 1);
            if (efl) begin ebv <= 1'b1; eb_c <= 0; end
            else if (ebv) begin
                if (eb_c == P - 1) ebv <= 1'b0;
                eb_c <= eb_c + 1'b1;
            end
            if (ex_full) edc <= edc + 1'b1;
            eo_f <= e_dlast && ed_tag[WSW];
            if (eo_f) begin eo_v <= 1'b1; eo_c <= 0; end
            else if (eo_v) begin
                if (eo_c == P - 1) eo_v <= 1'b0;
                eo_c <= eo_c + 1'b1;
            end
        end
        if (e_rv) er_tag <= e_rtag;
        ef_c <= e_rc; ef_tag <= e_rtag;
        if (ef_v && ef_c == P - 1) efl_tag <= ef_tag;
        if (efl) eb_tag <= efl_tag;
        if (ebv && eb_c == P - 1) ed_tag <= eb_tag;
        if (e_dlast) eo_tag <= ed_tag;
    end

    // ---- so_mem's read port: the LOG feed at its decision, the epilogue at its drain plane 6 (or 7) ----------------
    reg  ep_pend, ep_rd_q;
    wire ep_req = (ex_full && edc == 6 && ed_tag[WSW]) || ep_pend;
    wire ep_rd  = ep_req && !lg_so_rd;
    always @(posedge clk) begin
        ep_pend <= !reset && ep_req && lg_so_rd;
        ep_rd_q <= !reset && ep_rd;
    end
    wire [WSW-1:0] so_ra = lg_so_rd ? l_rtag[WSW-1:0] : ed_tag[WSW-1:0];

    // ---- o_part FIFOs ---------------------------------------------------------------------------------------------
    wire [P_CH-1:0] fpop, f_ok, f_ovf, f_unf;
    genvar gf;
    generate
        for (gf = 0; gf < P_CH; gf = gf + 1) begin : g_f
            wire [FAW:0] cnt;
            att_fifo #(.W(PL), .DEPTH(FD)) u_f (
                .clk(clk), .reset(reset), .wr_en(p_v[gf]), .wr_data(p_d[gf*PL +: PL]),
                .rd_en(fpop[gf]), .rd_data(fq[gf*PL +: PL]), .count(cnt),
                .overflow(f_ovf[gf]), .underflow(f_unf[gf]));
            assign f_ok[gf] = !need_l[gf] || (cnt >= P);                    // a whole window in every FIFO it uses
            assign fpop[gf] = l_pop && need_r[gf];                           // the job's 8 words, d+8 .. d+15
            // constant masks: wave 0 reads FIFOs 0 .. n - 1; the last wave LWC FIFOs from ((W-1) N_OC) mod P_CH
            localparam integer OL = (gf + P_CH - ((W - 1) * N_OC) % P_CH) % P_CH;   // its crossbar in the last wave
            assign m_first[gf]  = (gf < ((W == 1) ? LWC : N_OC));
            assign m_last[gf]   = (OL < LWC);
            assign nb1_rot[gf]  = nb1[(gf + P_CH - NRT) % P_CH];             // the next wave: N_OC FIFOs further
            assign need_rot[gf] = need_l[(gf + P_CH - NRT) % P_CH];
        end
    endgenerate
    assign fifo_ok  = &f_ok;
    assign fifo_err = |f_ovf || |f_unf;                 // TB probe

    reg o8_last;                                        // the run's last O8 plane is on E9: the run ends
    // the FIFO sets advance with the LOG job pointer: the next wave's sets are the current ones rotated by N_OC, wave 0
    // and the last wave's mask are constants
    wire [WSW-1:0] lw_n = (lw == W - 1) ? {WSW{1'b0}} : lw + 1'b1;          // the next LOG job's wave
    always @(posedge clk) begin
        if (reset || o8_last) begin nb1 <= 1; need_l <= m_first; end
        else if (lg_dec) begin
            nb1    <= (lw_n == 0) ? 1 : nb1_rot;
            need_l <= (lw_n == 0) ? m_first : ((lw_n == W - 1) ? m_last : need_rot);
        end
        if (lg_dec) begin rb1 <= nb1; need_r <= need_l; end
    end
    always @(posedge clk) begin
        if (reset || o8_last) begin
            lj <= 0; lw <= 0; lb <= 0; ej <= 0; ew <= 0;
            ld_cnt <= 0; ed_cnt <= 0;
        end
        else begin
            // job pointers advance at the decision
            if (lg_dec) begin
                lj <= lj + 1'b1;
                if (lw == W - 1) begin lw <= 0; lb <= lb + 1'b1; end else lw <= lw + 1'b1;
            end
            if (ex_dec) begin
                ej <= ej + 1'b1;
                if (ew == W - 1) ew <= 0; else ew <= ew + 1'b1;
            end
            // drained counts (visible the next cycle)
            if (l_dlast) ld_cnt <= ld_cnt + 1'b1;
            if (e_dlast) ed_cnt <= ed_cnt + 1'b1;
        end
    end

    // inputs and credits (kept across runs: the next run's units may arrive before the run ends)
    wire la_end = la_v && la_pc == P - 1;               // an alpha unit's last plane
    wire ll_end = ll_v && ll_pc == P - 1;
    wire la_use = ef_v && ef_c == P - 1 && ef_tag[ETW-1] && !ef_tag[WSW];   // last lo read + 1 of the unit's last rescale
    wire ll_use = ef_v && ef_c == P - 1 && ef_tag[ETW-1] && ef_tag[WSW];    // ... of the run's last epilogue job
    always @(posedge clk) begin
        if (reset) begin
            la_ws <= 1'b0; la_pc <= 0; ll_pc <= 0; la_ok <= 2'b00; ll_ok <= 1'b0; la_rs <= 1'b0;
            p_cr <= 1'b0; la_cr <= 1'b0; ll_cr <= 1'b0;
        end
        else begin
            if (la_v) la_pc <= la_pc + 1'b1;            // P a power of two: wraps after plane P-1
            if (la_end) begin la_ws <= ~la_ws; la_ok[la_ws] <= 1'b1; end
            if (la_use) la_ok[ef_tag[WSW+1]] <= 1'b0;
            if (ll_v) ll_pc <= ll_pc + 1'b1;
            if (ll_end) ll_ok <= 1'b1;
            if (ll_use) ll_ok <= 1'b0;
            if (ex_dec && !e_epi && ew == W - 1) la_rs <= ~la_rs;
            // o_part released after the block's last word read (d+15); an alpha / log l unit after its last use
            p_cr  <= lgv && lg_c == P - 2 && lg_tg[LTW-1];
            la_cr <= la_use;
            ll_cr <= ll_use;
        end
    end

    // ---- per crossbar index i: slot memories, the feeds, the LOG and EXP crossbars, the O8 stage --------------------
    wire [N_OC-1:0]    lg_rdy_all, lg_full_all, lg_done_all, ex_rdy_all, ex_full_all, ex_done_all;
    wire [N_OC*I-1:0]  o8_all;                          // the O8 plane of every crossbar (E9)
    assign lg_full = lg_full_all[0];
    assign lg_done = lg_done_all[0];
    assign ex_full = ex_full_all[0];
    assign ex_done = ex_done_all[0];
    genvar gi, gj, gr, gv, gb, gq;
    generate
        for (gi = 0; gi < N_OC; gi = gi + 1) begin : g_x
            // this crossbar's window in wave w: w*N_OC + gi (present iff w < W-1 or gi < LWC)
            wire act_l = (lb_tag[WSW-1:0] != W - 1) || (gi < LWC);
            wire act_e = (eb_tag[WSW-1:0] != W - 1) || (gi < LWC);
            wire act_o = (eo_tag[WSW-1:0] != W - 1) || (gi < LWC);
            // slot memories: lo (LOG drain -> EXP feed) and e (rescale drain -> LOG feed), plane words {w, plane};
            // so (LOG feed -> LOG feed, the epilogue), one plane per window: below, with its write
            reg [I-1:0] lo_mem [0:(W << PW) - 1];
            reg [I-1:0] e_mem  [0:(W << PW) - 1];
            reg [I-1:0] lo_rq, e_rq, so_rq;
            always @(posedge clk) begin
                lo_rq <= lo_mem[{e_rtag[WSW-1:0], e_rc}];
                e_rq  <= e_mem[{l_rtag[WSW-1:0], l_rc}];
            end

            // ======== the LOG feed ========
            // the o_part word of this crossbar's window during the arithmetic: FIFO (that of rb1) + gi mod P_CH, one-hot
            wire [P_CH-1:0] csel;
            for (gv = 0; gv < P_CH; gv = gv + 1) begin : g_cs
                assign csel[gv] = rb1[(gv + P_CH - gi % P_CH) % P_CH];
            end
            reg  [PL-1:0] opl;                                      // AND-OR select (no runtime product)
            integer       fsi;
            always @(*) begin
                opl = {PL{1'b0}};
                for (fsi = 0; fsi < P_CH; fsi = fsi + 1) opl = opl | ({PL{csel[fsi]}} & fq[fsi*PL +: PL]);
            end
            // corner-turn A (one buffer): the e and so planes, filled one plane per cycle; during the arithmetic each
            // plane shifts by Q_W, so the group in use is at bits 0 .. Q_W-1. The group's o_part is the FIFO word read
            // for it (E8 value words: element j at bits 8*L_P*j)
            reg [P*I-1:0] ea;                                       // plane j at bits j*I +: I
            reg [I-1:0]   sa;
            integer aj;
            always @(posedge clk) begin
                for (aj = 0; aj < P; aj = aj + 1)
                    if (lf_v && lf_c == aj) ea[aj*I +: I] <= e_rq;
                    else if (lgv)           ea[aj*I +: I] <= ea[aj*I +: I] >> Q_W;
                if (lf_v && lf_c == 0) sa <= so_rq;
                else if (lgv)          sa <= sa >> Q_W;
            end
            // the group's Q_W elements: o' = (b ? (+-e) << SO : 0) + o_part -> oq, so
            wire [Q_W*8-1:0] oq_w;
            wire [Q_W-1:0]   so_w;
            for (gj = 0; gj < Q_W; gj = gj + 1) begin : g_lf
                wire [7:0] eb;
                for (gq = 0; gq < 8; gq = gq + 1) begin : g_eb
                    assign eb[gq] = ea[gq*I + gj];
                end
                wire        [VWP-1:0] ox = opl[gj*8*L_P +: VWP];
                wire signed [OW-1:0]  op = {{(OW-VWP){ox[VWP-1]}}, ox};
                wire signed [OW-1:0]  ev = sa[gj] ? -$signed({1'b0, eb}) : $signed({1'b0, eb});
                wire signed [OW-1:0]  on = (lg_tg[WSW] ? (ev <<< SO) : $signed({OW{1'b0}})) + op;
                wire        [OW-1:0]  mg = on[OW-1] ? -on : on;
                wire        [OW-1:0]  sq = mg >> SO;
                assign oq_w[gj*8 +: 8] = (sq > 127) ? 8'd127 : sq[7:0];
                assign so_w[gj] = on[OW-1];
            end
            // corner-turn B (one buffer of I bytes): group g's oq bytes at g*Q_W; the burst shifts one bit per plane.
            // The new so of the window, collected group by group, goes to so_mem at the burst's first cycle.
            reg  [I-1:0]   so_n;
            reg  [8*I-1:0] bq;
            integer q;
            always @(posedge clk) begin
                for (q = 0; q < P; q = q + 1)
                    if (lgv && lg_c == q) bq[q*Q_W*8 +: Q_W*8] <= oq_w;
                if (lbv) bq <= bq >> 1;
            end
            wire [I-1:0] lg_plane;
            for (gq = 0; gq < I; gq = gq + 1) begin : g_p
                assign lg_plane[gq] = bq[gq*8];
            end
            integer qs;
            always @(posedge clk)
                for (qs = 0; qs < P; qs = qs + 1)
                    if (lgv && lg_c == qs) so_n[qs*Q_W +: Q_W] <= so_w;
            // so_mem: W words x I bits, read at so_ra (registered), written at the burst's first cycle. At W = 1 the
            // one word is a register: a one-word array is a depth-1 memory to synthesis, which the flow does not
            // map (spec §10 item 11, 2026-10-23).
            if (W == 1) begin : g_so1
                reg [I-1:0] so_r;
                always @(posedge clk) begin
                    so_rq <= so_r;
                    if (lbv && lb_c == 0) so_r <= so_n;
                end
            end else begin : g_som
                reg [I-1:0] so_mem [0:W - 1];
                always @(posedge clk) begin
                    so_rq <= so_mem[so_ra];
                    if (lbv && lb_c == 0) so_mem[lb_tag[WSW-1:0]] <= so_n;
                end
            end
            // LOG crossbar
            wire [R-1:0] lg_in = lg_plane;                                             // rows >= I read 0
            wire [C-1:0] lg_out;
            dpe u_lg (
                .clk(clk), .reset(reset), .data_in(lg_in), .nl_dpe_control(2'b11),   // LOG
                .shift_add_control(1'b0), .w_buf_en(lbv && act_l), .shift_add_bypass(1'b0),
                .load_output_reg(1'b0), .load_input_reg(1'b0),
                .MSB_SA_Ready(lg_rdy_all[gi]), .data_out(lg_out), .dpe_done(lg_done_all[gi]),
                .reg_full(lg_full_all[gi]));
            always @(posedge clk)
                if (lg_full) lo_mem[{ld_tag[WSW-1:0], ldc}] <= lg_out[I-1:0];

            // ======== the EXP feed ========
            // x of this crossbar's RPW rows for the starting job (rescale: log alpha of its slot; epilogue: ~log l, the
            // +1 of -log l is the adders' carry-in), chosen at the decision (a W:1 mux per row) and shifted per plane
            wire [RPW*9-1:0] xv_c;
            for (gr = 0; gr < RPW; gr = gr + 1) begin : g_xv
                wire [W*9-1:0] a0, a1, l9;
                for (gv = 0; gv < W; gv = gv + 1) begin : g_wv
                    localparam RWX = (gv * N_OC + gi) * RPW + gr;   // row of window gv*N_OC + gi
                    localparam RC  = (RWX < S) ? RWX : 0;
                    assign a0[gv*9 +: 9] = la_flat[RC*9 +: 9];
                    assign a1[gv*9 +: 9] = la_flat[(S + RC)*9 +: 9];
                    assign l9[gv*9 +: 9] = ~{ll_flat[RC*8+7], ll_flat[RC*8 +: 8]};
                end
                wire [WSW-1:0] wj = ex_tag[WSW-1:0];
                reg  [8:0]     xs;                                  // constant-offset select (no runtime product)
                integer        xwi;
                always @(*) begin
                    xs = ex_tag[WSW] ? l9[0 +: 9] : (ex_tag[WSW+1] ? a1[0 +: 9] : a0[0 +: 9]);
                    for (xwi = 1; xwi < W; xwi = xwi + 1)
                        if (wj == xwi) xs = ex_tag[WSW] ? l9[xwi*9 +: 9] : (ex_tag[WSW+1] ? a1[xwi*9 +: 9] : a0[xwi*9 +: 9]);
                end
                assign xv_c[gr*9 +: 9] = xs;
            end
            reg [RPW*8-1:0] xq;                                     // bits 0 .. 7 of each row's x, shifted per plane
            reg [RPW-1:0]   x8;                                     // bit 8 (the sign)
            integer         xr;
            always @(posedge clk)
                for (xr = 0; xr < RPW; xr = xr + 1)
                    if (ex_dec) begin
                        xq[xr*8 +: 8] <= xv_c[xr*9 +: 8];
                        x8[xr]        <= xv_c[xr*9 + 8];
                    end
                    else if (ef_v) xq[xr*8 +: 8] <= xq[xr*8 +: 8] >> 1;
            // the bit-serial adders: element k takes the x of its row k >> log2 D
            wire [I-1:0] xb, xs8;
            for (gj = 0; gj < I; gj = gj + 1) begin : g_xb
                assign xb[gj]  = xq[(gj >> LD) * 8];
                assign xs8[gj] = x8[gj >> LD];
            end
            reg  [I-1:0] cy, lo7;
            wire [I-1:0] cin = (ef_c == 0) ? {I{ef_tag[WSW]}} : cy;    // the epilogue: +1 (-log l = ~log l + 1)
            wire [I-1:0] su  = lo_rq ^ xb ^ cin;
            always @(posedge clk)
                if (ef_v) begin
                    cy <= (lo_rq & xb) | (lo_rq & cin) | (xb & cin);
                    if (ef_c == P - 1) lo7 <= lo_rq;
                end
            // the 8-plane hold (one buffer: the next job's sums wait EXP_GAP) and the clamp flags of t = clamp8(lo + x):
            // the sum's bits 9, 8 from the carry out of plane 7 and the operands' signs
            reg [P*I-1:0] hq;                                       // plane j at bits j*I +: I
            integer hj;
            always @(posedge clk)
                for (hj = 0; hj < P; hj = hj + 1)
                    if (ef_v && ef_c == hj) hq[hj*I +: I] <= su;
                    else if (ebv)           hq[hj*I +: I] <= (hj == P - 1) ? {I{1'b0}} : hq[(hj+1)*I +: I];
            wire [I-1:0] s7 = hq[(P-1)*I +: I];
            wire [I-1:0] s8 = lo7 ^ xs8 ^ cy;
            wire [I-1:0] c9 = (lo7 & xs8) | (lo7 & cy) | (xs8 & cy);
            wire [I-1:0] s9 = lo7 ^ xs8 ^ c9;
            reg  [I-1:0] cpos, cneg;                                // t > 127, t < -128
            always @(posedge clk)
                if (efl) begin
                    cpos <= ~s9 & (s8 | s7);
                    cneg <= s9 & ~(s8 & s7);
                end
            wire [I-1:0] hb = hq[0 +: I];
            wire [I-1:0] ex_plane = (cpos & {I{eb_c != P - 1}}) | (cneg & {I{eb_c == P - 1}}) | (hb & ~cpos & ~cneg);
            // EXP crossbar
            wire [R-1:0] ex_in = ex_plane;                                             // rows >= I read 0
            wire [C-1:0] ex_out;
            dpe u_ex (
                .clk(clk), .reset(reset), .data_in(ex_in), .nl_dpe_control(2'b10),   // EXP
                .shift_add_control(1'b0), .w_buf_en(ebv && act_e), .shift_add_bypass(1'b0),
                .load_output_reg(1'b0), .load_input_reg(1'b0),
                .MSB_SA_Ready(ex_rdy_all[gi]), .data_out(ex_out), .dpe_done(ex_done_all[gi]),
                .reg_full(ex_full_all[gi]));

            // ======== the EXP drain: the rescale's e -> e_mem; the epilogue's e_E -> the O8 hold -> E9 ========
            reg [P*I-1:0] oh;                                       // plane j at bits j*I +: I
            integer jh;
            always @(posedge clk)
                if (ex_full) begin
                    if (!ed_tag[WSW]) e_mem[{ed_tag[WSW-1:0], edc}] <= ex_out[I-1:0];
                    for (jh = 0; jh < P; jh = jh + 1)
                        if (ed_tag[WSW] && edc == jh) oh[jh*I +: I] <= ex_out[I-1:0];
                end
            reg [I-1:0] so_ep;                                      // the window's final so (read at drain plane 6 / 7)
            always @(posedge clk) if (ep_rd_q) so_ep <= so_rq;
            // e_E = (e << SHL) >> SHR; the flags of O8 = so ? max(-e_E, -128) : min(e_E, 127) at ds + 8; O8 plane b at
            // ds + 9 + b (the negation bit-serial: ~x + 1, LSB first), registered onto E9. Plane b reads hold plane
            // b - SHL; with SHL > 0 (SO > LN) the next window's drain rewrites those planes from ds + 10, so the planes
            // then read a copy of the hold taken at ds + 8 (the head has SO = LN: no copy)
            wire [P*I-1:0] ohp;                                     // the hold the O8 planes read
            if (SHL > 0) begin : g_ohc
                reg [P*I-1:0] ohc;
                always @(posedge clk) if (eo_f) ohc <= oh;
                assign ohp = ohc;
            end else begin : g_ohd
                assign ohp = oh;
            end
            wire [I-1:0] gt127, gt128, ex_b;
            for (gj = 0; gj < I; gj = gj + 1) begin : g_o8
                wire [7:0] eb8, ep8;
                for (gq = 0; gq < 8; gq = gq + 1) begin : g_e
                    assign eb8[gq] = oh[gq*I + gj];
                    assign ep8[gq] = ohp[gq*I + gj];
                end
                wire [EEW-1:0] e0 = eb8;
                wire [EEW-1:0] ee = (e0 << SHL) >> SHR;
                wire [EEW-1:0] e1 = ep8;
                wire [EEW-1:0] ep = (e1 << SHL) >> SHR;
                assign gt127[gj] = (ee > 127);
                assign gt128[gj] = (ee > 128);
                wire [7:0] ep8s = ep[7:0];
                assign ex_b[gj] = ep8s[eo_c];
            end
            reg  [I-1:0] f127, f128, ncy;
            always @(posedge clk)
                if (eo_f) begin f127 <= gt127; f128 <= gt128; end
            wire [I-1:0] ncin = (eo_c == 0) ? {I{1'b1}} : ncy;
            wire [I-1:0] neg  = (f128 & {I{eo_c == P - 1}}) | (~f128 & (~ex_b ^ ncin));
            wire [I-1:0] pos  = (f127 & {I{eo_c != P - 1}}) | (~f127 & ex_b);
            reg  [I-1:0] o8q;
            always @(posedge clk) begin
                if (eo_v) ncy <= ~ex_b & ncin;
                o8q <= (eo_v && act_o) ? ((so_ep & neg) | (~so_ep & pos)) : {I{1'b0}};
            end
            assign o8_all[gi*I +: I] = o8q;
        end
    endgenerate

    // ---- E9: the epilogue's O8 planes (registered); run_done one cycle after the run's end -------------------------
    always @(posedge clk) begin
        o_v      <= !reset && eo_v;
        o8_last  <= !reset && eo_v && eo_c == P - 1 && eo_tag[ETW-1];
        run_done <= !reset && o8_last;
    end
    always @(*) o_d = o8_all;

endmodule

// dpe_online_softmax: The DPE-based online softmax as one module: softmax_online_top and softmax_online_acc,
//   connected as in att_head.
module dpe_online_softmax #(            // one parameter per line: dse/vtr/smoke.py reads the header
    parameter S = 64,
    parameter BKV = 16,
    parameter N = 128,
    parameter D = 64,
    parameter R = 128,
    parameter C = 64,
    parameter P = 8,
    parameter N_EXP = 2,
    parameter N_OC = 8,
    parameter S_CH = 1,
    parameter P_CH = 8,
    parameter VWP = 13,
    parameter SO = 7,
    parameter LN = 7,
    parameter I = (R < C) ? R : C,
    parameter LPV = (VWP + 7) / 8
) (
    input  wire                 clk,
    input  wire                 reset,
    input  wire                 start,
    output wire                 busy,
    output wire                 done,
    input  wire [S_CH-1:0]      s_v,
    input  wire [S_CH*I-1:0]    s_d,
    output wire                 s_cr,
    output wire [N_EXP-1:0]     lp_v,
    output wire [N_EXP*I-1:0]   lp_d,
    input  wire                 lp_cr,
    input  wire [P_CH-1:0]      p_v,
    input  wire [P_CH*LPV*I-1:0] p_d,
    output wire                 p_cr,
    output wire                 o_v,
    output wire [N_OC*I-1:0]    o_d,
    output wire                 run_done
);
    wire         la_v, la_cr, ll_v, ll_cr;
    wire [2*S-1:0] la_d;
    wire [S-1:0]   ll_d;
    softmax_online_top #(.S(S), .BKV(BKV), .N(N), .R(R), .C(C), .P(P), .N_EXP(N_EXP), .S_CH(S_CH),
                         .LP_CAP(2), .LA_CAP(2), .LL_CAP(1)) u_sm (
        .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done),
        .s_v(s_v), .s_d(s_d), .s_cr(s_cr), .lp_v(lp_v), .lp_d(lp_d), .lp_cr(lp_cr),
        .la_v(la_v), .la_d(la_d), .la_cr(la_cr), .ll_v(ll_v), .ll_d(ll_d), .ll_cr(ll_cr));
    softmax_online_acc #(.S(S), .D(D), .R(R), .C(C), .P(P), .N_OC(N_OC), .NBLK(N / BKV), .SO(SO), .LN(LN),
                         .P_CH(P_CH), .VWP(VWP)) u_acc (
        .clk(clk), .reset(reset), .p_v(p_v), .p_d(p_d), .p_cr(p_cr),
        .la_v(la_v), .la_d(la_d), .la_cr(la_cr), .ll_v(ll_v), .ll_d(ll_d), .ll_cr(ll_cr),
        .o_v(o_v), .o_d(o_d), .run_done(run_done));
endmodule
