// dsp_study/dpe/attention.v — the DPE-based head.
// Function: one attention head with each GEMM, DIMM, EXP and LOG on crossbars.
// Top modules: att_head (the frozen head), and dpe_attention_o = att_head with the output projection.
// Modules in this file: att_ctrl, att_head, o_planes, dpe_oproj, dpe_attention_o.
// Modules from the other files of this folder: gemm_top (proj.v), dimm_tile_top (dimm.v), softmax_online_top,
//   softmax_online_acc and att_fifo (softmax.v). scripts/gen.py puts those files before this file in the launch file.
// Source: att_ctrl and att_head are the text of rtl/vtr/. scripts/check_modules.py checks the two.
//   The other three modules are of this study (the output projection).
// Hardware at BERT-Tiny (128, 128, 64) with the 128x64 crossbar: 218 crossbars.
// Cycles: from the legacy simulator (scripts/dpe_cycles.py). This study does not simulate this file in iverilog.
// The full description is in rtl/spec/top.md.

// att_ctrl: The controller of the head. It has counters only: no crossbar and no memory.
`timescale 1ns / 1ps
module att_ctrl #(
    parameter NSEQ   = 128,
    parameter S      = 64,
    parameter BKV    = 16,
    parameter I      = 64,
    parameter P_PROJ = 1,
    parameter LOADX  = 8,                               // plane words per token burst (P)
    // derived (port widths; do not override)
    parameter RB     = NSEQ / S,
    parameter NBLK   = NSEQ / BKV,
    parameter QSA    = (RB > 1) ? $clog2(RB) : 1,
    parameter QSB    = (NBLK > 1) ? $clog2(NBLK) : 1
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              start,
    output wire              busy,
    output reg               done,
    input  wire [P_PROJ-1:0] x_v,
    output wire [P_PROJ-1:0] x_rdy,
    input  wire [P_PROJ-1:0] gq_rdy,
    input  wire [P_PROJ-1:0] gk_rdy,
    input  wire [P_PROJ-1:0] gv_rdy,
    input  wire              qa_cr,
    input  wire              qb_cr,
    input  wire              pb_cr,
    output wire              qj_v,
    output wire [QSA-1:0]    qj_a,
    output wire [QSB-1:0]    qj_b,
    output wire              qj_ra,
    input  wire              qj_rdy,
    output wire              pj_v,
    output wire              pj_a,
    output wire [QSB-1:0]    pj_b,
    output wire              pj_ra,
    input  wire              pj_rdy,
    output wire              sm_start,
    input  wire              sm_busy,
    input  wire              run_done
);
    localparam NB_A = I / BKV;                          // rows per QK A staging group
    localparam LNA  = $clog2(NB_A);
    localparam LBK  = $clog2(BKV);
    localparam TW   = $clog2(NSEQ + P_PROJ) + 1;        // token indices and pulse counts
    localparam LXW  = (LOADX > 1) ? $clog2(LOADX) : 1;
    localparam NJ   = RB * NBLK;
    localparam JW   = $clog2(NJ + 1);
    localparam RW   = $clog2(RB + 1);

    generate
        if ((NSEQ & (NSEQ - 1)) != 0 || (S & (S - 1)) != 0 || (BKV & (BKV - 1)) != 0 || (I & (I - 1)) != 0
            || (P_PROJ & (P_PROJ - 1)) != 0 || S > NSEQ || BKV > NSEQ || BKV > I || P_PROJ > NSEQ || LOADX < 1)
        begin : g_bad_param
            att_ctrl_parameter_outside_domain u_bad ();
        end
    endgenerate

    // ---- run control: start taken at t_s, the head runs from t_s + 1 until done ---------------------------------
    reg running, started;
    assign busy = running;
    always @(posedge clk) begin
        if (reset) begin running <= 1'b0; started <= 1'b0; end
        else if (start && !running && !started) begin running <= 1'b1; started <= 1'b1; end
        else if (done) running <= 1'b0;
    end

    // ---- staging credits (a pulse at t counts from t + 1) -------------------------------------------------------
    reg [TW-1:0] qa_n, qb_n, pb_n;
    always @(posedge clk) begin
        if (reset) begin qa_n <= 0; qb_n <= 0; pb_n <= 0; end
        else begin
            if (qa_cr) qa_n <= qa_n + 1'b1;
            if (qb_cr) qb_n <= qb_n + 1'b1;
            if (pb_cr) pb_n <= pb_n + 1'b1;
        end
    end

    // ---- admission per copy: token tok = c, c + P_PROJ, ...; a burst of LOADX planes starts when x_v rises ------
    genvar gc;
    generate
        for (gc = 0; gc < P_PROJ; gc = gc + 1) begin : g_cp
            reg  [TW-1:0]  tok;                         // the copy's next token
            reg  [LXW-1:0] wc;                          // planes of the burst in progress (0: none)
            wire           bstart = x_v[gc] && (wc == 0);
            always @(posedge clk) begin
                if (reset) begin tok <= gc; wc <= 0; end
                else begin
                    if (bstart) tok <= tok + P_PROJ;
                    if (x_v[gc]) wc <= (wc == LOADX - 1) ? {LXW{1'b0}} : wc + 1'b1;
                end
            end
            wire qa_ok = (qa_n + 2) > (tok >> LNA);
            wire qb_ok = (qb_n + 2) > (tok >> LBK);
            wire pb_ok = (pb_n + 4 * P_PROJ) > tok;     // PV B (E3): 4 rows per copy
            assign x_rdy[gc] = running && (wc == 0) && gq_rdy[gc] && gk_rdy[gc] && gv_rdy[gc] && (tok < NSEQ)
                               && qa_ok && qb_ok && pb_ok;
        end
    endgenerate

    // ---- job lists: offered from the run start, taken with j_rdy -------------------------------------------------
    reg [JW-1:0]  qj_n, pj_n;
    reg [QSA-1:0] qj_r;
    reg [QSB-1:0] qj_k, pj_k;
    reg           pj_s;
    assign qj_v  = running && (qj_n < NJ);
    assign qj_a  = qj_r;
    assign qj_b  = qj_k;
    assign qj_ra = 1'b0;
    assign pj_v  = running && (pj_n < NJ);
    assign pj_a  = pj_s;
    assign pj_b  = pj_k;
    assign pj_ra = 1'b1;
    always @(posedge clk) begin
        if (reset) begin qj_n <= 0; qj_r <= 0; qj_k <= 0; pj_n <= 0; pj_s <= 1'b0; pj_k <= 0; end
        else begin
            if (qj_v && qj_rdy) begin
                qj_n <= qj_n + 1'b1;
                if (qj_k == NBLK - 1) begin qj_k <= 0; qj_r <= qj_r + 1'b1; end
                else qj_k <= qj_k + 1'b1;
            end
            if (pj_v && pj_rdy) begin
                pj_n <= pj_n + 1'b1;
                pj_s <= ~pj_s;
                pj_k <= (pj_k == NBLK - 1) ? {QSB{1'b0}} : pj_k + 1'b1;
            end
        end
    end

    // ---- softmax runs: one start per run, each in the first cycle with sm_busy low --------------------------------
    reg [RW-1:0] sr_n, rd_n;
    assign sm_start = running && !sm_busy && (sr_n < RB);
    always @(posedge clk) begin
        if (reset) begin sr_n <= 0; rd_n <= 0; done <= 1'b0; end
        else begin
            if (sm_start) sr_n <= sr_n + 1'b1;
            if (run_done) rd_n <= rd_n + 1'b1;
            done <= run_done && (rd_n == RB - 1);
        end
    end
endmodule

// att_head: One attention head, wiring only: three GEMMs, the two DIMMs, the softmax, the accumulator and the
//   controller.
`timescale 1ns / 1ps
module att_head #(
    parameter NSEQ   = 128,
    parameter DM     = 128,
    parameter D      = 64,
    parameter BKV    = 16,
    parameter R      = 64,
    parameter C      = 64,
    parameter P      = 8,
    parameter N_EXP  = 2,
    parameter N_E    = 128,
    parameter N_EP   = 128,
    parameter N_OC   = 8,
    parameter P_PROJ = 1,
    parameter X_S    = 16,
    // derived (port widths; do not override)
    parameter V      = (DM + R - 1) / R,
    parameter ROWS_X = (V == 1) ? DM : R,               // GEMM rows in use (P29)
    parameter I      = (R < C) ? R : C
) (
    input  wire                       clk,
    input  wire                       reset,
    input  wire                       start,
    output wire                       busy,
    output wire                       done,
    output wire [P_PROJ-1:0]          x_rdy,
    input  wire [P_PROJ-1:0]          x_v,
    input  wire [P_PROJ*V*ROWS_X-1:0] x_d,
    output wire                       o_v,
    output wire [N_OC*I-1:0]          o_d
);
    localparam S     = (NSEQ < I) ? NSEQ : I;            // query rows per run
    localparam RB    = NSEQ / S;
    localparam NBLK  = NSEQ / BKV;
    localparam LOADX = P;                                // plane words per token burst
    localparam LN    = $clog2(NSEQ);
    localparam NGQ   = N_E / D;                          // QK DIMM output channels
    localparam NGP   = N_EP / BKV;                       // PV DIMM output channels
    localparam NWEL  = (S * BKV < I) ? S * BKV : I;
    localparam AROWS = NWEL / BKV;                       // rows per PV A window
    localparam VWP   = 9 + $clog2(BKV);                  // o_part width
    localparam LPV   = (VWP + 7) / 8;                    // o_part plane lanes
    localparam XW    = V * ROWS_X;                       // a copy's token plane word
    localparam QSA   = (RB > 1) ? $clog2(RB) : 1;
    localparam QSB   = (NBLK > 1) ? $clog2(NBLK) : 1;

    generate
        if ((NSEQ & (NSEQ - 1)) != 0 || (P_PROJ & (P_PROJ - 1)) != 0 || P_PROJ > NSEQ || D > C || ROWS_X < D)
        begin : g_bad_param
            att_head_parameter_outside_domain u_bad ();
        end
    endgenerate

    // ---- E0 -> the GEMM copies -> E1, E2, E3 --------------------------------------------------------------------
    wire [P_PROJ-1:0]   gq_rdy, gk_rdy, gv_rdy, gq_v, gk_v, gv_v;
    wire [P_PROJ*D-1:0] gq_d, gk_d, gv_d;
    genvar gc;
    generate
        for (gc = 0; gc < P_PROJ; gc = gc + 1) begin : g_cp
            wire dq, dk, dv;                            // dpe_done (unused); reg_full is a busy flag, out_valid the plane valid
            gemm_top #(.K(DM), .N(D), .R(R), .C(C), .P(P), .ROWS_USED(ROWS_X), .COLS_USED(D)) u_gq (
                .clk(clk), .reset(reset), .act_in(x_d[gc*XW +: XW]), .act_en(x_v[gc]),
                .MSB_SA_Ready(gq_rdy[gc]), .data_out(gq_d[gc*D +: D]), .dpe_done(dq), .reg_full(),
                .out_valid(gq_v[gc]));
            gemm_top #(.K(DM), .N(D), .R(R), .C(C), .P(P), .ROWS_USED(ROWS_X), .COLS_USED(D)) u_gk (
                .clk(clk), .reset(reset), .act_in(x_d[gc*XW +: XW]), .act_en(x_v[gc]),
                .MSB_SA_Ready(gk_rdy[gc]), .data_out(gk_d[gc*D +: D]), .dpe_done(dk), .reg_full(),
                .out_valid(gk_v[gc]));
            gemm_top #(.K(DM), .N(D), .R(R), .C(C), .P(P), .ROWS_USED(ROWS_X), .COLS_USED(D)) u_gv (
                .clk(clk), .reset(reset), .act_in(x_d[gc*XW +: XW]), .act_en(x_v[gc]),
                .MSB_SA_Ready(gv_rdy[gc]), .data_out(gv_d[gc*D +: D]), .dpe_done(dv), .reg_full(),
                .out_valid(gv_v[gc]));
        end
    endgenerate

    // ---- the QK DIMM: q8 rows (A), k8 rows as B^T, scores s8 (NARROW 5) -> E4 ------------------------------------
    wire           qa_cr, qb_cr, pb_cr, qj_v, qj_ra, qj_rdy, pj_v, pj_a, pj_ra, pj_rdy, qk_busy, pv_busy;
    wire [QSA-1:0] qj_a;
    wire [QSB-1:0] qj_b, pj_b;
    wire [NGQ-1:0]   s_v;
    wire [NGQ*I-1:0] s_d;
    wire             s_cr;
    dimm_tile_top #(.M(S), .N(BKV), .K(D), .R(R), .C(C), .P(P), .N_E(N_E), .X_S(X_S),
                    .A_DOM(0), .A_SIGNED(1), .A_CH(P_PROJ), .A_SLOTS(RB), .A_FRAME(0), .A_ROWS(1),
                    .B_DOM(0), .B_SIGNED(1), .B_CH(P_PROJ), .B_SLOTS(NBLK), .TRANS_B(1), .NARROW(5), .C_CAP(2)) u_qk (
        .clk(clk), .reset(reset),
        .a_v(gq_v), .a_d(gq_d), .a_cr(qa_cr), .b_v(gk_v), .b_d(gk_d), .b_cr(qb_cr),
        .j_v(qj_v), .j_a(qj_a), .j_b(qj_b), .j_ra(qj_ra), .j_rdy(qj_rdy),
        .c_v(s_v), .c_d(s_d), .c_cr(s_cr), .busy(qk_busy));

    // ---- the online softmax: E4 -> log P (E5), log alpha (E6), log l (E7) ---------------------------------------
    wire [N_EXP-1:0]   lp_v;
    wire [N_EXP*I-1:0] lp_d;
    wire               lp_cr, la_v, la_cr, ll_v, ll_cr, sm_start, sm_busy, sm_done;
    wire [2*S-1:0]     la_d;
    wire [S-1:0]       ll_d;
    softmax_online_top #(.S(S), .BKV(BKV), .N(NSEQ), .R(R), .C(C), .P(P), .N_EXP(N_EXP), .S_CH(NGQ),
                         .LP_CAP(2), .LA_CAP(2), .LL_CAP(1)) u_sm (
        .clk(clk), .reset(reset), .start(sm_start), .busy(sm_busy), .done(sm_done),
        .s_v(s_v), .s_d(s_d), .s_cr(s_cr), .lp_v(lp_v), .lp_d(lp_d), .lp_cr(lp_cr),
        .la_v(la_v), .la_d(la_d), .la_cr(la_cr), .ll_v(ll_v), .ll_d(ll_d), .ll_cr(ll_cr));

    // ---- the PV DIMM: log P (A, window frame, released), v8 rows (B), o_part -> E8 ------------------------------
    wire [NGP-1:0]       p_v;
    wire [NGP*LPV*I-1:0] p_d;
    wire                 p_cr;
    dimm_tile_top #(.M(S), .N(D), .K(BKV), .R(R), .C(C), .P(P), .N_E(N_EP), .X_S(X_S),
                    .A_DOM(1), .A_SIGNED(0), .A_CH(N_EXP), .A_SLOTS(2), .A_FRAME(1), .A_ROWS(AROWS),
                    .B_DOM(0), .B_SIGNED(1), .B_CH(P_PROJ), .B_SLOTS(NBLK), .TRANS_B(0), .NARROW(0), .C_CAP(2)) u_pv (
        .clk(clk), .reset(reset),
        .a_v(lp_v), .a_d(lp_d), .a_cr(lp_cr), .b_v(gv_v), .b_d(gv_d), .b_cr(pb_cr),
        .j_v(pj_v), .j_a(pj_a), .j_b(pj_b), .j_ra(pj_ra), .j_rdy(pj_rdy),
        .c_v(p_v), .c_d(p_d), .c_cr(p_cr), .busy(pv_busy));

    // ---- the accumulator: E8, E6, E7 -> the final O8 values (E9) ------------------------------------------------
    wire run_done;
    softmax_online_acc #(.S(S), .D(D), .R(R), .C(C), .P(P), .N_OC(N_OC), .NBLK(NBLK), .SO(LN), .LN(LN),
                         .P_CH(NGP), .VWP(VWP)) u_acc (
        .clk(clk), .reset(reset),
        .p_v(p_v), .p_d(p_d), .p_cr(p_cr), .la_v(la_v), .la_d(la_d), .la_cr(la_cr),
        .ll_v(ll_v), .ll_d(ll_d), .ll_cr(ll_cr), .o_v(o_v), .o_d(o_d), .run_done(run_done));

    // ---- the controller -----------------------------------------------------------------------------------------
    att_ctrl #(.NSEQ(NSEQ), .S(S), .BKV(BKV), .I(I), .P_PROJ(P_PROJ), .LOADX(LOADX)) u_ctrl (
        .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done), .x_v(x_v), .x_rdy(x_rdy),
        .gq_rdy(gq_rdy), .gk_rdy(gk_rdy), .gv_rdy(gv_rdy), .qa_cr(qa_cr), .qb_cr(qb_cr), .pb_cr(pb_cr),
        .qj_v(qj_v), .qj_a(qj_a), .qj_b(qj_b), .qj_ra(qj_ra), .qj_rdy(qj_rdy),
        .pj_v(pj_v), .pj_a(pj_a), .pj_b(pj_b), .pj_ra(pj_ra), .pj_rdy(pj_rdy),
        .sm_start(sm_start), .sm_busy(sm_busy), .run_done(run_done));
endmodule

// o_planes: A buffer for the bit-plane words of the head. The head gives 8 plane words for each wave, and a wave has
//   several rows side by side. This module gives one row to the GEMM in each pass: 8 plane words, then 2 idle cycles.
module o_planes #(                                // one parameter on each line: the top generator reads this header
    parameter WW = 512,                           // bits in one input word: the elements of one wave
    parameter D = 64,                             // elements in one row = bits in one output word
    parameter RPW = 8,                            // rows in one full wave
    parameter NWV = 8,                            // waves in one softmax run
    parameter RLW = 8,                            // rows in the last wave of a softmax run
    parameter DEPTH = 128                         // input words that the FIFO holds: a power of two
) (
    input  wire          clk,
    input  wire          reset,
    input  wire          o_v,                     // the plane words of the head, push
    input  wire [WW-1:0] o_d,
    output wire          a_v,                     // the plane words of one row, for the GEMM
    output wire [D-1:0]  a_d
);
    localparam LD = $clog2(DEPTH);
    localparam LR = $clog2(RPW + 1);
    localparam LV = (NWV > 1) ? $clog2(NWV) : 1;

    // Guard: a wave has a whole number of rows, the last wave has 1 to RPW rows, and DEPTH is a power of two.
    generate
        if (WW % D != 0 || RPW != WW / D || RLW < 1 || RLW > RPW || NWV < 1
            || (DEPTH & (DEPTH - 1)) != 0 || DEPTH < 16) begin : g_bad_param
            o_planes_parameters_outside_domain u_bad ();
        end
    endgenerate

    // The FIFO: one 1R1W memory, as the FIFOs of attn_core. A write to a full FIFO is a design error.
    reg  [WW-1:0] mem [0:DEPTH-1];
    reg  [WW-1:0] q;
    reg  [LD-1:0] wp, rp;
    reg  [LD:0]   cnt, n;
    reg           pd;
    wire          full  = cnt[LD];
    wire          empty = (n == 0);
    wire          push  = o_v && !full;
    wire          pop;
    wire [LD-1:0] ra    = rp + pop;
    always @(posedge clk) if (push) mem[wp] <= o_d;
    always @(posedge clk) q <= mem[ra];
    always @(posedge clk) begin
        if (reset) begin wp <= 0; rp <= 0; cnt <= 0; n <= 0; pd <= 1'b0; end
        else begin
            wp  <= wp + push;
            rp  <= ra;
            cnt <= cnt + push - pop;
            n   <= n + pd - pop;
            pd  <= push;
        end
    end

    // The ring: the 8 plane words of one wave, plane 0 at the low end. In a pass, each cycle gives the low D bits of
    // one plane word, then that word moves D bits to the right and goes to the top. Thus the next pass gives the next row.
    reg  [8*WW-1:0] ring;
    reg             send;                         // 0: the module loads a wave; 1: it sends the rows of the wave
    reg  [3:0]      c;                            // load: words that are in; send: the cycle in the pass, 0 to 9
    reg  [LR-1:0]   rows;                         // rows of this wave that are not yet sent
    reg  [LV-1:0]   wv;                           // index of the wave in the softmax run
    assign pop = !send && !empty;
    assign a_v = send && !c[3];
    assign a_d = ring[D-1:0];
    always @(posedge clk) begin
        if (reset) begin
            send <= 1'b0; c <= 4'd0; rows <= 0; wv <= 0;
        end else if (!send) begin
            if (pop) begin
                ring <= {q, ring[8*WW-1:WW]};
                if (c == 4'd7) begin send <= 1'b1; c <= 4'd0; rows <= (wv == NWV - 1) ? RLW : RPW; end
                else c <= c + 4'd1;
            end
        end else begin
            if (!c[3]) ring <= {ring[WW-1:0] >> D, ring[8*WW-1:WW]};
            if (c == 4'd9) begin
                c <= 4'd0;
                rows <= rows - 1'b1;
                if (rows == 1) begin send <= 1'b0; wv <= (wv == NWV - 1) ? 0 : wv + 1'b1; end
            end else c <= c + 4'd1;
        end
    end
endmodule

// dpe_oproj: The output projection of the DPE-based head: o_planes and one gemm_top with the sizes exchanged
//   (K = D, N = DM).
module dpe_oproj #(                               // one parameter on each line: the top generator reads this header
    parameter DM = 128,                           // d_model
    parameter D = 64,                             // head width d
    parameter R = 128,                            // the crossbar size
    parameter C = 64,
    parameter P = 8,                              // plane words in one window
    parameter S = 64,                             // query rows in one softmax run
    parameter N_OC = 8,                           // windows in one wave of the head
    // Derived parameters: do not set them.
    parameter I = (R < C) ? R : C,                // elements in one window
    parameter WW = N_OC * I,                      // bits in one plane word of the head
    parameter HO = (DM + C - 1) / C,              // column tiles of the output projection
    parameter COLS_O = (HO > 1) ? C : DM,         // columns that one of these tiles uses
    parameter YW = HO * COLS_O                    // bits in one Y plane word
) (
    input  wire          clk,
    input  wire          reset,
    input  wire          o_v,                     // the plane words of the head, push
    input  wire [WW-1:0] o_d,
    output wire          y_v,                     // the Y rows: 8 plane words for each row
    output wire [YW-1:0] y_d
);
    localparam RPW = WW / D;                                  // rows in one full wave
    localparam POC = S * D / I;                               // windows in one softmax run
    localparam NWV = (POC + N_OC - 1) / N_OC;                 // waves in one softmax run
    localparam RLW = (POC - (NWV - 1) * N_OC) * I / D;        // rows in the last wave
    localparam FD  = 1 << $clog2(16 * NWV);                   // FIFO depth: two softmax runs

    // Guard: the derived parameters keep their values, and a window has a whole number of rows.
    generate
        if (I != ((R < C) ? R : C) || WW != N_OC * I || HO != (DM + C - 1) / C || COLS_O != ((HO > 1) ? C : DM)
            || YW != HO * COLS_O || P != 8 || I % D != 0 || D > R) begin : g_bad_param
            dpe_oproj_parameters_outside_domain u_bad ();
        end
    endgenerate

    wire         a_v;
    wire [D-1:0] a_d;
    o_planes #(.WW(WW), .D(D), .RPW(RPW), .NWV(NWV), .RLW(RLW), .DEPTH(FD)) u_op (
        .clk(clk), .reset(reset), .o_v(o_v), .o_d(o_d), .a_v(a_v), .a_d(a_d));
    gemm_top #(.K(D), .N(DM), .R(R), .C(C), .P(P), .ROWS_USED(D), .COLS_USED(COLS_O)) u_gemm (
        .clk(clk), .reset(reset), .act_in(a_d), .act_en(a_v),
`ifdef SIM
        .weight_in(8'd0), .weight_en(1'b0),       // the weight port of the simulation twin: the testbench loads the weights
`endif
        .MSB_SA_Ready(), .data_out(y_d), .dpe_done(), .reg_full(), .out_valid(y_v));
endmodule

// dpe_attention_o: The DPE-based head with the output projection: att_head and dpe_oproj.
module dpe_attention_o #(                         // one parameter on each line: the top generator reads this header
    parameter NSEQ   = 128,                       // tokens n
    parameter DM     = 128,                       // d_model
    parameter D      = 64,                        // head width d
    parameter BKV    = 16,                        // keys in one block
    parameter R      = 64,                        // the crossbar size
    parameter C      = 64,
    parameter P      = 8,                         // plane words in one window
    parameter N_EXP  = 2,                         // the mapping of att_head (scripts/mapping.py)
    parameter N_E    = 128,
    parameter N_EP   = 128,
    parameter N_OC   = 8,
    parameter P_PROJ = 1,
    parameter X_S    = 16,
    // Derived parameters: do not set them.
    parameter V      = (DM + R - 1) / R,          // row tiles of one Q, K or V projection
    parameter ROWS_X = (V == 1) ? DM : R,         // rows that a Q, K or V projection uses
    parameter I      = (R < C) ? R : C,           // elements in one window
    parameter HO     = (DM + C - 1) / C,          // column tiles of the output projection
    parameter COLS_O = (HO > 1) ? C : DM,         // columns that one of these tiles uses
    parameter YW     = HO * COLS_O                // bits in one Y plane word
) (
    input  wire                       clk,
    input  wire                       reset,
    input  wire                       start,
    output wire                       busy,
    output reg                        done,
    output wire [P_PROJ-1:0]          x_rdy,      // the token rows, as att_head takes them
    input  wire [P_PROJ-1:0]          x_v,
    input  wire [P_PROJ*V*ROWS_X-1:0] x_d,
    output wire                       y_v,        // the Y rows: NSEQ rows of 8 plane words
    output wire [YW-1:0]              y_d
);
    localparam S  = (NSEQ < I) ? NSEQ : I;        // query rows in one softmax run
    localparam NW = NSEQ * 8;                     // Y plane words in one pass
    localparam LW = $clog2(NW);

    // The head of today.
    wire              o_v;
    wire [N_OC*I-1:0] o_d;
    att_head #(.NSEQ(NSEQ), .DM(DM), .D(D), .BKV(BKV), .R(R), .C(C), .P(P), .N_EXP(N_EXP), .N_E(N_E), .N_EP(N_EP),
               .N_OC(N_OC), .P_PROJ(P_PROJ), .X_S(X_S)) u_head (
        .clk(clk), .reset(reset), .start(start), .busy(), .done(),
        .x_rdy(x_rdy), .x_v(x_v), .x_d(x_d), .o_v(o_v), .o_d(o_d));

    // The output projection.
    dpe_oproj #(.DM(DM), .D(D), .R(R), .C(C), .P(P), .S(S), .N_OC(N_OC)) u_po (
        .clk(clk), .reset(reset), .o_v(o_v), .o_d(o_d), .y_v(y_v), .y_d(y_d));

    // done comes one cycle after the last Y word. busy is high from the cycle after start to done.
    reg [LW-1:0] yn;
    reg          running;
    assign busy = running;
    always @(posedge clk) begin
        if (reset) begin yn <= 0; done <= 1'b0; running <= 1'b0; end
        else begin
            done <= y_v && (yn == NW - 1);
            if (y_v) yn <= (yn == NW - 1) ? 0 : yn + 1'b1;
            if (start) running <= 1'b1;
            else if (done) running <= 1'b0;
        end
    end
endmodule
