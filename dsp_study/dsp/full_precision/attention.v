// dsp_study/dsp/full_precision/attention.v — the DSP-only head, full precision (PLAN.md, exp.md D40 and D39).
// It is a copy of dsp/attention.v with the widths of the integer head: Q and K of 13 bits, V of 8 bits, exact scores
// of 32 bits, P of 17 bits, O of 16 bits. The ports of dsp_attention_o are those of dsp/attention.v.
// Function: one attention head with each product on DSPs. The exp unit is a table. It has no crossbar.
// Weights: Wq, Wk, Wv and Wo are in BRAMs before the run. No logic loads them (dsp/proj.v, the w_we port).
// Top modules: dsp_attention = three dsp_proj and one attn_core; dsp_attention_o = the head with the output
//   projection (the head, o_rows, and 1 or 3 more dsp_proj).
// Modules in this file: attn_core, dsp_attention, o_rows and dsp_attention_o.
// Modules from the other files of this folder: dsp_softmax and nl_table (softmax.v), dsp_dimm (dimm.v), dsp_gemm and
// dsp_proj (proj.v). scripts/gen.py puts these files before this file in the launch file.
// Test: run.py sim core for attn_core, run.py sim head for dsp_attention_o.
// hybrid/full_precision/attention.v has the same attn_core and o_rows. scripts/check_modules.py checks that the copies
// are identical.

// attn_core: The attention core: the two DIMMs, the softmax, three FIFOs, and the logic that starts the jobs and the
//   softmax runs.
module attn_core #(                               // one parameter on each line: the top generator reads this header
    parameter NSEQ = 128,                         // tokens n
    parameter D = 64,                             // head width d
    parameter BKV = 16,                           // keys in one block
    parameter R = 128,                            // the crossbar size that sets the tiling
    parameter C = 64,
    parameter OW = 21,                            // not used: the core derives the bits of o_part (OPW). The
    parameter FS = 7,                             //   two parameters stay for the top generator
    parameter CH = 4,                             // DSPs in one chain of a DIMM
    parameter SF_DEPTH = 256,                     // depth of the scores FIFO, in words
    parameter PF_DEPTH = 128,                     // depth of the P FIFO, in words
    parameter OF_DEPTH = 256,                     // depth of the o_part FIFO, in words
    parameter LEAD = (R < C) ? (NSEQ / BKV - 1) * (8 * D / R - 1) + 15 : (NSEQ / BKV - 1) * (8 * D / C - 1) + 15,
    parameter RPC = 0,                            // row time of a slow head, in cycles (Hybrid: 10); 0 = not slow
    parameter QB = 13,                            // bits of one Q and K value (the Hybrid head: 8)
    parameter OB = 16,                            // bits of one O value (the Hybrid head: 8)
    parameter CC = 36933,                         // the exp scale u = d c of the softmax: the mantissa c,
    parameter CSH = (2 * QB + $clog2(D) > 21) ? 2 * QB + $clog2(D) - 21 : 0,       //   the cut of d,
    parameter CE = (2 * QB + $clog2(D) > 21) ? 17 : 2 * QB + $clog2(D) - 4,        //   and the right shift of d c.
                                                  // The defaults: a full score range of +-50 nat
    // Derived parameters: do not set them.
    parameter I = (R < C) ? R : C,                // values in one window
    parameter S = (NSEQ < I) ? NSEQ : I,          // query rows in one softmax run
    parameter Q = I / 8,                          // values in one word
    parameter LN = $clog2(NSEQ),                  // shift of the softmax
    parameter TO = D * Q / BKV                    // values in one O word
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              start,
    output wire              busy,
    output reg               done,
    input  wire              q_v,                 // the Q rows: NSEQ rows of NTQ words, in token order
    input  wire [Q*QB-1:0]   q_d,
    output wire              q_rdy,
    input  wire              k_v,                 // the K rows
    input  wire [Q*QB-1:0]   k_d,
    output wire              k_rdy,
    input  wire              v_v,                 // the V rows
    input  wire [Q*8-1:0]    v_d,
    output wire              v_rdy,
    output wire              o_v,                 // the O rows: WPR words for each row, S rows for each softmax run
    output wire [TO*OB-1:0]  o_d
);
    localparam PB  = 17;                          // bits of one P value
    localparam VB  = 8;                           // bits of one V value
    localparam SB  = 2 * QB + $clog2(D);          // bits of one score: the exact sum of QK^T
    localparam OPW = PB + VB + $clog2(BKV);       // bits of one o_part value: the exact sum of P V over one block
    localparam GO  = (PB + VB + LN > 27) ? PB + VB + LN - 27 : 0;    // the rounding shift of an o_part: o has 27 bits
    localparam LCA = (OB + 2 < 25 - LN) ? OB + 2 : 25 - LN;
    localparam LCB = (LCA < PB) ? LCA : PB;       // bits of l in the reciprocal of the softmax
    localparam SFS = LCB - 1 - (OB - VB) - GO + PB + LN;             // the final shift of the softmax
    localparam RB  = NSEQ / S;                    // softmax runs
    localparam B   = NSEQ / BKV;                  // key blocks
    localparam WPR = BKV / Q;                     // words in one row of scores, of P and of O
    localparam T   = S * WPR;                     // words in one block; also the cycles of one softmax slot
    localparam NTQ = D / Q;                       // words in one row of Q, K and V
    localparam NJ  = RB * B;                      // jobs of one DIMM
    localparam LAG = (B - 1) * (NTQ - 1);         // delay of a DIMM at the last block of a run (a job is T + NTQ - 1)
    localparam PVD = 16 + CH;                     // o_part of the first block is ready T - PVD cycles before its read
    // PCW: the copy width of the PV DIMM. It is the smallest width that keeps the PV DIMM in time.
    // PCW = 0: no width is sufficient, and the guard stops the build.
    localparam PCW = ((B - 1) * (NTQ - 1) + PVD <= T) ? 1 :
                     (NTQ % 2 == 0 && (B - 1) * (NTQ / 2 - 1) + PVD <= T) ? 2 :
                     (NTQ % 4 == 0 && (B - 1) * (NTQ / 4 - 1) + PVD <= T) ? 4 :
                     (NTQ % 8 == 0 && (B - 1) * (NTQ / 8 - 1) + PVD <= T) ? 8 : 0;
    localparam PCU = (PCW == 0) ? 1 : PCW;        // the copy width that the PV DIMM gets
    localparam LB  = (B > 1) ? $clog2(B) : 1;
    localparam LJA = (RB > 1) ? $clog2(RB) : 1;
    localparam JW  = $clog2(NJ + 1);
    localparam LRN = $clog2(RB + 1);
    // Long sequences (2026-11-13, dsp_study/exp.md section 9).
    // LEAD0: the lead of run 0. If the rows arrive slowly (RPC > 0), run 0 waits for M0 blocks of scores.
    // SFD: the depth of the scores FIFO as built. It holds the larger lead and one more block.
    // LAGP: the delay of the PV DIMM at its copy width. The P FIFO must hold it.
    localparam M0    = B - ((B - 1) * T) / ((RPC > 0) ? BKV * RPC : 1) + 1;
    localparam LEAD0 = (RPC * (NSEQ - S) <= (B - 1) * (T + NTQ - 1) + 15) ? LEAD : M0 * T;
    localparam LMAX  = (LEAD0 > LEAD) ? LEAD0 : LEAD;
    localparam SFD   = (LMAX + T > SF_DEPTH) ? (1 << $clog2(LMAX + T)) : SF_DEPTH;
    localparam LAGP  = (B - 1) * (NTQ / PCU - 1);
    localparam LSF = $clog2(SFD);
    localparam LPF = $clog2(PF_DEPTH);
    localparam LOF = $clog2(OF_DEPTH);
    localparam [LSF:0] SFT = T;                   // one block of scores
    localparam [LOF:0] OFT = T;                   // one block of o_part

    // Guard: the elaboration stops outside the domain of the core.
    // It checks the derived parameters, the powers of two, the FIFO depths, the two leads and the copy width.
    generate
        if (I != ((R < C) ? R : C) || S != ((NSEQ < I) ? NSEQ : I) || Q != I / 8 || LN != $clog2(NSEQ)
            || TO != D * Q / BKV || C > R || (NSEQ & (NSEQ - 1)) != 0 || (BKV & (BKV - 1)) != 0 || B < 2 || NTQ < 1
            || (SF_DEPTH & (SF_DEPTH - 1)) != 0 || (PF_DEPTH & (PF_DEPTH - 1)) != 0 || (OF_DEPTH & (OF_DEPTH - 1)) != 0
            || SFD < 2 * T || OF_DEPTH < 2 * T || PF_DEPTH < 4 || PF_DEPTH < LAGP || LEAD < LAG || LEAD < 1
            || LEAD0 < LAG || RPC < 0 || PCW == 0)
        begin : g_bad_param
            attn_core_parameters_outside_domain u_bad ();
        end
    endgenerate

    // Run control: one start for each reset. The core runs from the cycle after start to done.
    reg running, started;
    assign busy = running;
    always @(posedge clk) begin
        if (reset) begin running <= 1'b0; started <= 1'b0; end
        else if (start && !started) begin running <= 1'b1; started <= 1'b1; end
        else if (done) running <= 1'b0;
    end

    wire              sc_v;                       // QK DIMM -> scores FIFO
    wire [Q*SB-1:0]   sc_d;
    wire              s_rd;                       // the softmax takes one score word in this cycle
    wire              p_v;                        // softmax -> P FIFO
    wire [Q*PB-1:0]   p_d;
    wire              pa_rdy;                     // the PV DIMM takes one P word when this is high
    wire              op_v;                       // PV DIMM -> o_part FIFO
    wire [TO*OPW-1:0] op_d;
    wire              op_rd;                      // the softmax takes one o_part word in this cycle
    wire              sm_done;

    // The three FIFOs. Each FIFO is one 1R1W memory.
    // A word that goes in at cycle c is at the output from cycle c + 2.
    // A write to a full FIFO and a read from an empty FIFO are design errors. The testbench counts them.
    reg  [Q*SB-1:0]   sf_mem [0:SFD-1];           // scores
    reg  [Q*SB-1:0]   sf_q;
    reg  [LSF-1:0]    sf_wp, sf_rp;
    reg  [LSF:0]      sf_cnt, sf_n;
    reg               sf_pd;
    wire              sf_full  = sf_cnt[LSF];
    wire              sf_empty = (sf_n == 0);
    wire              sf_push  = sc_v && !sf_full;
    wire              sf_pop   = s_rd && !sf_empty;
    wire [LSF-1:0]    sf_ra    = sf_rp + sf_pop;
    always @(posedge clk) if (sf_push) sf_mem[sf_wp] <= sc_d;
    always @(posedge clk) sf_q <= sf_mem[sf_ra];
    always @(posedge clk) begin
        if (reset) begin sf_wp <= 0; sf_rp <= 0; sf_cnt <= 0; sf_n <= 0; sf_pd <= 1'b0; end
        else begin
            sf_wp  <= sf_wp + sf_push;
            sf_rp  <= sf_ra;
            sf_cnt <= sf_cnt + sf_push - sf_pop;
            sf_n   <= sf_n + sf_pd - sf_pop;
            sf_pd  <= sf_push;
        end
    end

    reg  [Q*PB-1:0]   pf_mem [0:PF_DEPTH-1];      // P
    reg  [Q*PB-1:0]   pf_q;
    reg  [LPF-1:0]    pf_wp, pf_rp;
    reg  [LPF:0]      pf_cnt, pf_n;
    reg               pf_pd;
    wire              pf_full  = pf_cnt[LPF];
    wire              pf_empty = (pf_n == 0);
    wire              pf_push  = p_v && !pf_full;
    wire              pf_pop   = pa_rdy && !pf_empty;
    wire [LPF-1:0]    pf_ra    = pf_rp + pf_pop;
    always @(posedge clk) if (pf_push) pf_mem[pf_wp] <= p_d;
    always @(posedge clk) pf_q <= pf_mem[pf_ra];
    always @(posedge clk) begin
        if (reset) begin pf_wp <= 0; pf_rp <= 0; pf_cnt <= 0; pf_n <= 0; pf_pd <= 1'b0; end
        else begin
            pf_wp  <= pf_wp + pf_push;
            pf_rp  <= pf_ra;
            pf_cnt <= pf_cnt + pf_push - pf_pop;
            pf_n   <= pf_n + pf_pd - pf_pop;
            pf_pd  <= pf_push;
        end
    end

    reg  [TO*OPW-1:0] of_mem [0:OF_DEPTH-1];      // o_part
    reg  [TO*OPW-1:0] of_q;
    reg  [LOF-1:0]    of_wp, of_rp;
    reg  [LOF:0]      of_cnt, of_n;
    reg               of_pd;
    wire              of_full  = of_cnt[LOF];
    wire              of_empty = (of_n == 0);
    wire              of_push  = op_v && !of_full;
    wire              of_pop   = op_rd && !of_empty;
    wire [LOF-1:0]    of_ra    = of_rp + of_pop;
    always @(posedge clk) if (of_push) of_mem[of_wp] <= op_d;
    always @(posedge clk) of_q <= of_mem[of_ra];
    always @(posedge clk) begin
        if (reset) begin of_wp <= 0; of_rp <= 0; of_cnt <= 0; of_n <= 0; of_pd <= 1'b0; end
        else begin
            of_wp  <= of_wp + of_push;
            of_rp  <= of_ra;
            of_cnt <= of_cnt + of_push - of_pop;
            of_n   <= of_n + of_pd - of_pop;
            of_pd  <= of_push;
        end
    end

    // The jobs. QK job j uses Q tile j / B and key block j mod B. PV job j uses key block j mod B.
    // The core gives a job only when the output FIFO has room for one block that no other job holds.
    // *_res counts the words in the FIFO and the words that the taken jobs will send.
    reg  [JW-1:0]     qj_n, pj_n;                 // jobs taken
    reg  [LSF:0]      sf_res;
    reg  [LOF:0]      of_res;
    wire              qj_rdy, pj_rdy;
    wire              qj_v    = running && (qj_n != NJ) && (sf_res <= SFD - T);
    wire              pj_v    = running && (pj_n != NJ) && (of_res <= OF_DEPTH - T);
    wire              qj_take = qj_v && qj_rdy;
    wire              pj_take = pj_v && pj_rdy;
    wire [LB-1:0]     qj_b    = qj_n[LB-1:0];
    wire [LB-1:0]     pj_b    = pj_n[LB-1:0];
    wire [LJA-1:0]    qj_a;
    generate
        if (RB > 1) begin : g_ja
            assign qj_a = qj_n[LB +: LJA];
        end else begin : g_ja1
            assign qj_a = 1'b0;
        end
    endgenerate
    always @(posedge clk) begin
        if (reset) begin qj_n <= 0; pj_n <= 0; sf_res <= 0; of_res <= 0; end
        else begin
            if (qj_take) qj_n <= qj_n + 1'b1;
            if (pj_take) pj_n <= pj_n + 1'b1;
            sf_res <= sf_res + (qj_take ? SFT : {(LSF+1){1'b0}}) - sf_pop;
            of_res <= of_res + (pj_take ? OFT : {(LOF+1){1'b0}}) - of_pop;
        end
    end

    // The softmax runs. A run starts when the softmax is idle and the scores FIFO has the lead.
    // done comes one cycle after the done of the last run.
    reg               sm_idle;
    reg  [LRN-1:0]    run;                        // softmax runs that are done
    wire              sm_start = running && sm_idle && (run != RB) && (sf_n >= ((run == 0) ? LEAD0 : LEAD));
    always @(posedge clk) begin
        if (reset) begin sm_idle <= 1'b1; run <= 0; done <= 1'b0; end
        else begin
            if (sm_start) sm_idle <= 1'b0;
            if (sm_done) begin sm_idle <= 1'b1; run <= run + 1'b1; end
            done <= sm_done && (run == RB - 1);
        end
    end

    // The instances.
    dsp_dimm #(.M(S), .K(D), .N(BKV), .TN(Q), .CH(CH), .Q(Q), .A_SLOTS(RB), .B_SLOTS(B), .TRANS_B(1), .SHIFT(0),
               .OW(SB), .AB(QB), .BB(QB)) u_qk (
        .clk(clk), .reset(reset), .a_v(q_v), .a_d(q_d), .a_rdy(q_rdy), .b_v(k_v), .b_d(k_d), .b_rdy(k_rdy),
        .j_v(qj_v), .j_a(qj_a), .j_b(qj_b), .j_rdy(qj_rdy), .c_v(sc_v), .c_d(sc_d), .busy(), .done());
    dsp_softmax #(.S(S), .BKV(BKV), .N(NSEQ), .D(D), .C(C), .OW(OPW), .LN(LN), .SO(GO), .FS(SFS), .SB(SB), .OB(OB),
                  .CSH(CSH), .CC(CC), .CE(CE)) u_sm (
        .clk(clk), .reset(reset), .start(sm_start), .s_rd(s_rd), .s_d(sf_q), .p_v(p_v), .p_d(p_d),
        .op_rd(op_rd), .op_d(of_q), .y_v(o_v), .y_d(o_d), .done(sm_done));
    dsp_dimm #(.M(S), .K(BKV), .N(D), .TN(TO), .CH(CH), .Q(Q), .A_SLOTS(0), .B_SLOTS(B), .TRANS_B(0), .SHIFT(0),
               .OW(OPW), .A_UNS(1), .CPW(PCU), .AB(PB), .BB(VB)) u_pv (
        .clk(clk), .reset(reset), .a_v(!pf_empty), .a_d(pf_q), .a_rdy(pa_rdy), .b_v(v_v), .b_d(v_d), .b_rdy(v_rdy),
        .j_v(pj_v), .j_a(1'b0), .j_b(pj_b), .j_rdy(pj_rdy), .c_v(op_v), .c_d(op_d), .busy(), .done());
endmodule

// dsp_attention: The DSP-only head: three dsp_proj and one attn_core.
module dsp_attention #(                           // one parameter on each line: the top generator reads this header
    parameter NSEQ = 128,                         // tokens n
    parameter DM = 128,                           // d_model
    parameter D = 64,                             // head width d
    parameter BKV = 16,                           // keys in one block
    parameter R = 128,                            // the crossbar size that sets the tiling (this head has no crossbar)
    parameter C = 64,
    parameter OW = 21,                            // not used: the core derives its widths. The two parameters
    parameter FS = 7,                             //   stay for the top generator
    parameter CH = 4,                             // DSPs in one chain
    parameter SHIFT = $clog2(DM),                 // right shift of the V projection before the saturation to 8 bits
    // Derived parameters: do not set them.
    parameter I = (R < C) ? R : C,                // values in one window
    parameter S = (NSEQ < I) ? NSEQ : I,          // query rows in one softmax run
    parameter Q = I / 8,                          // values in one word of the core
    parameter LN = $clog2(NSEQ),
    parameter TO = D * Q / BKV,                   // values in one O word
    parameter XW = DM,                            // bits in one token word
    parameter OB = 16                             // bits of one O value
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              start,
    output wire              busy,
    output wire              done,
    input  wire              x_v,                 // the token rows: NSEQ rows of 8 words
    input  wire [XW-1:0]     x_d,
    output wire              x_rdy,
    input  wire [3*DM/4-1:0] w_we,                // the weight BRAMs: one write enable for each bank of Wq, Wk, Wv
    input  wire [$clog2(D)-1:0] w_a,              // the column of W
    input  wire [31:0]       w_d,                 // the 4 bytes of the bank
    output wire              o_v,                 // the O rows: D/TO words for each row
    output wire [TO*OB-1:0]  o_d
);
    localparam QB  = 13;                          // bits of one Q and K value: the exact QK^T sum is 32 bits
    localparam SHQ = (SHIFT > QB - 8) ? SHIFT - (QB - 8) : 0;       // the Q and K projections: QB - 8 more bits below
    localparam XN  = NSEQ * 8;                    // token words in one pass
    localparam LXN = $clog2(XN);
    localparam GW  = DM / 4;                      // weight banks of one matrix

    // Guard: the derived parameters keep their values, and NSEQ is a power of two.
    generate
        if (I != ((R < C) ? R : C) || S != ((NSEQ < I) ? NSEQ : I) || Q != I / 8 || LN != $clog2(NSEQ)
            || TO != D * Q / BKV || XW != DM || (NSEQ & (NSEQ - 1)) != 0 || NSEQ < 2 || D < 2)
        begin : g_bad_param
            dsp_attention_parameters_outside_domain u_bad ();
        end
    endgenerate

    // The weights Wq, Wk and Wv are in the BRAMs of the three projections before the run. The head has no logic that
    // loads them: bits 0 to GW - 1 of w_we are the bank enables of Wq, then those of Wk, then those of Wv.

    // The token load: each word goes into the three X memories. The projections start after the last word.
    reg [LXN:0] xn;                               // token words taken; bit LXN is 1 when all rows are in
    reg         p_start;
    assign x_rdy = ~xn[LXN];
    wire xt = x_v & x_rdy;
    always @(posedge clk) begin
        if (reset) begin
            xn <= {(LXN+1){1'b0}}; p_start <= 1'b0;
        end else begin
            p_start <= xt & (xn == XN - 1);
            if (xt) xn <= xn + 1'b1;
        end
    end

    // The three projections. They operate together.
    wire           yq_v, yk_v, yv_v;
    wire [Q*QB-1:0] yq_d, yk_d;
    wire [Q*8-1:0]  yv_d;
    dsp_proj #(.NTOK(NSEQ), .DM(DM), .D(D), .TN(Q), .CH(CH), .SHIFT(SHQ), .Q(Q), .CB(QB)) u_pq (
        .clk(clk), .reset(reset), .x_v(xt), .x_d(x_d), .x_rdy(), .w_we(w_we[0 +: GW]), .w_a(w_a), .w_d(w_d),
        .start(p_start), .y_v(yq_v), .y_d(yq_d), .done());
    dsp_proj #(.NTOK(NSEQ), .DM(DM), .D(D), .TN(Q), .CH(CH), .SHIFT(SHQ), .Q(Q), .CB(QB)) u_pk (
        .clk(clk), .reset(reset), .x_v(xt), .x_d(x_d), .x_rdy(), .w_we(w_we[GW +: GW]), .w_a(w_a), .w_d(w_d),
        .start(p_start), .y_v(yk_v), .y_d(yk_d), .done());
    dsp_proj #(.NTOK(NSEQ), .DM(DM), .D(D), .TN(Q), .CH(CH), .SHIFT(SHIFT), .Q(Q)) u_pv (
        .clk(clk), .reset(reset), .x_v(xt), .x_d(x_d), .x_rdy(), .w_we(w_we[2*GW +: GW]), .w_a(w_a), .w_d(w_d),
        .start(p_start), .y_v(yv_v), .y_d(yv_d), .done());

    // The core. Its row ports are always ready.
    attn_core #(.NSEQ(NSEQ), .D(D), .BKV(BKV), .R(R), .C(C), .OW(OW), .FS(FS), .CH(CH), .QB(QB), .OB(OB)) u_core (
        .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done),
        .q_v(yq_v), .q_d(yq_d), .q_rdy(), .k_v(yk_v), .k_d(yk_d), .k_rdy(), .v_v(yv_v), .v_d(yv_d), .v_rdy(),
        .o_v(o_v), .o_d(o_d));
endmodule

// o_rows: A FIFO for the O words of the head. It splits each O word into PR words for the output projection, the low
//   part first, and gives one word in each cycle that x_rdy is high.
module o_rows #(                                  // one parameter on each line: the top generator reads this header
    parameter IW = 256,                           // bits in one input word (one O word of the head)
    parameter XW = 64,                            // bits in one output word (one input word of the projection)
    parameter DEPTH = 256                         // input words that the FIFO holds: a power of two
) (
    input  wire          clk,
    input  wire          reset,
    input  wire          o_v,                     // the O words, push
    input  wire [IW-1:0] o_d,
    output wire          x_v,                     // the words for the projection
    output wire [XW-1:0] x_d,
    input  wire          x_rdy
);
    localparam PR = IW / XW;                      // output words in one input word
    localparam LD = $clog2(DEPTH);
    localparam LP = (PR > 1) ? $clog2(PR) : 1;

    // Guard: IW is a whole number of output words, and PR and DEPTH are powers of two.
    generate
        if (IW % XW != 0 || (PR & (PR - 1)) != 0 || (DEPTH & (DEPTH - 1)) != 0 || DEPTH < 2) begin : g_bad_param
            o_rows_parameters_outside_domain u_bad ();
        end
    endgenerate

    // The FIFO: one 1R1W memory, as the FIFOs of attn_core. A write to a full FIFO is a design error.
    reg  [IW-1:0] mem [0:DEPTH-1];
    reg  [IW-1:0] q;
    reg  [LD-1:0] wp, rp;
    reg  [LD:0]   cnt, n;
    reg           pd;
    wire          full  = cnt[LD];
    wire          empty = (n == 0);
    wire          push  = o_v && !full;
    wire          pop;                            // the splitter takes the first word of the FIFO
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

    // The splitter: a shift register holds one O word. A new word comes in when the last part goes out.
    reg  [IW-1:0] sh;
    reg  [LP:0]   left;                           // parts of sh that are not yet out
    wire          take = x_v && x_rdy;
    assign x_v = (left != 0);
    assign x_d = sh[XW-1:0];
    assign pop = !empty && (left == 0 || (left == 1 && take));
    always @(posedge clk) begin
        if (reset) left <= 0;
        else if (pop) begin sh <= q; left <= PR; end
        else if (take) begin sh <= sh >> XW; left <= left - 1'b1; end
    end
endmodule

// dsp_attention_o: The DSP-only head with the output projection: dsp_attention, o_rows, and PO dsp_proj with the
//   sizes exchanged. One pass of the output projection follows each softmax run.
module dsp_attention_o #(                         // one parameter on each line: the top generator reads this header
    parameter NSEQ = 128,                         // tokens n
    parameter DM = 128,                           // d_model
    parameter D = 64,                             // head width d
    parameter BKV = 16,                           // keys in one block
    parameter R = 128,                            // the crossbar size that sets the tiling (this head has no crossbar)
    parameter C = 64,
    parameter OW = 21,                            // not used: the core derives its widths. The two parameters
    parameter FS = 7,                             //   stay for the top generator
    parameter CH = 4,                             // DSPs in one chain
    parameter SHIFT = $clog2(DM),                 // right shift of the V projection before the saturation to 8 bits
    // Derived parameters: do not set them.
    parameter I = (R < C) ? R : C,                // values in one window
    parameter S = (NSEQ < I) ? NSEQ : I,          // query rows in one softmax run
    parameter Q = I / 8,                          // values in one word of the core
    parameter TO = D * Q / BKV,                   // values in one O word
    parameter XW = DM,                            // bits in one token word
    parameter NI = DM & (~DM + 1),                // columns of one output projection instance: the largest power of
                                                  // two that divides DM (exp.md D25)
    parameter PO = DM / NI,                       // output projection instances: the odd factor of DM (1, 3, 9)
    parameter TNO = Q * NI / D,                   // lanes of one instance
    parameter YW = PO * TNO * 8                   // bits in one Y word
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              start,
    output wire              busy,
    output wire              done,                // one cycle after the last Y word
    input  wire              x_v,                 // the token rows: NSEQ rows of 8 words
    input  wire [XW-1:0]     x_d,
    output wire              x_rdy,
    input  wire [3*DM/4-1:0] w_we,                // the weight BRAMs: one write enable for each bank of Wq, Wk, Wv
    input  wire [$clog2(D)-1:0] w_a,              // the column of W
    input  wire [31:0]       w_d,                 // the 4 bytes of the bank
    input  wire [PO*D/4-1:0] wo_we,               // the weight BRAMs of the output projection: one enable for each bank
    input  wire [$clog2(NI)-1:0] wo_a,            // the column of Wo in one instance
    input  wire [31:0]       wo_d,                // the 4 bytes of the bank
    output wire              y_v,                 // the Y rows: D/Q words for each row, values
    output wire [YW-1:0]     y_d
);
    localparam T   = S * BKV / Q;                 // O words in one softmax run
    localparam RB  = NSEQ / S;                    // softmax runs = passes of the output projection
    localparam LWN = S * 8;                       // load words in one pass
    localparam LL  = $clog2(LWN);
    localparam LRB = $clog2(RB + 1);
    localparam GO  = D / 4;                       // weight banks of one output projection instance
    localparam OB  = 16;                          // bits of one O value
    localparam SHO = $clog2(D) + OB - 8;          // right shift of the output projection before sat8: O has OB - 8
                                                  // more bits below than an int8

    // Guard: the derived parameters keep their values, NI is a power of two, and the word sizes are whole.
    generate
        if (I != ((R < C) ? R : C) || S != ((NSEQ < I) ? NSEQ : I) || Q != I / 8 || TO != D * Q / BKV || XW != DM
            || NI != (DM & (~DM + 1)) || (NI & (NI - 1)) != 0 || NI < 2 || PO != DM / NI
            || TNO != Q * NI / D || TNO < 1 || (Q * NI) % D != 0 || YW != PO * TNO * 8
            || D % 8 != 0 || (TO * 8) % D != 0)
        begin : g_bad_param
            dsp_attention_o_parameters_outside_domain u_bad ();
        end
    endgenerate

    // The head of today.
    wire            o_v;
    wire [TO*OB-1:0] o_d;
    dsp_attention #(.NSEQ(NSEQ), .DM(DM), .D(D), .BKV(BKV), .R(R), .C(C), .OW(OW), .FS(FS), .CH(CH),
                    .SHIFT(SHIFT), .OB(OB)) u_head (
        .clk(clk), .reset(reset), .start(start), .busy(), .done(),
        .x_v(x_v), .x_d(x_d), .x_rdy(x_rdy), .w_we(w_we), .w_a(w_a), .w_d(w_d), .o_v(o_v), .o_d(o_d));

    // The buffer. It gives the rows of one softmax run only when the projection is not in a pass.
    wire         r_v, r_rdy;
    wire [D*OB/8-1:0] r_d;
    o_rows #(.IW(TO*OB), .XW(D*OB/8), .DEPTH(2*T)) u_or (
        .clk(clk), .reset(reset), .o_v(o_v), .o_d(o_d), .x_v(r_v), .x_d(r_d), .x_rdy(r_rdy));

    // The pass control: load the S rows of one softmax run, give start, wait for done. RB passes in total.
    reg           loading;                        // 1: the projection takes rows
    reg [LL-1:0]  ln;                             // load words taken in this pass
    reg [LRB-1:0] pn;                             // passes done
    reg           p_start;
    wire          p_done;
    assign r_rdy = loading && (pn != RB);
    assign done  = p_done && (pn == RB - 1);
    wire          lt = r_v && r_rdy;
    always @(posedge clk) begin
        if (reset) begin
            loading <= 1'b1; ln <= 0; pn <= 0; p_start <= 1'b0;
        end else begin
            p_start <= lt && (ln == LWN - 1);
            if (lt) begin
                ln <= (ln == LWN - 1) ? 0 : ln + 1'b1;
                if (ln == LWN - 1) loading <= 1'b0;
            end
            if (p_done) begin loading <= 1'b1; pn <= pn + 1'b1; end
        end
    end

    // busy is high from the cycle after start to done.
    reg running;
    assign busy = running;
    always @(posedge clk) begin
        if (reset) running <= 1'b0;
        else if (start) running <= 1'b1;
        else if (done) running <= 1'b0;
    end

    // The PO projection instances. They get the same rows and operate together. Instance p gives columns
    // p NI to p NI + NI - 1 of Y, at bits p TNO 8 of the Y word.
    // Wo is in the BRAMs of the instances before the run: bits p GO to p GO + GO - 1 of wo_we are the bank enables
    // of instance p. No logic loads Wo.
    wire [PO-1:0] pv, pd;
    genvar gp;
    generate
        for (gp = 0; gp < PO; gp = gp + 1) begin : po
            wire [TNO*8-1:0] yd;
            dsp_proj #(.NTOK(S), .DM(D), .D(NI), .TN(TNO), .CH(CH), .SHIFT(SHO), .Q(TNO), .AB(OB)) u_p (
                .clk(clk), .reset(reset), .x_v(lt), .x_d(r_d), .x_rdy(),
                .w_we(wo_we[gp*GO +: GO]), .w_a(wo_a), .w_d(wo_d),
                .start(p_start), .y_v(pv[gp]), .y_d(yd), .done(pd[gp]));
            assign y_d[gp*TNO*8 +: TNO*8] = yd;
        end
    endgenerate
    assign y_v    = pv[0];
    assign p_done = pd[0];
endmodule
