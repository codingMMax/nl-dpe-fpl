// dsp_study/hybrid/full_precision/attention.v — the Hybrid head, full precision (PLAN.md of this folder, exp.md D40).
// It is a copy of hybrid/attention.v. Only attn_core and its instance change: Q, K and V stay the 8 bits of the
// crossbars, the scores are exact (22 bits), P has 17 bits, and O has the 8 bits that the output projection takes.
// Function: one attention head. The projections are the crossbar kernel of the DPE-based head (proj.v = dpe/proj.v).
//   The DIMMs and the softmax are the DSP kernels of the DSP-only head, full precision (dimm.v and softmax.v =
//   dsp/full_precision/).
// Top modules: hybrid_attention = three gemm_top and attn_core; hybrid_attention_o = the head with the output
//   projection (the head, o_rows and one more gemm_top).
// Modules in this file: xpose, attn_core, pack, hybrid_attention, o_rows and hybrid_attention_o: the glue between the
//   kernels. attn_core and o_rows are the text of dsp/full_precision/attention.v. xpose is the text of dpe/nl.v.
// The pins are those of the DPE-based head: token plane words in, Y plane words out.
// scripts/gen.py puts proj.v, softmax.v and dimm.v of this folder before this file in the launch file.
// Test: run.py sim core for attn_core, run.py sim head for hybrid_attention_o.
// scripts/check_modules.py checks the copies.

// xpose: The transposer. It converts a window between bit planes and values. It has two banks, thus windows pass with
//   no gap.
module xpose #(
    parameter E = 64,                       // elements in one window; the word is E bits
    parameter P2B = 1                       // 1: planes in, values out; 0: values in, planes out
) (
    input  wire         clk,
    input  wire         reset,
    input  wire         in_v,
    input  wire [E-1:0] in_d,
    output wire         in_rdy,
    input  wire         out_go,
    output wire         out_pend,
    output reg          out_v,
    output reg  [E-1:0] out_d
);
    localparam NB = E / 8;                  // bytes in one value word
    reg [8*E-1:0] b0, b1;                   // the banks: word w as it arrived at bits w E .. w E + E - 1
    reg [1:0]     full;                     // a bank holds a complete window not yet read out
    reg [2:0]     wi, ro;                   // the word being written / read
    reg           wb, rb, reading;
    wire take = in_v && in_rdy;
    assign in_rdy   = !full[wb];
    assign out_pend = !reading && (rb ? full[1] : full[0]);

    genvar w, i, j, b;
    generate
        for (w = 0; w < 8; w = w + 1) begin : wr
            always @(posedge clk) begin
                if (take && wi == w && !wb) b0[w*E +: E] <= in_d;
                if (take && wi == w &&  wb) b1[w*E +: E] <= in_d;
            end
        end
    endgenerate

    // Each bank, transposed. The wiring is fixed.
    // Values out: byte j of word w is element w NB + j. Planes out: bit i of plane word b is bit b of element i.
    wire [8*E-1:0] t0, t1;
    generate
        if (P2B) begin : p2b
            for (w = 0; w < 8; w = w + 1) begin : ww
                for (j = 0; j < NB; j = j + 1) begin : jj
                    for (b = 0; b < 8; b = b + 1) begin : bb
                        assign t0[w*E + j*8 + b] = b0[b*E + w*NB + j];
                        assign t1[w*E + j*8 + b] = b1[b*E + w*NB + j];
                    end
                end
            end
        end else begin : b2p
            for (b = 0; b < 8; b = b + 1) begin : bb
                for (i = 0; i < E; i = i + 1) begin : ii
                    assign t0[b*E + i] = b0[(i / NB)*E + (i % NB)*8 + b];
                    assign t1[b*E + i] = b1[(i / NB)*E + (i % NB)*8 + b];
                end
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (reset) begin
            full <= 2'b00; wi <= 3'd0; ro <= 3'd0; wb <= 1'b0; rb <= 1'b0; reading <= 1'b0; out_v <= 1'b0;
        end else begin
            if (take) begin
                wi <= wi + 3'd1;
                if (wi == 3'd7) begin
                    wb <= ~wb;
                    if (!wb) full[0] <= 1'b1; else full[1] <= 1'b1;
                end
            end
            if (reading) begin                                   // the writer never touches the bank being read
                ro <= ro + 3'd1;
                if (ro == 3'd7) begin
                    if (!rb) full[0] <= 1'b0; else full[1] <= 1'b0;
                    rb <= ~rb;
                    reading <= out_go && (rb ? full[0] : full[1]);   // straight on with the other bank, or stop
                end
            end else if (out_go && out_pend) begin
                reading <= 1'b1;
            end
            out_v <= reading;
            case ({rb, ro})
                4'd0:  out_d <= t0[0*E +: E];
                4'd1:  out_d <= t0[1*E +: E];
                4'd2:  out_d <= t0[2*E +: E];
                4'd3:  out_d <= t0[3*E +: E];
                4'd4:  out_d <= t0[4*E +: E];
                4'd5:  out_d <= t0[5*E +: E];
                4'd6:  out_d <= t0[6*E +: E];
                4'd7:  out_d <= t0[7*E +: E];
                4'd8:  out_d <= t1[0*E +: E];
                4'd9:  out_d <= t1[1*E +: E];
                4'd10: out_d <= t1[2*E +: E];
                4'd11: out_d <= t1[3*E +: E];
                4'd12: out_d <= t1[4*E +: E];
                4'd13: out_d <= t1[5*E +: E];
                4'd14: out_d <= t1[6*E +: E];
                default: out_d <= t1[7*E +: E];
            endcase
        end
    end
endmodule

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

// pack: It joins PR words of a projection into one word of the core. PR = 1 is a wire.
module pack #(                                    // one parameter on each line: the top generator reads this header
    parameter W = 32,                             // bits in one input word
    parameter PR = 2                              // input words in one output word
) (
    input  wire            clk,
    input  wire            reset,
    input  wire            in_v,
    input  wire [W-1:0]    in_d,
    output wire            out_v,
    output wire [PR*W-1:0] out_d
);
    generate
        if (PR < 1 || (PR & (PR - 1)) != 0 || W < 1) begin : g_bad_param
            pack_parameters_outside_domain u_bad ();
        end
        if (PR == 1) begin : g_wire
            assign out_v = in_v;
            assign out_d = in_d;
        end else begin : g_pack
            localparam LP = $clog2(PR);
            reg [PR*W-1:0] q;                     // the words received, the newest at the top
            reg [LP-1:0]   n;                     // words of this output word that are in
            reg            v;
            always @(posedge clk) begin
                if (in_v) q <= {in_d, q[PR*W-1:W]};
                if (reset) begin
                    n <= {LP{1'b0}}; v <= 1'b0;
                end else begin
                    v <= in_v && (n == PR - 1);
                    if (in_v) n <= n + 1'b1;      // wraps at PR
                end
            end
            assign out_v = v;
            assign out_d = q;
        end
    endgenerate
endmodule

// hybrid_attention: The Hybrid head: the three projections of the DPE-based head and the core of the DSP-only head.
//   The token input is that of att_head (dpe/attention.v): a burst of 8 plane words for each token, on one wire to
//   the three gemm_top. Between each projection and the core, xpose gives the values of a row and pack gives the words
//   of the core.
module hybrid_attention #(                        // one parameter on each line: the top generator reads this header
    parameter NSEQ = 128,                         // tokens n
    parameter DM = 128,                           // d_model
    parameter D = 64,                             // head width d
    parameter BKV = 16,                           // keys in one block
    parameter R = 128,                            // the crossbar size
    parameter C = 64,
    parameter OW = 21,                            // not used: the core derives its widths. The two parameters
    parameter FS = 7,                             //   stay for the top generator
    parameter CH = 4,                             // DSPs in one chain of a DIMM
    // Derived parameters: do not set them.
    parameter I = (R < C) ? R : C,                // values in one window
    parameter S = (NSEQ < I) ? NSEQ : I,          // query rows in one softmax run
    parameter Q = I / 8,                          // values in one word of the core
    parameter LN = $clog2(NSEQ),
    parameter TO = D * Q / BKV,                   // values in one O word
    parameter V = (DM + R - 1) / R,               // row tiles of one projection
    parameter ROWS_X = (V > 1) ? R : DM,          // rows that a projection uses (as in att_head)
    parameter XW = V * ROWS_X                     // bits in one token plane word (as in att_head)
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              start,
    output wire              busy,
    output wire              done,
    input  wire              x_v,                 // the token planes: NSEQ bursts of 8 plane words, as att_head takes them
    input  wire [XW-1:0]     x_d,
    output wire              x_rdy,               // a burst can start in this cycle
    output wire              o_v,                 // the O rows: D/TO words for each row
    output wire [TO*8-1:0]   o_d
);
    localparam LOADX = 8;                         // plane words in one token burst (att_head: LOADX = P)
    localparam LXW   = $clog2(LOADX);
    localparam TW    = $clog2(NSEQ + 1) + 1;      // token count (att_ctrl's TW at P_PROJ = 1)
    localparam YW    = D;                         // a word of xpose: D/8 values; 8 words for each row
    localparam PR    = Q * 8 / YW;                // words of xpose in one word of the core (1 at D = I)

    // Guard: the derived parameters keep their values, D <= C, ROWS_X >= D (as in att_head), and the core words are
    // whole.
    generate
        if (I != ((R < C) ? R : C) || S != ((NSEQ < I) ? NSEQ : I) || Q != I / 8 || LN != $clog2(NSEQ)
            || TO != D * Q / BKV || V != (DM + R - 1) / R || ROWS_X != ((V > 1) ? R : DM) || XW != V * ROWS_X
            || D > C || ROWS_X < D || D % 8 != 0 || (Q * 8) % YW != 0)
        begin : g_bad_param
            hybrid_attention_parameters_outside_domain u_bad ();
        end
    endgenerate

    // The token input of att_ctrl (dpe/attention.v) at P_PROJ = 1. A burst of LOADX plane words starts when x_v is
    // high in a cycle with no burst in progress; x_rdy permits a start. att_ctrl also waits for the buffers of the DPE
    // DIMMs (qa_ok, qb_ok, pb_ok). These terms are not here: the row ports of attn_core are always ready.
    reg  [TW-1:0]  tok;                           // the next token
    reg  [LXW-1:0] wc;                            // planes of the burst in progress (0: none)
    wire           gq_rdy, gk_rdy, gv_rdy;
    always @(posedge clk) begin
        if (reset) begin tok <= 0; wc <= 0; end
        else begin
            if (x_v && (wc == 0)) tok <= tok + 1'b1;
            if (x_v) wc <= (wc == LOADX - 1) ? {LXW{1'b0}} : wc + 1'b1;
        end
    end
    assign x_rdy = busy && (wc == 0) && gq_rdy && gk_rdy && gv_rdy && (tok < NSEQ);

    // The three projections of att_head: one token plane wire to the three gemm_top.
    wire         gq_v, gk_v, gv_v;
    wire [D-1:0] gq_d, gk_d, gv_d;
    gemm_top #(.K(DM), .N(D), .R(R), .C(C), .P(8), .ROWS_USED(ROWS_X), .COLS_USED(D)) u_gq (
        .clk(clk), .reset(reset), .act_in(x_d), .act_en(x_v),
`ifdef SIM
        .weight_in(8'd0), .weight_en(1'b0),       // the weight port of the simulation twin: the testbench loads the weights
`endif
        .MSB_SA_Ready(gq_rdy), .data_out(gq_d), .dpe_done(), .reg_full(), .out_valid(gq_v));
    gemm_top #(.K(DM), .N(D), .R(R), .C(C), .P(8), .ROWS_USED(ROWS_X), .COLS_USED(D)) u_gk (
        .clk(clk), .reset(reset), .act_in(x_d), .act_en(x_v),
`ifdef SIM
        .weight_in(8'd0), .weight_en(1'b0),
`endif
        .MSB_SA_Ready(gk_rdy), .data_out(gk_d), .dpe_done(), .reg_full(), .out_valid(gk_v));
    gemm_top #(.K(DM), .N(D), .R(R), .C(C), .P(8), .ROWS_USED(ROWS_X), .COLS_USED(D)) u_gv (
        .clk(clk), .reset(reset), .act_in(x_d), .act_en(x_v),
`ifdef SIM
        .weight_in(8'd0), .weight_en(1'b0),
`endif
        .MSB_SA_Ready(gv_rdy), .data_out(gv_d), .dpe_done(), .reg_full(), .out_valid(gv_v));

    // Glue: xpose turns the 8 plane words of a row into 8 value words. pack joins them into words of the core.
    wire          yq_v, yk_v, yv_v;
    wire [YW-1:0] yq_d, yk_d, yv_d;
    xpose #(.E(YW), .P2B(1)) u_xq (.clk(clk), .reset(reset), .in_v(gq_v), .in_d(gq_d), .in_rdy(),
                                    .out_go(1'b1), .out_pend(), .out_v(yq_v), .out_d(yq_d));
    xpose #(.E(YW), .P2B(1)) u_xk (.clk(clk), .reset(reset), .in_v(gk_v), .in_d(gk_d), .in_rdy(),
                                    .out_go(1'b1), .out_pend(), .out_v(yk_v), .out_d(yk_d));
    xpose #(.E(YW), .P2B(1)) u_xv (.clk(clk), .reset(reset), .in_v(gv_v), .in_d(gv_d), .in_rdy(),
                                    .out_go(1'b1), .out_pend(), .out_v(yv_v), .out_d(yv_d));
    wire           cq_v, ck_v, cv_v;
    wire [Q*8-1:0] cq_d, ck_d, cv_d;
    pack #(.W(YW), .PR(PR)) u_kq (.clk(clk), .reset(reset), .in_v(yq_v), .in_d(yq_d), .out_v(cq_v), .out_d(cq_d));
    pack #(.W(YW), .PR(PR)) u_kk (.clk(clk), .reset(reset), .in_v(yk_v), .in_d(yk_d), .out_v(ck_v), .out_d(ck_d));
    pack #(.W(YW), .PR(PR)) u_kv (.clk(clk), .reset(reset), .in_v(yv_v), .in_d(yv_d), .out_v(cv_v), .out_d(cv_d));

    // The core of the DSP-only head. Its row ports are always ready. RPC: the projections give one row in 10 cycles.
    // OFD: the o_part FIFO of the core holds two blocks of S * BKV / Q words: 512 words at C = 256 (exp.md D19).
    localparam OFD = (2 * S * BKV / Q > 256) ? 2 * S * BKV / Q : 256;
    attn_core #(.NSEQ(NSEQ), .D(D), .BKV(BKV), .R(R), .C(C), .OW(OW), .FS(FS), .CH(CH), .RPC(10), .OF_DEPTH(OFD),
                .QB(8), .OB(8)) u_core (
        .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done),
        .q_v(cq_v), .q_d(cq_d), .q_rdy(), .k_v(ck_v), .k_d(ck_d), .k_rdy(), .v_v(cv_v), .v_d(cv_d), .v_rdy(),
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

// hybrid_attention_o: The Hybrid head with the output projection: hybrid_attention, o_rows of the DSP-only head, and
//   one gemm_top with the sizes exchanged (K = D, N = DM), as in dpe_oproj. Glue between o_rows and gemm_top: xpose
//   turns the 8 value words of a row into 8 plane words, and a gate gives one row in each pass (8 plane words, then 2
//   idle cycles), as o_planes does in the DPE-based head.
module hybrid_attention_o #(                      // one parameter on each line: the top generator reads this header
    parameter NSEQ = 128,                         // tokens n
    parameter DM = 128,                           // d_model
    parameter D = 64,                             // head width d
    parameter BKV = 16,                           // keys in one block
    parameter R = 128,                            // the crossbar size
    parameter C = 64,
    parameter OW = 21,                            // bits of one partial sum (o_part)
    parameter FS = 7,                             // the final scale shift
    parameter CH = 4,                             // DSPs in one chain of a DIMM
    // Derived parameters: do not set them.
    parameter I = (R < C) ? R : C,                // values in one window
    parameter S = (NSEQ < I) ? NSEQ : I,          // query rows in one softmax run
    parameter Q = I / 8,                          // values in one word of the core
    parameter TO = D * Q / BKV,                   // values in one O word
    parameter V = (DM + R - 1) / R,               // row tiles of one Q, K or V projection
    parameter ROWS_X = (V > 1) ? R : DM,          // rows that a Q, K or V projection uses
    parameter XW = V * ROWS_X,                    // bits in one token plane word
    parameter HO = (DM + C - 1) / C,              // column tiles of the output projection
    parameter COLS_O = (HO > 1) ? C : DM,         // columns that one of these tiles uses
    parameter YW = HO * COLS_O                    // bits in one Y plane word
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              start,
    output wire              busy,
    output reg               done,                // one cycle after the last Y plane word
    input  wire              x_v,                 // the token planes, as hybrid_attention takes them
    input  wire [XW-1:0]     x_d,
    output wire              x_rdy,
    output wire              y_v,                 // the Y rows: NSEQ rows of 8 plane words, as dpe_oproj gives them
    output wire [YW-1:0]     y_d
);
    localparam T  = S * BKV / Q;                  // O words in one softmax run
    localparam NW = NSEQ * 8;                     // Y plane words in one pass
    localparam LW = $clog2(NW);

    // Guard: the derived parameters keep their values, and one O word is a whole number of rows of D values.
    generate
        if (I != ((R < C) ? R : C) || S != ((NSEQ < I) ? NSEQ : I) || Q != I / 8 || TO != D * Q / BKV
            || V != (DM + R - 1) / R || ROWS_X != ((V > 1) ? R : DM) || XW != V * ROWS_X
            || HO != (DM + C - 1) / C || COLS_O != ((HO > 1) ? C : DM) || YW != HO * COLS_O
            || D % 8 != 0 || (TO * 8) % D != 0)
        begin : g_bad_param
            hybrid_attention_o_parameters_outside_domain u_bad ();
        end
    endgenerate

    // The head.
    wire            o_v;
    wire [TO*8-1:0] o_d;
    hybrid_attention #(.NSEQ(NSEQ), .DM(DM), .D(D), .BKV(BKV), .R(R), .C(C), .OW(OW), .FS(FS), .CH(CH)) u_head (
        .clk(clk), .reset(reset), .start(start), .busy(), .done(),
        .x_v(x_v), .x_d(x_d), .x_rdy(x_rdy), .o_v(o_v), .o_d(o_d));

    // The buffer of the DSP-only head: o_rows gives each O row as words of D bits.
    wire         r_v, r_rdy;
    wire [D-1:0] r_d;
    o_rows #(.IW(TO*8), .XW(D), .DEPTH(2*T)) u_or (
        .clk(clk), .reset(reset), .o_v(o_v), .o_d(o_d), .x_v(r_v), .x_d(r_d), .x_rdy(r_rdy));

    // Glue: xpose turns the 8 value words of a row into 8 plane words. The gate stops a burst after planes 6 and 7 are
    // out. Thus gemm_top gets one row in each pass: 8 plane words, then 2 idle cycles.
    wire         a_v;
    wire [D-1:0] a_d;
    reg  [2:0]   pn;                              // planes of the burst that are out
    wire         go = !(a_v && pn[2] && pn[1]);
    always @(posedge clk) begin
        if (reset) pn <= 3'd0;
        else if (a_v) pn <= pn + 3'd1;
    end
    xpose #(.E(D), .P2B(0)) u_xo (.clk(clk), .reset(reset), .in_v(r_v), .in_d(r_d), .in_rdy(r_rdy),
                                  .out_go(go), .out_pend(), .out_v(a_v), .out_d(a_d));

    // The output projection of dpe_oproj.
    gemm_top #(.K(D), .N(DM), .R(R), .C(C), .P(8), .ROWS_USED(D), .COLS_USED(COLS_O)) u_go (
        .clk(clk), .reset(reset), .act_in(a_d), .act_en(a_v),
`ifdef SIM
        .weight_in(8'd0), .weight_en(1'b0),       // the weight port of the simulation twin: the testbench loads the weights
`endif
        .MSB_SA_Ready(), .data_out(y_d), .dpe_done(), .reg_full(), .out_valid(y_v));

    // done comes one cycle after the last Y plane word. busy is high from the cycle after start to done.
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
