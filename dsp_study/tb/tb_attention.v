// tb/tb_attention.v — the testbench of the Hybrid head and the DSP-only head.
// Select the head with a macro: -DHEAD_HYBRID (hybrid_attention, with -DSIM) or -DHEAD_DSP (dsp_attention).
// It loads the weights, gives one start pulse, sends the NSEQ token rows from x.hex, and writes each event to o.out.
// Tokens: the Hybrid head takes 8 plane words for each row, in a burst that starts in a cycle with x_rdy (as att_head).
//   The DSP-only head takes 8 value words for each row, each word when x_rdy is high.
// Weights: the testbench loads the Hybrid crossbars through the hierarchy after each reset. It puts w.hex in the
//   weight BRAMs of the DSP-only head one time, at time zero: a reset must not change them. The w_we port stays at 0.
// Options (plusargs): +dir, +start_at, +rows_at, +xgaps, +pause_at, +pause, +xhold, +start_again,
//   +reset_after, +reset_len.
// Events in o.out, each with its cycle: r reset release, s start, b busy change, t and x first and last token word,
//   p projections start, g GEMM done, f and l first and last row word into the core, m softmax run start,
//   w one word of O, d done, k the counts at a reset.
// Monitors at the end of o.out: under, over, max, slack and param for the FIFOs of the core; rows, lost, tok,
//   err and drops. tok counts a Hybrid burst that starts without x_rdy as an extra token word. A stall of 20,000
//   cycles or the timeout stops the simulation with an error.
// tb/check_attention.py reads o.out and compares each word of O with the reference.
`timescale 1ns/1ps
module tb_attention;
    parameter NSEQ = 128, DM = 128, D = 64, BKV = 16, R = 128, C = 64, OW = 21, FS = 7, CH = 4;
    localparam I = (R < C) ? R : C, Q = I / 8, TO = D * Q / BKV, NTQ = D / Q;
    localparam NXW = NSEQ * 8;                      // token words in a pass
    localparam NRW = NSEQ * NTQ;                    // row words into each of the core's three ports
`ifdef HEAD_HYBRID
    localparam V = (DM + R - 1) / R, ROWS_X = (V > 1) ? R : DM, XW = V * ROWS_X;
    localparam NWW = 1;                             // no weight file of this format
`else
    localparam XW = DM;
    localparam NWW = 3 * D * 8;                     // weight words of w.hex: Wq, Wk, Wv, D columns of 8 words each
`endif
    reg clk = 0, reset = 1, start = 0, x_v = 0;
    reg  [XW-1:0]   x_d = 0;
    wire busy, done, x_rdy, o_v;
    wire [TO*8-1:0] o_d;
    always #5 clk = ~clk;

    integer nerr, nerr_pre, ndrop;                  // the crossbars' flags (now; before a reset cleared them) and the
                                                    // dropped planes (hybrid)
`ifdef HEAD_HYBRID
    hybrid_attention #(.NSEQ(NSEQ), .DM(DM), .D(D), .BKV(BKV), .R(R), .C(C), .OW(OW), .FS(FS), .CH(CH)) dut (
        .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done),
        .x_v(x_v), .x_d(x_d), .x_rdy(x_rdy), .o_v(o_v), .o_d(o_d));

    // the projections' tiles: preloaded at every release of reset, never strobed
    reg [7:0] wq_mem [0:V*R*C-1];
    reg [7:0] wk_mem [0:V*R*C-1];
    reg [7:0] wv_mem [0:V*R*C-1];
    wire [3*V-1:0] tile_err;
    genvar gv;
    generate
        for (gv = 0; gv < V; gv = gv + 1) begin : pw
            integer wk;
            always @(negedge reset) begin
                for (wk = 0; wk < R * C; wk = wk + 1) begin
                    dut.u_gq.gen_v[gv].gen_h[0].u_dpe.weights[wk] = wq_mem[gv*R*C + wk];
                    dut.u_gk.gen_v[gv].gen_h[0].u_dpe.weights[wk] = wk_mem[gv*R*C + wk];
                    dut.u_gv.gen_v[gv].gen_h[0].u_dpe.weights[wk] = wv_mem[gv*R*C + wk];
                end
                dut.u_gq.gen_v[gv].gen_h[0].u_dpe.mode_q = 2'b00;                // REGULAR
                dut.u_gk.gen_v[gv].gen_h[0].u_dpe.mode_q = 2'b00;
                dut.u_gv.gen_v[gv].gen_h[0].u_dpe.mode_q = 2'b00;
            end
            assign tile_err[3*gv + 0] = dut.u_gq.gen_v[gv].gen_h[0].u_dpe.err;
            assign tile_err[3*gv + 1] = dut.u_gk.gen_v[gv].gen_h[0].u_dpe.err;
            assign tile_err[3*gv + 2] = dut.u_gv.gen_v[gv].gen_h[0].u_dpe.err;
        end
    endgenerate
    integer ek;
    task count_err;
        begin
            nerr = 0;
            for (ek = 0; ek < 3 * V; ek = ek + 1) nerr = nerr + tile_err[ek];
        end
    endtask
    // a plane that a projection gives while its xpose cannot take it is lost
    wire [1:0] drop_now = (dut.gq_v && !dut.u_xq.in_rdy) + (dut.gk_v && !dut.u_xk.in_rdy)
                        + (dut.gv_v && !dut.u_xv.in_rdy);
    wire p_start_w = 1'b0, gemm_done_w = 1'b0;
    // a plane is taken in each cycle of a burst; a burst that starts without x_rdy breaks the protocol of att_head
    wire x_take = x_v && !reset;
    wire x_viol = x_v && !reset && (dut.wc == 0) && !x_rdy;
`elsif HEAD_DSP
    dsp_attention #(.NSEQ(NSEQ), .DM(DM), .D(D), .BKV(BKV), .R(R), .C(C), .OW(OW), .FS(FS), .CH(CH)) dut (
        .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done),
        .x_v(x_v), .x_d(x_d), .x_rdy(x_rdy), .w_we({(3*DM/4){1'b0}}), .w_a({$clog2(D){1'b1}}), .w_d(32'hdeadbeef),
        .o_v(o_v), .o_d(o_d));
    // The weights are in the BRAMs before the run: bank g holds bytes 4g to 4g+3 of each column. The testbench puts
    // them there one time. It does not load them again after a reset.
    reg [DM*8-1:0] w_col [0:3*D-1];                 // column n of matrix m (0 Wq, 1 Wk, 2 Wv) at m D + n: DM bytes
    reg            w_set = 0;                       // 1: w_col has the columns
    genvar gb;
    generate
        for (gb = 0; gb < DM / 4; gb = gb + 1) begin : pw
            integer n;
            initial begin
                wait (w_set);
                for (n = 0; n < D; n = n + 1) begin
                    dut.u_pq.u_gemm.mem[gb].b_mem[n] = w_col[n][gb*32 +: 32];
                    dut.u_pk.u_gemm.mem[gb].b_mem[n] = w_col[D + n][gb*32 +: 32];
                    dut.u_pv.u_gemm.mem[gb].b_mem[n] = w_col[2*D + n][gb*32 +: 32];
                end
            end
        end
    endgenerate
    task count_err;
        begin nerr = 0; end
    endtask
    wire [1:0] drop_now = 2'd0;
    wire p_start_w = dut.p_start, gemm_done_w = dut.u_pq.gemm_done;
    wire x_take = x_v && x_rdy && !reset;
    wire x_viol = 1'b0;
`else
    tb_attention_needs_HEAD_HYBRID_or_HEAD_DSP u_bad ();
`endif

    reg [XW-1:0] x_hex  [0:NXW-1];
    reg [DM-1:0] w_hex  [0:NWW-1];
    integer start_at, rows_at, xgaps, pause_at, pause, xhold, start_again, reset_after, reset_len;
    integer fd, cyc, dones, starts, kill, quiet, s_at, d_at, runs;
    integer xi, x_extra, wi, wj, py, nq, nk, nv, lost, s_seen, f_seen, l_seen, paused;
    integer un_sf, un_pf, un_of, ov_sf, ov_pf, ov_of, mx_sf, mx_pf, mx_of, sl_sf, sl_of;
    integer sf_t [0:(1<<20)-1];                     // the cycle each score word and each o_part word was pushed in
    integer of_t [0:(1<<20)-1];
    integer sf_wi, sf_ri, of_wi, of_ri;
    reg [15:0] lfsr;
    reg busy_q = 0;
    reg [1023:0] dir;
    wire q_take = dut.u_core.q_v && dut.u_core.q_rdy;
    wire k_take = dut.u_core.k_v && dut.u_core.k_rdy;
    wire v_take = dut.u_core.v_v && dut.u_core.v_rdy;
    wire r_lost = (dut.u_core.q_v && !dut.u_core.q_rdy) || (dut.u_core.k_v && !dut.u_core.k_rdy)
               || (dut.u_core.v_v && !dut.u_core.v_rdy);

    // the event log and the monitors, sampled at the posedge: the DUT's registered outputs show the cycle that ends
    // there
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (start) begin
            $fdisplay(fd, "s %0d", cyc);
            starts <= starts + 1;
            if (!s_seen) begin s_at = cyc; s_seen = 1; end
        end
        if (busy !== busy_q) $fdisplay(fd, "b %0d %b", cyc, busy);
        busy_q <= busy;
        if (x_take) begin
            if (xi == 0) $fdisplay(fd, "t %0d", cyc);
            if (xi == NXW - 1) $fdisplay(fd, "x %0d", cyc);
            if (xi >= NXW) x_extra = x_extra + 1;
            xi = xi + 1;
        end
        if (x_viol) x_extra = x_extra + 1;
        if (p_start_w && !reset) $fdisplay(fd, "p %0d", cyc);
        if (gemm_done_w && !reset) $fdisplay(fd, "g %0d", cyc);
        if (dut.u_core.sm_start) begin
            $fdisplay(fd, "m %0d", cyc);
            $display("softmax run %0d starts %0d cycles after start", runs, cyc - s_at);
            runs = runs + 1;
        end
        if (o_v) $fdisplay(fd, "w %0d %h", cyc, o_d);
        if (done) begin $fdisplay(fd, "d %0d", cyc); dones <= dones + 1; d_at = cyc; end
        if (!reset) begin
            // the rows into the core
            if (dut.yq_v) py = py + 1;
            if (q_take) nq = nq + 1;
            if (k_take) nk = nk + 1;
            if (v_take) nv = nv + 1;
            if (r_lost) lost = lost + 1;
            if (!f_seen && (q_take || k_take || v_take)) begin $fdisplay(fd, "f %0d", cyc); f_seen = 1; end
            if (!l_seen && nq >= NRW && nk >= NRW && nv >= NRW) begin $fdisplay(fd, "l %0d", cyc); l_seen = 1; end
            ndrop = ndrop + drop_now;
            // the core's FIFOs (tb_attn_core.v's monitors)
            if (dut.u_core.sc_v) begin sf_t[sf_wi] = cyc; sf_wi = sf_wi + 1; end
            if (dut.u_core.op_v) begin of_t[of_wi] = cyc; of_wi = of_wi + 1; end
            if (dut.u_core.s_rd) begin
                if (dut.u_core.sf_empty) un_sf <= un_sf + 1;
                else begin                          // a word pushed in cycle c can be taken from cycle c + 2
                    if (cyc - sf_t[sf_ri] - 2 < sl_sf) sl_sf <= cyc - sf_t[sf_ri] - 2;
                    sf_ri = sf_ri + 1;
                end
            end
            if (dut.u_core.op_rd) begin
                if (dut.u_core.of_empty) un_of <= un_of + 1;
                else begin
                    if (cyc - of_t[of_ri] - 2 < sl_of) sl_of <= cyc - of_t[of_ri] - 2;
                    of_ri = of_ri + 1;
                end
            end
            if (dut.u_core.pf_pop && dut.u_core.pf_empty) un_pf <= un_pf + 1;
            if (dut.u_core.sc_v && dut.u_core.sf_full) ov_sf <= ov_sf + 1;
            if (dut.u_core.p_v && dut.u_core.pf_full) ov_pf <= ov_pf + 1;
            if (dut.u_core.op_v && dut.u_core.of_full) ov_of <= ov_of + 1;
            if (dut.u_core.sf_cnt > mx_sf) mx_sf <= dut.u_core.sf_cnt;
            if (dut.u_core.pf_cnt > mx_pf) mx_pf <= dut.u_core.pf_cnt;
            if (dut.u_core.of_cnt > mx_of) mx_of <= dut.u_core.of_cnt;
        end
        if (cyc > 4000000) begin summary; $fdisplay(fd, "stall %0d", cyc); $fclose(fd); $fatal(1, "timeout"); end
        // a stall watchdog: 20,000 cycles without a token or row word, a FIFO strobe or an O word means a
        // wedged DUT (the DSP head's GEMMs are silent for about NSEQ * D / Q cycles)
        if (x_take || q_take || o_v || dut.u_core.s_rd || dut.u_core.p_v || dut.u_core.op_rd || start
            || reset) quiet <= 0;
        else begin
            quiet <= quiet + 1;
            if (quiet > 20000) begin summary; $fdisplay(fd, "stall %0d", cyc); $fclose(fd); $fatal(1, "stall"); end
        end
    end

    task summary;                       // the monitors' lines
        begin
            count_err;                  // the flags now, plus those a reset cleared
            $fdisplay(fd, "under %0d %0d %0d", un_sf, un_pf, un_of);
            $fdisplay(fd, "over %0d %0d %0d", ov_sf, ov_pf, ov_of);
            $fdisplay(fd, "max %0d %0d %0d", mx_sf, mx_pf, mx_of);
            $fdisplay(fd, "slack %0d %0d", sl_sf, sl_of);
            $fdisplay(fd, "rows %0d %0d %0d", nq, nk, nv);
            $fdisplay(fd, "lost %0d", lost);
            $fdisplay(fd, "tok %0d %0d", xi, x_extra);
            $fdisplay(fd, "err %0d", nerr + nerr_pre);
            $fdisplay(fd, "drops %0d", ndrop);
            $fdisplay(fd, "param %0d %0d %0d %0d", dut.u_core.SF_DEPTH, dut.u_core.PF_DEPTH, dut.u_core.OF_DEPTH,
                      dut.u_core.LEAD);
        end
    endtask

    task lfsr_step;
        begin lfsr = {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]}; end
    endtask

`ifdef HEAD_HYBRID
    // the token planes: a burst of 8 plane words starts at a negedge with x_rdy high, and the next 7 words follow with
    // no gap (att_head's protocol). Idle cycles (+xgaps) and the pause (+pause_at, +pause) come between bursts only.
    task tokens;
        integer xs, b, idle;
        begin
            xs = 0; idle = 0;
            while (xs < NXW && !kill) begin
                @(negedge clk);
                x_v = 0;
                if (!kill) begin
                    if (idle > 0) idle = idle - 1;
                    else if (pause > 0 && xs >= pause_at && !paused) begin idle = pause - 1; paused = 1; end
                    else begin
                        lfsr_step;
                        if (!(xgaps && lfsr[0] && lfsr[1]) && x_rdy) begin
                            for (b = 0; b < 8 && !kill; b = b + 1) begin
                                if (b > 0) @(negedge clk);
                                if (!kill) begin x_v = 1; x_d = x_hex[xs]; xs = xs + 1; end
                            end
                        end
                    end
                end
            end
            @(negedge clk);
            x_v = 0;
        end
    endtask
`else
    // the token rows: word xi (it moves in the logger, on a take) presented at the negedge and held until taken
    task tokens;
        integer shown, idle;
        begin
            shown = -1; idle = 0;
            while (xi < NXW && !kill) begin
                @(negedge clk);
                if (xi < NXW && !kill) begin
                    if (x_v && shown == xi) begin end           // presented, not taken yet: the producer holds its word
                    else if (idle > 0) begin x_v = 0; idle = idle - 1; end
                    else begin
                        lfsr_step;
                        if (pause > 0 && xi == pause_at && !paused) begin x_v = 0; idle = pause - 1; paused = 1; end
                        else if (xgaps && lfsr[0] && lfsr[1]) x_v = 0;
                        else begin x_v = 1; x_d = x_hex[xi]; shown = xi; end
                    end
                end
            end
            // past the pass: a poison word the head must refuse (+xhold), or nothing
            if (xhold && !kill) begin x_v = 1; x_d = {XW{1'b1}}; end
            else x_v = 0;
        end
    endtask
`endif

    task stimulus;                      // start and the tokens, each at its own cycle
        begin
            fork
                begin
                    repeat (start_at) @(negedge clk);
                    if (!kill) begin start = 1; @(negedge clk); start = 0; end
                    if (start_again > 0) begin
                        repeat (start_again - 1) @(negedge clk);
                        if (!kill) begin start = 1; @(negedge clk); start = 0; end
                    end
                end
                begin repeat (rows_at - 1) @(negedge clk); tokens; end
            join
        end
    endtask

    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        if (!$value$plusargs("start_at=%d", start_at)) start_at = 0;
        if (!$value$plusargs("rows_at=%d", rows_at)) rows_at = 1;
        if (!$value$plusargs("xgaps=%d", xgaps)) xgaps = 0;
        if (!$value$plusargs("pause_at=%d", pause_at)) pause_at = 0;
        if (!$value$plusargs("pause=%d", pause)) pause = 0;
        if (!$value$plusargs("xhold=%d", xhold)) xhold = 0;
        if (!$value$plusargs("start_again=%d", start_again)) start_again = 0;
        if (!$value$plusargs("reset_after=%d", reset_after)) reset_after = 0;
        if (!$value$plusargs("reset_len=%d", reset_len)) reset_len = 2;
        if (rows_at < 1 || reset_len < 1) $fatal(1, "rows_at < 1 or reset_len < 1");
        $readmemh({dir, "/x.hex"}, x_hex);
`ifdef HEAD_HYBRID
        $readmemh({dir, "/wq.hex"}, wq_mem);
        $readmemh({dir, "/wk.hex"}, wk_mem);
        $readmemh({dir, "/wv.hex"}, wv_mem);
`else
        $readmemh({dir, "/w.hex"}, w_hex);
        for (wi = 0; wi < 3 * D; wi = wi + 1)
            for (wj = 0; wj < 8; wj = wj + 1) w_col[wi][wj*DM +: DM] = w_hex[8*wi + wj];
        w_set = 1;                                  // the weights go into the BRAMs here, at time zero
`endif
        fd = $fopen({dir, "/o.out"}, "w");
        cyc = 0; dones = 0; starts = 0; kill = 0; quiet = 0; s_at = 0; d_at = 0; runs = 0; lfsr = 16'hACE1;
        xi = 0; x_extra = 0; py = 0; nq = 0; nk = 0; nv = 0; lost = 0; s_seen = 0; f_seen = 0; l_seen = 0;
        paused = 0;
        nerr = 0; nerr_pre = 0; ndrop = 0;
        un_sf = 0; un_pf = 0; un_of = 0; ov_sf = 0; ov_pf = 0; ov_of = 0; mx_sf = 0; mx_pf = 0; mx_of = 0;
        sl_sf = 1 << 30; sl_of = 1 << 30; sf_wi = 0; sf_ri = 0; of_wi = 0; of_ri = 0;
        repeat (3) @(negedge clk);
        reset = 0;                                  // the crossbars' preload runs here (hybrid)
        $fdisplay(fd, "r %0d", cyc);
        if (reset_after > 0) begin
            fork
                stimulus;
                begin                               // the reset itself, so that it lands reset_after cycles after start
                    wait (starts >= 1);             // whatever the stimulus threads are doing (they stop on kill)
                    repeat (reset_after) @(negedge clk);
                    count_err; nerr_pre = nerr_pre + nerr;
                    kill = 1; reset = 1; x_v = 0; start = 0;
                    $fdisplay(fd, "k %0d %0d %0d %0d", cyc, xi, py, nq);
                    $display("reset %0d cycles after start", cyc - s_at);
                    repeat (reset_len) @(negedge clk);
                end
            join
            x_v = 0; start = 0;
            $readmemh({dir, "/x2.hex"}, x_hex);     // the rerun's own tokens: nothing of the first run may show
            reset = 0; kill = 0; dones = 0; runs = 0;   // the weights: preloaded again (hybrid), not loaded again (DSP)
            xi = 0; py = 0; nq = 0; nk = 0; nv = 0; s_seen = 0; f_seen = 0; l_seen = 0; paused = 0;
            mx_sf = 0; mx_pf = 0; mx_of = 0; sl_sf = 1 << 30; sl_of = 1 << 30;
            sf_wi = 0; sf_ri = 0; of_wi = 0; of_ri = 0;
            // busy as the reset left it belongs to the run it cut short (the logger would see it one posedge late)
            if (busy !== busy_q) begin $fdisplay(fd, "b %0d %b", cyc, busy); busy_q = busy; end
            $fdisplay(fd, "r %0d", cyc);
        end
        stimulus;
        wait (dones >= 1);
        repeat (40) @(negedge clk);     // any stale word after done would be logged and counted
        $display("start -> done %0d cycles", d_at - s_at);
        summary;
        $fclose(fd);
        $finish;
    end
endmodule
