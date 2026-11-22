// tb/tb_attention_o.v — the testbench of the two heads with the output projection.
// Select the head with a macro: -DHEAD_HYBRID (hybrid_attention_o, with -DSIM) or -DHEAD_DSP (dsp_attention_o).
// It loads the weights, gives one start pulse, sends the NSEQ token rows from x.hex, and writes each event to o.out.
// Tokens: the Hybrid head takes 8 plane words for each row, in a burst that starts in a cycle with x_rdy (as att_head),
//   and gives Y as 8 plane words for each row. The DSP-only head takes and gives value words.
// Weights: the testbench loads the Hybrid crossbars through the hierarchy after the reset (wq.hex, wk.hex, wv.hex,
//   wo.hex). It puts w.hex and wo.hex in the weight BRAMs of the DSP-only head at time zero. The w_we and wo_we
//   ports stay at 0.
// Options (plusargs): +dir, the folder of the files.
// Events in o.out, each with its cycle: s start, w one word of Y, d done.
// Monitors at the end of o.out: ovf (writes to a full o_rows FIFO), omax (the most words in that FIFO),
//   err (the error flags of the crossbars).
// tb/check_attention_o.py reads o.out and compares each word of Y with the reference.
`timescale 1ns/1ps
module tb_attention_o;
    parameter NSEQ = 128, DM = 128, D = 64, BKV = 16, R = 128, C = 64, OW = 21, FS = 7, CH = 4;
    localparam I = (R < C) ? R : C, Q = I / 8, TO = D * Q / BKV;
    localparam NXW = NSEQ * 8;                      // token words in one pass
`ifdef HEAD_HYBRID
    localparam V = (DM + R - 1) / R, ROWS_X = (V > 1) ? R : DM, XW = V * ROWS_X;
    localparam HO = (DM + C - 1) / C, COLS_O = (HO > 1) ? C : DM, YW = HO * COLS_O;
`else
    localparam XW = DM;
    localparam NI = (DM % 3 == 0) ? DM / 3 : DM, PO = DM / NI, TNO = Q * NI / D, YW = PO * TNO * 8;
    localparam NWW = 3 * D * 8;                     // weight words of Wq, Wk and Wv
    localparam NOW = DM * 8;                        // weight words of the output projection
`endif
    reg clk = 0, reset = 1, start = 0, x_v = 0;
    reg  [XW-1:0] x_d = 0;
    wire busy, done, x_rdy, y_v;
    wire [YW-1:0] y_d;
    always #5 clk = ~clk;

    integer fd, cyc, xi, wi, k, nerr, ovf, omax, quiet;
    reg [1023:0] dir;
    reg [XW-1:0] x_hex [0:NXW-1];

`ifdef HEAD_HYBRID
    hybrid_attention_o #(.NSEQ(NSEQ), .DM(DM), .D(D), .BKV(BKV), .R(R), .C(C), .OW(OW), .FS(FS), .CH(CH)) dut (
        .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done),
        .x_v(x_v), .x_d(x_d), .x_rdy(x_rdy), .y_v(y_v), .y_d(y_d));

    // The crossbars of the three projections and of the output projection.
    reg [7:0] wq_mem [0:V*R*C-1];
    reg [7:0] wk_mem [0:V*R*C-1];
    reg [7:0] wv_mem [0:V*R*C-1];
    reg [7:0] wo_mem [0:HO*R*C-1];
    wire [3*V-1:0] tile_err;
    wire [HO-1:0]  otile_err;
    genvar gv, gh;
    generate
        for (gv = 0; gv < V; gv = gv + 1) begin : pw
            integer wk;
            always @(negedge reset) begin
                for (wk = 0; wk < R * C; wk = wk + 1) begin
                    dut.u_head.u_gq.gen_v[gv].gen_h[0].u_dpe.weights[wk] = wq_mem[gv*R*C + wk];
                    dut.u_head.u_gk.gen_v[gv].gen_h[0].u_dpe.weights[wk] = wk_mem[gv*R*C + wk];
                    dut.u_head.u_gv.gen_v[gv].gen_h[0].u_dpe.weights[wk] = wv_mem[gv*R*C + wk];
                end
                dut.u_head.u_gq.gen_v[gv].gen_h[0].u_dpe.mode_q = 2'b00;
                dut.u_head.u_gk.gen_v[gv].gen_h[0].u_dpe.mode_q = 2'b00;
                dut.u_head.u_gv.gen_v[gv].gen_h[0].u_dpe.mode_q = 2'b00;
            end
            assign tile_err[3*gv + 0] = dut.u_head.u_gq.gen_v[gv].gen_h[0].u_dpe.err;
            assign tile_err[3*gv + 1] = dut.u_head.u_gk.gen_v[gv].gen_h[0].u_dpe.err;
            assign tile_err[3*gv + 2] = dut.u_head.u_gv.gen_v[gv].gen_h[0].u_dpe.err;
        end
        for (gh = 0; gh < HO; gh = gh + 1) begin : ow
            integer wk;
            always @(negedge reset) begin
                for (wk = 0; wk < R * C; wk = wk + 1)
                    dut.u_go.gen_v[0].gen_h[gh].u_dpe.weights[wk] = wo_mem[gh*R*C + wk];
                dut.u_go.gen_v[0].gen_h[gh].u_dpe.mode_q = 2'b00;
            end
            assign otile_err[gh] = dut.u_go.gen_v[0].gen_h[gh].u_dpe.err;
        end
    endgenerate
    integer ek;
    task count_err;
        begin
            nerr = 0;
            for (ek = 0; ek < 3 * V; ek = ek + 1) nerr = nerr + tile_err[ek];
            for (ek = 0; ek < HO; ek = ek + 1) nerr = nerr + otile_err[ek];
        end
    endtask
`elsif HEAD_DSP
    reg [DM-1:0]   w_hex  [0:NWW-1];
    reg [D-1:0]    wo_hex [0:NOW-1];
    reg [DM*8-1:0] w_col  [0:3*D-1];                // column n of matrix m (0 Wq, 1 Wk, 2 Wv) at m D + n: DM bytes
    reg [D*8-1:0]  wo_col [0:DM-1];                 // column n of Wo: D bytes; instance p has columns p NI to p NI + NI - 1
    reg            w_set = 0;                       // 1: w_col and wo_col have the columns
    integer        wj;
    dsp_attention_o #(.NSEQ(NSEQ), .DM(DM), .D(D), .BKV(BKV), .R(R), .C(C), .OW(OW), .FS(FS), .CH(CH)) dut (
        .clk(clk), .reset(reset), .start(start), .busy(busy), .done(done),
        .x_v(x_v), .x_d(x_d), .x_rdy(x_rdy), .w_we({(3*DM/4){1'b0}}), .w_a({$clog2(D){1'b1}}), .w_d(32'hdeadbeef),
        .wo_we({(PO*D/4){1'b0}}), .wo_a({$clog2(NI){1'b1}}), .wo_d(32'hdeadbeef),
        .y_v(y_v), .y_d(y_d));
    // The weights are in the BRAMs before the run: bank g holds bytes 4g to 4g+3 of each column.
    genvar gb, gp;
    generate
        for (gb = 0; gb < DM / 4; gb = gb + 1) begin : pw
            integer n;
            initial begin
                wait (w_set);
                for (n = 0; n < D; n = n + 1) begin
                    dut.u_head.u_pq.u_gemm.mem[gb].b_mem[n] = w_col[n][gb*32 +: 32];
                    dut.u_head.u_pk.u_gemm.mem[gb].b_mem[n] = w_col[D + n][gb*32 +: 32];
                    dut.u_head.u_pv.u_gemm.mem[gb].b_mem[n] = w_col[2*D + n][gb*32 +: 32];
                end
            end
        end
        for (gp = 0; gp < PO; gp = gp + 1) begin : pwo
            for (gb = 0; gb < D / 4; gb = gb + 1) begin : bank
                integer n;
                initial begin
                    wait (w_set);
                    for (n = 0; n < NI; n = n + 1)
                        dut.po[gp].u_p.u_gemm.mem[gb].b_mem[n] = wo_col[gp*NI + n][gb*32 +: 32];
                end
            end
        end
    endgenerate
    task count_err;
        begin nerr = 0; end
    endtask
`else
    tb_attention_o_needs_HEAD_HYBRID_or_HEAD_DSP u_bad ();
`endif

    // The events and the monitors, at the posedge.
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (start) $fdisplay(fd, "s %0d", cyc);
        if (y_v) begin $fdisplay(fd, "w %0d %h", cyc, y_d); quiet = 0; end
        else quiet = quiet + 1;
        if (dut.u_or.o_v && dut.u_or.full) ovf = ovf + 1;
        if (dut.u_or.cnt > omax) omax = dut.u_or.cnt;
        if (done) $fdisplay(fd, "d %0d", cyc);
        if (cyc > 4000000 || quiet > 400000) begin
            $fdisplay(fd, "stall %0d", cyc);
            count_err;
            $fdisplay(fd, "ovf %0d", ovf); $fdisplay(fd, "omax %0d", omax); $fdisplay(fd, "err %0d", nerr);
            $fclose(fd);
            $fatal(1, "timeout or stall");
        end
    end

    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        $readmemh({dir, "/x.hex"}, x_hex);
`ifdef HEAD_HYBRID
        $readmemh({dir, "/wq.hex"}, wq_mem);
        $readmemh({dir, "/wk.hex"}, wk_mem);
        $readmemh({dir, "/wv.hex"}, wv_mem);
        $readmemh({dir, "/wo.hex"}, wo_mem);
`else
        $readmemh({dir, "/w.hex"}, w_hex);
        $readmemh({dir, "/wo.hex"}, wo_hex);
        for (wi = 0; wi < 3 * D; wi = wi + 1)
            for (wj = 0; wj < 8; wj = wj + 1) w_col[wi][wj*DM +: DM] = w_hex[8*wi + wj];
        for (wi = 0; wi < DM; wi = wi + 1)
            for (wj = 0; wj < 8; wj = wj + 1) wo_col[wi][wj*D +: D] = wo_hex[8*wi + wj];
        w_set = 1;                                  // the weights go into the BRAMs here, at time zero
`endif
        fd = $fopen({dir, "/o.out"}, "w");
        cyc = 0; nerr = 0; ovf = 0; omax = 0; quiet = 0;
        repeat (3) @(negedge clk);
        reset = 0;                                  // the testbench loads the crossbars here (Hybrid)
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        xi = 0;
`ifdef HEAD_HYBRID
        while (xi < NXW) begin                      // a burst of 8 plane words starts at a negedge with x_rdy high
            if (x_rdy) begin
                repeat (8) begin x_v = 1; x_d = x_hex[xi]; xi = xi + 1; @(negedge clk); end
                x_v = 0;
            end else @(negedge clk);
        end
`else
        while (xi < NXW) begin                      // a word stays until the head takes it
            x_v = 1; x_d = x_hex[xi];
            @(posedge clk);
            if (x_rdy) xi = xi + 1;
            @(negedge clk);
        end
`endif
        x_v = 0;
        while (!done) @(posedge clk);
        repeat (40) @(negedge clk);                 // a word after done is an error: the checker counts it
        count_err;
        $fdisplay(fd, "ovf %0d", ovf); $fdisplay(fd, "omax %0d", omax); $fdisplay(fd, "err %0d", nerr);
        $fclose(fd);
        $finish;
    end
endmodule
