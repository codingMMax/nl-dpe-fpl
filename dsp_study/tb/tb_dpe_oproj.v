// tb/tb_dpe_oproj.v — the testbench of dpe_oproj, the output projection of the DPE-based head.
// It sends the plane words of the head from o.hex: 8 words for each wave, then GAP idle cycles. With GAP = 9 a wave
//   starts each 17 cycles, as in the head.
// It loads the crossbars of the GEMM through the hierarchy after the reset (wo.hex), and writes each event to o.out.
// Compile with -DSIM, rtl/sim/gemm_top.v and rtl/sim/dpe_nldpe.v.
// Events in o.out, each with its cycle: i the first word of a wave, w one plane word of Y.
// Monitors at the end of o.out: ovf (writes to a full FIFO), omax (the most words in the FIFO), err (the error flags
//   of the crossbars).
// tb/check_dpe_oproj.py reads o.out and compares each word of Y with the reference.
`timescale 1ns/1ps
module tb_dpe_oproj;
    parameter DM = 128, D = 64, R = 128, C = 64, S = 64, N_OC = 8, NRUN = 2, GAP = 9;
    localparam I = (R < C) ? R : C, WW = N_OC * I;
    localparam HO = (DM + C - 1) / C, COLS_O = (HO > 1) ? C : DM, YW = HO * COLS_O;
    localparam POC = S * D / I, NWV = (POC + N_OC - 1) / N_OC;
    localparam NIW = NRUN * NWV * 8;                // input plane words
    localparam NYW = NRUN * S * 8;                  // Y plane words
    reg clk = 0, reset = 1, o_v = 0;
    reg  [WW-1:0] o_d = 0;
    wire y_v;
    wire [YW-1:0] y_d;
    always #5 clk = ~clk;

    dpe_oproj #(.DM(DM), .D(D), .R(R), .C(C), .P(8), .S(S), .N_OC(N_OC)) dut (
        .clk(clk), .reset(reset), .o_v(o_v), .o_d(o_d), .y_v(y_v), .y_d(y_d));

    integer fd, cyc, wi, k, g, yn, nerr, ovf, omax, quiet;
    reg [1023:0] dir;
    reg [WW-1:0] o_hex [0:NIW-1];
    reg [7:0]    wo_mem [0:HO*R*C-1];
    wire [HO-1:0] tile_err;
    genvar gh;
    generate
        for (gh = 0; gh < HO; gh = gh + 1) begin : ow
            integer wk;
            always @(negedge reset) begin
                for (wk = 0; wk < R * C; wk = wk + 1)
                    dut.u_gemm.gen_v[0].gen_h[gh].u_dpe.weights[wk] = wo_mem[gh*R*C + wk];
                dut.u_gemm.gen_v[0].gen_h[gh].u_dpe.mode_q = 2'b00;
            end
            assign tile_err[gh] = dut.u_gemm.gen_v[0].gen_h[gh].u_dpe.err;
        end
    endgenerate

    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (y_v) begin $fdisplay(fd, "w %0d %h", cyc, y_d); yn = yn + 1; quiet = 0; end
        else quiet = quiet + 1;
        if (dut.u_op.o_v && dut.u_op.full) ovf = ovf + 1;
        if (dut.u_op.cnt > omax) omax = dut.u_op.cnt;
    end

    task summary;
        begin
            nerr = 0;
            for (k = 0; k < HO; k = k + 1) nerr = nerr + tile_err[k];
            $fdisplay(fd, "ovf %0d", ovf); $fdisplay(fd, "omax %0d", omax); $fdisplay(fd, "err %0d", nerr);
            $fclose(fd);
        end
    endtask

    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        $readmemh({dir, "/o.hex"}, o_hex);
        $readmemh({dir, "/wo.hex"}, wo_mem);
        fd = $fopen({dir, "/o.out"}, "w");
        cyc = 0; yn = 0; nerr = 0; ovf = 0; omax = 0; quiet = 0;
        repeat (3) @(negedge clk);
        reset = 0;                                  // the testbench loads the crossbars here
        repeat (2) @(negedge clk);
        for (wi = 0; wi < NIW; wi = wi + 1) begin
            o_v = 1; o_d = o_hex[wi];
            if (wi % 8 == 0) $fdisplay(fd, "i %0d", cyc);
            @(negedge clk);
            if (wi % 8 == 7) begin o_v = 0; for (g = 0; g < GAP; g = g + 1) @(negedge clk); end
        end
        o_v = 0;
        while (yn < NYW && quiet < 2000) @(negedge clk);
        repeat (40) @(negedge clk);                 // a word after the last one is an error: the checker counts it
        summary;
        $finish;
    end
endmodule
