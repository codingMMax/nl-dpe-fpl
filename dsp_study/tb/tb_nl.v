// tb_nl.v: side study, common. Feeds NW windows of E values (E/Q words of Q bytes each, from in.hex) into the EXP/LOG
// unit `UNIT (nl_acam or nl_clb: a macro of the compile, -DUNIT=...), honoring in_rdy, with gaps in in_v from an LFSR
// when GAPS = 1; logs every output word with the cycle it was sampled to out.txt, and the cycle the first word was
// taken ("in"). With RESET_AT > 0, pulses reset after that many words were taken, writes a "reset" line and goes on
// from the next window boundary. With XBAR defined (nl_acam): the crossbar's identity weights and the mode are
// preloaded hierarchically after every reset (reset clears mode_q), as tb_dsp_softmax.v does, and its sticky error
// flag is reported ("err").
`timescale 1ns/1ps
module tb_nl;
    parameter E = 64, Q = 8, MODE = 2, R = 128, C = 64, NW = 1, GAPS = 0, RESET_AT = 0;
    localparam WPW = E / Q;                     // words per window
    localparam NWD = NW * WPW;                  // words in all
    reg clk = 0, reset = 1, in_v = 0;
    reg  [Q*8-1:0] in_d = 0;
    wire in_rdy, out_v;
    wire [Q*8-1:0] out_d;
`ifdef XBAR
    `UNIT #(.E(E), .Q(Q), .MODE(MODE), .R(R), .C(C)) dut (
`else
    `UNIT #(.E(E), .Q(Q), .MODE(MODE)) dut (
`endif
        .clk(clk), .reset(reset), .in_v(in_v), .in_d(in_d), .in_rdy(in_rdy), .out_v(out_v), .out_d(out_d));
    always #5 clk = ~clk;

`ifdef XBAR
    integer k;
    always @(negedge reset) begin
        for (k = 0; k < R * C; k = k + 1) dut.x.u_dpe.weights[k] = ((k / C) == (k % C)) ? 8'sd1 : 8'sd0;
        dut.x.u_dpe.mode_q = MODE;
    end
    wire xerr = dut.x.u_dpe.err;
`else
    wire xerr = 1'b0;
`endif

    reg [Q*8-1:0] words [0:NWD-1];
    integer wi = 0, taken = 0, cyc = 0, drain = 0, fd;
    reg [15:0] lfsr = 16'hACE1;
    reg done_reset = 0, first = 1;
    reg [1023:0] dir;
    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        $readmemh({dir, "/in.hex"}, words);
        fd = $fopen({dir, "/out.txt"}, "w");
        repeat (3) @(negedge clk);
        reset = 0;
        while ((wi < NWD || drain < 64) && cyc < 400000) begin
            @(negedge clk);
            lfsr = {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
            if (RESET_AT > 0 && !done_reset && taken >= RESET_AT) begin
                done_reset = 1; reset = 1; in_v = 0;
                wi = ((wi + WPW - 1) / WPW) * WPW;          // go on from the next window boundary
                $fdisplay(fd, "reset %0d", cyc);
                @(negedge clk); @(negedge clk);
                reset = 0; first = 1;
            end
            in_v = (wi < NWD) && (GAPS == 0 || (lfsr[0] | lfsr[1]));
            in_d = words[(wi < NWD) ? wi : NWD-1];           // held while in_rdy is low: wi moves only on a take
            if (wi >= NWD) drain = drain + 1;
        end
        $fdisplay(fd, "cycles %0d", cyc);
        $fdisplay(fd, "err %0d", xerr);
        $fclose(fd);
        $finish;
    end
    always @(posedge clk) begin
        cyc = cyc + 1;
        if (in_v && in_rdy && !reset) begin
            if (first) begin $fdisplay(fd, "in %0d", cyc); first = 0; end
            wi = wi + 1;
            taken = taken + 1;
        end
        if (out_v && !reset) $fdisplay(fd, "%h %0d", out_d, cyc);
    end
endmodule
