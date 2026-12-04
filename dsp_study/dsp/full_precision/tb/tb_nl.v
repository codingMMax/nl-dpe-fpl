// dsp/full_precision/tb/tb_nl.v: the bench of nl_clb of the full-precision folder, after tb/tb_nl.v. It feeds NWD
// words of Q values of UB bits (in.hex), with gaps in in_v from an LFSR when GAPS = 1, and writes each output word
// with its cycle to out.txt, and the cycle of the first word taken ("in"). With RESET_AT > 0 it gives a reset after
// that many words, writes a "reset" line and goes on with the next word.
`timescale 1ns/1ps
module tb_nl;
    parameter E = 64, Q = 8, MODE = 2, UB = 17, PB = 17, NWD = 8, GAPS = 0, RESET_AT = 0;
    reg clk = 0, reset = 1, in_v = 0;
    reg  [Q*UB-1:0] in_d = 0;
    wire in_rdy, out_v;
    wire [Q*PB-1:0] out_d;
    nl_clb #(.E(E), .Q(Q), .MODE(MODE), .UB(UB)) dut (
        .clk(clk), .reset(reset), .in_v(in_v), .in_d(in_d), .in_rdy(in_rdy), .out_v(out_v), .out_d(out_d));
    always #5 clk = ~clk;

    reg [Q*UB-1:0] words [0:NWD-1];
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
        while ((wi < NWD || drain < 64) && cyc < 4000000) begin
            @(negedge clk);
            lfsr = {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
            if (RESET_AT > 0 && !done_reset && taken >= RESET_AT) begin
                done_reset = 1; reset = 1; in_v = 0;
                $fdisplay(fd, "reset %0d %0d", cyc, wi);
                @(negedge clk); @(negedge clk);
                reset = 0; first = 1;
            end
            in_v = (wi < NWD) && (GAPS == 0 || (lfsr[0] | lfsr[1]));
            in_d = words[(wi < NWD) ? wi : NWD-1];
            if (wi >= NWD) drain = drain + 1;
        end
        $fdisplay(fd, "cycles %0d", cyc);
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
