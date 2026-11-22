// tb_xpose.v: side study, common. Feeds NW windows (8 words each, from in.hex) into xpose, with gaps in the input
// valid and in out_go from an LFSR when GAPS = 1, logs every output word to out.txt; with RESET_AT > 0, pulses reset
// after that many words were taken, writes a "reset" line and goes on from the next window boundary.
`timescale 1ns/1ps
module tb_xpose;
    parameter E = 64, P2B = 1, NW = 12, GAPS = 0, RESET_AT = 0;
    reg clk = 0, reset = 1, in_v = 0, out_go = 1;
    reg  [E-1:0] in_d = 0;
    wire in_rdy, out_v;
    wire [E-1:0] out_d;
    xpose #(.E(E), .P2B(P2B)) dut (.clk(clk), .reset(reset), .in_v(in_v), .in_d(in_d), .in_rdy(in_rdy),
                                   .out_go(out_go), .out_pend(), .out_v(out_v), .out_d(out_d));
    always #5 clk = ~clk;

    reg [E-1:0] words [0:8*NW-1];
    integer wi = 0, taken = 0, cyc = 0, fd, drain = 0;
    reg [15:0] lfsr = 16'hACE1;
    reg done_reset = 0, in_reset = 0;
    reg [1023:0] dir;
    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        $readmemh({dir, "/in.hex"}, words);
        fd = $fopen({dir, "/out.txt"}, "w");
        repeat (3) @(negedge clk);
        reset = 0;
        while ((wi < 8*NW || drain < 40) && cyc < 200000) begin
            @(negedge clk);
            cyc = cyc + 1;
            lfsr = {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
            if (RESET_AT > 0 && !done_reset && taken >= RESET_AT) begin
                done_reset = 1; in_reset = 1; reset = 1; in_v = 0;
                wi = ((wi + 7) / 8) * 8;                      // go on from the next window boundary
                $fdisplay(fd, "reset");
                @(negedge clk); @(negedge clk);
                reset = 0; in_reset = 0;
            end
            in_v   = (wi < 8*NW) && (GAPS == 0 || (lfsr[0] | lfsr[1]));
            out_go = (GAPS == 0) || (lfsr[3] | lfsr[4] | lfsr[5]);
            in_d   = words[(wi < 8*NW) ? wi : 8*NW-1];
            if (wi >= 8*NW) drain = drain + 1;
        end
        $fdisplay(fd, "cycles %0d", cyc);
        $fclose(fd);
        $finish;
    end
    always @(posedge clk) begin
        if (in_v && in_rdy && !reset) begin wi <= wi + 1; taken <= taken + 1; end
        if (out_v && !reset) $fdisplay(fd, "%h", out_d);
    end
endmodule
