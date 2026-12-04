// tb_fp_smoke.v: full-precision study. The bench of fp_smoke (run.py sim modes): it holds each input vector of in.hex
// for HOLD cycles and writes s and m to out.txt. A vector is {z, y, x, b3, b2, b1, b0, a3, a2, a1, a0}.
`timescale 1ns/1ps
module tb_fp_smoke;
    parameter NV = 64, HOLD = 8;
    localparam W = 4 * 18 + 4 * 19 + 27 + 27 + 36;
    reg clk = 0, reset = 1;
    reg  [W-1:0] vec [0:NV-1];
    reg  [W-1:0] v = 0;
    wire [36:0]  s;
    wire [63:0]  m;
    fp_smoke dut (.clk(clk), .reset(reset),
        .a0(v[0 +: 18]), .a1(v[18 +: 18]), .a2(v[36 +: 18]), .a3(v[54 +: 18]),
        .b0(v[72 +: 19]), .b1(v[91 +: 19]), .b2(v[110 +: 19]), .b3(v[129 +: 19]),
        .x(v[148 +: 27]), .y(v[175 +: 27]), .z(v[202 +: 36]), .s(s), .m(m));
    always #5 clk = ~clk;

    integer i, fd;
    reg [1023:0] dir;
    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        $readmemh({dir, "/in.hex"}, vec);
        fd = $fopen({dir, "/out.txt"}, "w");
        repeat (3) @(negedge clk);
        reset = 0;
        for (i = 0; i < NV; i = i + 1) begin
            v = vec[i];
            repeat (HOLD) @(negedge clk);
            $fdisplay(fd, "%h %h", s, m);
        end
        $fclose(fd);
        $finish;
    end
endmodule
