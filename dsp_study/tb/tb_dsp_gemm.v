// tb/tb_dsp_gemm.v — the testbench of dsp_gemm.
// It loads A (rows) from a.hex as value words (one K-bit word on each line, 8 for each row).
// It writes B (columns, b.hex, the same word format) through the b_we port, one bank word in each cycle. This is the
//   test of the write port. The head testbenches put the weights in the memories at time zero.
// After the load, the B port has a wrong word and a wrong address with each enable at 0. This must change nothing.
// It runs dsp_gemm one time, prints each word of C to c.out, and prints the cycles from start to done.
`timescale 1ns/1ps
module tb_dsp_gemm;
    parameter M = 64, K = 64, N = 16, TN = 8, CH = 4, SHIFT = 5;
    localparam G = K / 4, LN = $clog2(N);
    reg clk = 0, reset = 1, start = 0, a_v = 0;
    reg  [K-1:0]  a_d = 0;
    reg  [G-1:0]  b_we = 0;
    reg  [LN-1:0] b_wa = 0;
    reg  [31:0]   b_wd = 0;
    wire a_rdy, c_v, done;
    wire [TN*8-1:0] c_d;
    dsp_gemm #(.M(M), .K(K), .N(N), .TN(TN), .CH(CH), .SHIFT(SHIFT)) dut (.clk(clk), .reset(reset), .start(start),
        .a_v(a_v), .a_d(a_d), .a_rdy(a_rdy), .b_we(b_we), .b_wa(b_wa), .b_wd(b_wd), .c_v(c_v), .c_d(c_d), .done(done));
    always #5 clk = ~clk;

    reg [K-1:0]   a_hex [0:8*M-1];
    reg [K-1:0]   b_hex [0:8*N-1];
    reg [K*8-1:0] b_col;                // one column of B: K bytes
    integer i, j, g, cycles, fd;
    reg [1023:0] dir;
    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        $readmemh({dir, "/a.hex"}, a_hex);
        $readmemh({dir, "/b.hex"}, b_hex);
        fd = $fopen({dir, "/c.out"}, "w");
        repeat (3) @(negedge clk);
        reset = 0;
        for (i = 0; i < 8*M; i = i + 1) begin
            @(negedge clk); a_v = 1; a_d = a_hex[i];
        end
        @(negedge clk); a_v = 0;
        for (i = 0; i < N; i = i + 1) begin         // column i: bank g gets bytes 4g to 4g+3
            for (j = 0; j < 8; j = j + 1) b_col[j*K +: K] = b_hex[8*i + j];
            for (g = 0; g < G; g = g + 1) begin
                @(negedge clk); b_we = {G{1'b0}}; b_we[g] = 1'b1; b_wa = i; b_wd = b_col[g*32 +: 32];
            end
        end
        @(negedge clk); b_we = {G{1'b0}}; b_wa = N - 1; b_wd = 32'hdeadbeef;    // no enable: this must change nothing
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        cycles = 1;
        while (!done) begin
            @(negedge clk);
            cycles = cycles + 1;
            if (cycles > 100000) $fatal(1, "no done");
        end
        @(negedge clk);                 // done rises with the last word: let the logger below take it
        $fdisplay(fd, "cycles %0d", cycles);
        $fclose(fd);
        $finish;
    end
    always @(posedge clk) if (c_v) $fdisplay(fd, "%h", c_d);
endmodule
