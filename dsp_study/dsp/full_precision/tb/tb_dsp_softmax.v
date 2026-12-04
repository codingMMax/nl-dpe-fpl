// dsp/full_precision/tb/tb_dsp_softmax.v: a copy of tb/tb_dsp_softmax.v with the widths of the full-precision
// softmax (SB, OB, the exp scale). Streams the scores and o_part from hex files into dsp_softmax, logs P and O, and the
// cycles.
`timescale 1ns/1ps
module tb_dsp_softmax;
    parameter S = 64, BKV = 16, N = 128, D = 64, C = 64, OW = 29, LN = 7, SO = 5, FS = 28;
    parameter SB = 22, OB = 8, CSH = 1, CC = 36933, CE = 17, PB = 17;
    localparam Q = C / 8, TO = D * Q / BKV, B = N / BKV, T = S * (BKV / Q);
    reg clk = 0, reset = 1, start = 0;
    wire s_rd, p_v, op_rd, y_v, done;
    reg  [Q*SB-1:0] s_d = 0;
    reg  [TO*OW-1:0] op_d = 0;
    wire [Q*PB-1:0] p_d;
    wire [TO*OB-1:0] y_d;
    dsp_softmax #(.S(S), .BKV(BKV), .N(N), .D(D), .C(C), .OW(OW), .LN(LN), .SO(SO), .FS(FS), .SB(SB), .OB(OB),
                  .CSH(CSH), .CC(CC), .CE(CE)) dut (
        .clk(clk), .reset(reset), .start(start), .s_rd(s_rd), .s_d(s_d), .p_v(p_v), .p_d(p_d),
        .op_rd(op_rd), .op_d(op_d), .y_v(y_v), .y_d(y_d), .done(done));
    always #5 clk = ~clk;

    reg [Q*SB-1:0]  s_hex  [0:B*T-1];
    reg [TO*OW-1:0] op_hex [0:B*T-1];
    integer si = 0, oi = 0, cycles, fd, fy;
    reg [1023:0] dir;
    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        $readmemh({dir, "/s.hex"}, s_hex);
        $readmemh({dir, "/op.hex"}, op_hex);
        fd = $fopen({dir, "/p.out"}, "w");
        fy = $fopen({dir, "/y.out"}, "w");
        repeat (3) @(negedge clk);
        reset = 0;
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        cycles = 1;
        while (!done) begin
            @(negedge clk);
            cycles = cycles + 1;
            if (cycles > 2000000) $fatal(1, "no done");
        end
        @(negedge clk);
        $fdisplay(fy, "cycles %0d", cycles);
        $fclose(fd);
        $fclose(fy);
        $finish;
    end
    always @(negedge clk) begin
        if (s_rd) begin s_d = s_hex[si]; si = si + 1; end
        if (op_rd) begin op_d = op_hex[oi]; oi = oi + 1; end
    end
    always @(posedge clk) begin
        if (p_v) $fdisplay(fd, "%h", p_d);
        if (y_v) $fdisplay(fy, "%h", y_d);
    end
endmodule
