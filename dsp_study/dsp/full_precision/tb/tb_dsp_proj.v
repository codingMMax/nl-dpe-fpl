// dsp/full_precision/tb/tb_dsp_proj.v — the testbench of dsp_proj of the full-precision folder: a copy of
// tb/tb_dsp_proj.v with AB (bits of one value of X) and CB (bits of one value of Y).
// X: it sends the rows of x.hex as value words of DM/8 values, 8 for each row (a word is shown at the negedge, and taken
//   at the posedge when x_rdy is high there).
// W: it puts the columns of w.hex (8 words of DM/8 bytes) in the weight memories at each release of reset. The w_we
//   port stays at 0, with a wrong word on w_d. tb/tb_dsp_gemm.v tests the write port.
// Then it gives one start pulse and writes each event with its cycle to y.out, sampled at the posedge:
//   r reset release, s start, g the done of the engine (dut.gemm_done), w one word of Y, d done.
// Options (plusargs): +dir the folder of the files; +gaps=1 idle cycles in the X load (each third word);
//   +reset_after=n a reset n cycles after start, then the run again with x2.hex and w2.hex.
// The checker reads the events after the last r. The events before it show where the reset came.
`timescale 1ns/1ps
module tb_dsp_proj;
    parameter NTOK = 128, DM = 128, D = 64, TN = 8, CH = 4, SHIFT = 7, Q = 8, AB = 8, CB = 8;
    localparam GW = DM / 4, LD = $clog2(D), XB = DM * AB / 8;
    reg clk = 0, reset = 1, start = 0, x_v = 0;
    reg  [XB-1:0]  x_d = 0;
    wire x_rdy, y_v, done;
    wire [Q*CB-1:0] y_d;
    dsp_proj #(.NTOK(NTOK), .DM(DM), .D(D), .TN(TN), .CH(CH), .SHIFT(SHIFT), .Q(Q), .AB(AB), .CB(CB)) dut (.clk(clk), .reset(reset),
        .x_v(x_v), .x_d(x_d), .x_rdy(x_rdy), .w_we({GW{1'b0}}), .w_a({LD{1'b1}}), .w_d(32'hdeadbeef), .start(start),
        .y_v(y_v), .y_d(y_d), .done(done));
    always #5 clk = ~clk;

    reg [XB-1:0]   x_hex [0:8*NTOK-1];
    reg [DM-1:0]   w_hex [0:8*D-1];
    reg [DM*8-1:0] w_col [0:D-1];        // column n of W: DM bytes
    integer gaps, reset_after, fd, cyc, dones, quiet, wn, wj;
    reg [1023:0] dir;

    // The weights are in the memories before the run: bank g holds bytes 4g to 4g+3 of each column.
    task w_cols;                         // w_hex -> w_col
        begin
            for (wn = 0; wn < D; wn = wn + 1)
                for (wj = 0; wj < 8; wj = wj + 1) w_col[wn][wj*DM +: DM] = w_hex[8*wn + wj];
        end
    endtask
    genvar gb;
    generate
        for (gb = 0; gb < GW; gb = gb + 1) begin : pw
            integer n;
            always @(negedge reset)
                for (n = 0; n < D; n = n + 1) dut.u_gemm.mem[gb].b_mem[n] = w_col[n][gb*32 +: 32];
        end
    endgenerate

    // the event log, sampled at the posedge: the DUT's registered outputs show the cycle that ends there
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (start) $fdisplay(fd, "s %0d", cyc);
        if (dut.gemm_done) $fdisplay(fd, "g %0d", cyc);
        if (y_v) $fdisplay(fd, "w %0d %h", cyc, y_d);
        if (done) begin $fdisplay(fd, "d %0d", cyc); dones <= dones + 1; end
        if (cyc > 4000000) $fatal(1, "timeout");
        // a stall watchdog: 20,000 cycles without a load, a start or a word means a wedged DUT, not a slow case
        if ((x_v && x_rdy) || start || y_v || reset) quiet <= 0;
        else begin quiet <= quiet + 1; if (quiet > 20000) $fatal(1, "stall"); end
    end

    // the X load; a word is presented at the negedge and counts as taken when the ready is high there
    task x_stream;
        integer i, gapped;
        begin
            i = 0; gapped = 0;
            while (i < 8 * NTOK) begin
                @(negedge clk);
                if (gaps && (i % 3 == 1) && !gapped) begin x_v = 0; gapped = 1; end
                else begin
                    x_v = 1; x_d = x_hex[i];
                    if (x_rdy) begin i = i + 1; gapped = 0; end
                end
            end
            @(negedge clk); x_v = 0;
        end
    endtask
    task run;                           // the X load, then start for one cycle
        begin
            x_stream;
            @(negedge clk); start = 1;
            @(negedge clk); start = 0;
        end
    endtask

    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        if (!$value$plusargs("gaps=%d", gaps)) gaps = 0;
        if (!$value$plusargs("reset_after=%d", reset_after)) reset_after = 0;
        $readmemh({dir, "/x.hex"}, x_hex);
        $readmemh({dir, "/w.hex"}, w_hex);
        w_cols;
        fd = $fopen({dir, "/y.out"}, "w");
        cyc = 0; dones = 0; quiet = 0;
        repeat (3) @(negedge clk);
        reset = 0;                          // the weights go into the memories here
        $fdisplay(fd, "r %0d", cyc);
        if (reset_after > 0) begin
            run;
            repeat (reset_after) @(negedge clk);
            reset = 1; x_v = 0; start = 0;
            $readmemh({dir, "/x2.hex"}, x_hex);     // the rerun's own data: nothing of the first run may show
            $readmemh({dir, "/w2.hex"}, w_hex);
            w_cols;
            repeat (2) @(negedge clk);
            reset = 0; dones = 0;                   // the new weights go into the memories here
            $fdisplay(fd, "r %0d", cyc);
        end
        run;
        wait (dones >= 1);
        repeat (40) @(negedge clk);     // any stale word after done would be logged and counted
        $fclose(fd);
        $finish;
    end
endmodule
