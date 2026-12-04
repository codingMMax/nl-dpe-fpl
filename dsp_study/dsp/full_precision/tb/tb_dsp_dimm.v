// dsp/full_precision/tb/tb_dsp_dimm.v: a copy of tb/tb_dsp_dimm.v with AB and BB, the bits of one A and one B value.
// Streams A rows (a.hex), B rows (b.hex) and jobs (ja.hex, jb.hex) into dsp_dimm as
// value words, honoring a_rdy / b_rdy / j_rdy (a word is presented at the negedge and taken at the posedge if the ready
// is high then), and logs every event with its cycle: "w <cycle> <hex>" a word of C, "j <cycle> <a> <b>" a job taken,
// "d <cycle>" a done pulse, "r <cycle>" a reset release. Plusargs: +dir= the files, +na= +nb= the words of A and B,
// +nj= the jobs, +early=1 the jobs queued while the operands still load (the jobs must wait for their slots), +gaps=1
// idle cycles inside the streams (every third word, five cycles between jobs), +reset_after=n a reset n cycles after
// the first job is taken, then the whole stimulus again (the checker reads the words after the last "r").
`timescale 1ns/1ps
module tb_dsp_dimm;
    parameter M = 64, K = 64, N = 16, TN = 8, CH = 4, Q = 8, A_SLOTS = 2, B_SLOTS = 8, TRANS_B = 1, SHIFT = 5, OW = 0;
    parameter A_UNS = 0, CPW = 1, AB = 8, BB = 8;
    parameter AMAX = 1 << 16, BMAX = 1 << 16, JMAX = 1 << 10;
    localparam CW  = (OW > 0) ? OW : 8;
    localparam LJA = (A_SLOTS > 1) ? $clog2(A_SLOTS) : 1;
    localparam LJB = (B_SLOTS > 1) ? $clog2(B_SLOTS) : 1;
    reg clk = 0, reset = 1, a_v = 0, b_v = 0, j_v = 0;
    reg  [Q*AB-1:0]  a_d = 0;
    reg  [Q*BB-1:0]  b_d = 0;
    reg  [LJA-1:0]   j_a = 0;
    reg  [LJB-1:0]   j_b = 0;
    wire a_rdy, b_rdy, j_rdy, c_v, busy, done;
    wire [TN*CW-1:0] c_d;
    dsp_dimm #(.M(M), .K(K), .N(N), .TN(TN), .CH(CH), .Q(Q), .A_SLOTS(A_SLOTS), .B_SLOTS(B_SLOTS), .TRANS_B(TRANS_B),
               .SHIFT(SHIFT), .OW(OW), .A_UNS(A_UNS), .CPW(CPW), .AB(AB), .BB(BB)) dut (.clk(clk), .reset(reset),
        .a_v(a_v), .a_d(a_d), .a_rdy(a_rdy), .b_v(b_v), .b_d(b_d), .b_rdy(b_rdy),
        .j_v(j_v), .j_a(j_a), .j_b(j_b), .j_rdy(j_rdy), .c_v(c_v), .c_d(c_d), .busy(busy), .done(done));
    always #5 clk = ~clk;

    reg [Q*AB-1:0] a_hex [0:AMAX-1];
    reg [Q*BB-1:0] b_hex [0:BMAX-1];
    reg [LJA-1:0] ja_hex [0:JMAX-1];
    reg [LJB-1:0] jb_hex [0:JMAX-1];
    integer na, nb, nj, early, gaps, reset_after;
    integer fd, cyc, jobs_taken, dones, kill, quiet;
    reg [1023:0] dir;

    // the event log, sampled at the posedge: the DUT's registered outputs show the cycle that ends there
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (c_v) $fdisplay(fd, "w %0d %h", cyc, c_d);
        if (j_v && j_rdy) begin $fdisplay(fd, "j %0d %0d %0d", cyc, j_a, j_b); jobs_taken <= jobs_taken + 1; end
        if (done) begin $fdisplay(fd, "d %0d", cyc); dones <= dones + 1; end
        if (cyc > 4000000) $fatal(1, "timeout");
        // a stall watchdog: 20,000 cycles without a handshake or a word means a wedged DUT, not a slow case
        if ((a_v && a_rdy) || (b_v && b_rdy) || (j_v && j_rdy) || c_v || reset) quiet <= 0;
        else begin quiet <= quiet + 1; if (quiet > 20000) $fatal(1, "stall"); end
    end

    // the three streams; a word is presented at the negedge and counts as taken when the ready is high there
    // (every ready is a function of registers alone, so it holds until the posedge that takes the word)
    task a_stream;
        integer i, gapped;
        begin
            i = 0; gapped = 0;
            while (i < na && !kill) begin
                @(negedge clk);
                if (gaps && (i % 3 == 1) && !gapped) begin a_v = 0; gapped = 1; end
                else begin
                    a_v = 1; a_d = a_hex[i];
                    if (a_rdy) begin i = i + 1; gapped = 0; end
                end
            end
            @(negedge clk); a_v = 0;
        end
    endtask
    task b_stream;
        integer i, gapped;
        begin
            i = 0; gapped = 0;
            while (i < nb && !kill) begin
                @(negedge clk);
                if (gaps && (i % 3 == 1) && !gapped) begin b_v = 0; gapped = 1; end
                else begin
                    b_v = 1; b_d = b_hex[i];
                    if (b_rdy) begin i = i + 1; gapped = 0; end
                end
            end
            @(negedge clk); b_v = 0;
        end
    endtask
    task j_stream;
        integer i, gapped;
        begin
            i = 0; gapped = 0;
            while (i < nj && !kill) begin
                @(negedge clk);
                if (gaps && !gapped) begin j_v = 0; repeat (4) @(negedge clk); gapped = 1; end
                else begin
                    j_v = 1; j_a = ja_hex[i]; j_b = jb_hex[i];
                    if (j_rdy) begin i = i + 1; gapped = 0; end
                end
            end
            @(negedge clk); j_v = 0;
        end
    endtask
    task streams;                       // the operands first unless +early; the FIFO rows (A_SLOTS = 0) with the jobs
        begin
            if (early) begin
                fork a_stream; b_stream; j_stream; join
            end else if (A_SLOTS > 0) begin
                fork a_stream; b_stream; join
                j_stream;
            end else begin
                b_stream;
                fork a_stream; j_stream; join
            end
        end
    endtask

    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        if (!$value$plusargs("na=%d", na)) na = 0;
        if (!$value$plusargs("nb=%d", nb)) nb = 0;
        if (!$value$plusargs("nj=%d", nj)) nj = 0;
        if (!$value$plusargs("early=%d", early)) early = 0;
        if (!$value$plusargs("gaps=%d", gaps)) gaps = 0;
        if (!$value$plusargs("reset_after=%d", reset_after)) reset_after = 0;
        if (na > 0) $readmemh({dir, "/a.hex"}, a_hex);
        $readmemh({dir, "/b.hex"}, b_hex);
        $readmemh({dir, "/ja.hex"}, ja_hex);
        $readmemh({dir, "/jb.hex"}, jb_hex);
        fd = $fopen({dir, "/c.out"}, "w");
        cyc = 0; jobs_taken = 0; dones = 0; kill = 0; quiet = 0;
        repeat (3) @(negedge clk);
        reset = 0;
        $fdisplay(fd, "r %0d", cyc);
        if (reset_after > 0) begin
            fork
                streams;
                begin
                    wait (jobs_taken >= 1);
                    repeat (reset_after) @(negedge clk);
                    kill = 1;
                end
            join
            @(negedge clk); reset = 1; a_v = 0; b_v = 0; j_v = 0;
            repeat (2) @(negedge clk);
            reset = 0; kill = 0; dones = 0; jobs_taken = 0;
            $fdisplay(fd, "r %0d", cyc);
        end
        streams;
        wait (dones >= nj);
        repeat (40) @(negedge clk);     // any stale word after the last job would be logged and counted
        $fclose(fd);
        $finish;
    end
endmodule
