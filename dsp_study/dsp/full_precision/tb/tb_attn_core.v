// dsp/full_precision/tb/tb_attn_core.v — the testbench of attn_core alone, in the full-precision folder: a copy of
// tb/tb_attn_core.v with QB (bits of one Q and K value) and OB (bits of one O value).
// It sends the Q, K and V rows (q.hex, k.hex, v.hex) into the three row ports together, gives one start pulse, and
//   writes each event to o.out.
// Row pace: RATE cycles for each row. RATE = 8 is the pace of the DSP-only head. RATE = 10 is the pace of the Hybrid
//   head. SPREAD = 1 puts the words of a row over 8 cycles.
// Parameters: RPC is the RPC of the core. OVR = 1 sets SF_DEPTH, PF_DEPTH, OF_DEPTH and LEAD from the testbench.
// Options (plusargs): +dir, +start_at, +rows_at, +gaps, +reset_after.
// Events in o.out, each with its cycle: r reset release, s start, b busy change, m softmax run start, l last row word,
//   w one word of O, d done.
// Monitors at the end of o.out: under (a read from an empty FIFO), over (a write to a full FIFO), max (the most words
//   in each FIFO), slack (the fewest cycles a word waited before the softmax took it), param.
// tb/check_core.py reads o.out and compares each word of O with the reference.
`timescale 1ns/1ps
`define CORE_PORTS (.clk(clk), .reset(reset), .start(start), .busy(busy), .done(done), \
        .q_v(q_v), .q_d(q_d), .q_rdy(q_rdy), .k_v(k_v), .k_d(k_d), .k_rdy(k_rdy), .v_v(v_v), .v_d(v_d), .v_rdy(v_rdy), \
        .o_v(o_v), .o_d(o_d))
module tb_attn_core;
    parameter NSEQ = 128, D = 64, BKV = 16, R = 128, C = 64, OW = 21, FS = 7, CH = 4;
    parameter RATE = 10, SPREAD = 0, QB = 13, OB = 16;
    parameter RPC = 0;                              // the core's RPC (the hybrid head sets 10; exp.md D8)
    parameter OVR = 0, SF_DEPTH = 256, PF_DEPTH = 128, OF_DEPTH = 256, LEAD = 64;
    localparam I = (R < C) ? R : C, Q = I / 8, TO = D * Q / BKV, NTQ = D / Q, NW = NSEQ * NTQ;
    localparam STEP = SPREAD ? 8 / NTQ : 1;         // cycles per word inside a row
    reg clk = 0, reset = 1, start = 0, q_v = 0, k_v = 0, v_v = 0;
    reg  [Q*QB-1:0] q_d = 0, k_d = 0;
    reg  [Q*8-1:0]  v_d = 0;
    wire busy, done, q_rdy, k_rdy, v_rdy, o_v;
    wire [TO*OB-1:0] o_d;
    generate                                        // one instance, named g.dut either way
        if (OVR) begin : g
            attn_core #(.NSEQ(NSEQ), .D(D), .BKV(BKV), .R(R), .C(C), .OW(OW), .FS(FS), .CH(CH),
                        .SF_DEPTH(SF_DEPTH), .PF_DEPTH(PF_DEPTH), .OF_DEPTH(OF_DEPTH), .LEAD(LEAD), .RPC(RPC),
                        .QB(QB), .OB(OB)) dut `CORE_PORTS;
        end else begin : g
            attn_core #(.NSEQ(NSEQ), .D(D), .BKV(BKV), .R(R), .C(C), .OW(OW), .FS(FS), .CH(CH),
                        .RPC(RPC), .QB(QB), .OB(OB)) dut `CORE_PORTS;
        end
    endgenerate
    always #5 clk = ~clk;

    reg [Q*QB-1:0] q_hex [0:NW-1];
    reg [Q*QB-1:0] k_hex [0:NW-1];
    reg [Q*8-1:0] v_hex [0:NW-1];
    integer start_at, rows_at, gaps, reset_after;
    integer fd, cyc, dones, starts, kill, quiet, taken, s_at, d_at, runs;
    integer un_sf, un_pf, un_of, ov_sf, ov_pf, ov_of, mx_sf, mx_pf, mx_of, sl_sf, sl_of;
    integer sf_t [0:(1<<20)-1];                     // the cycle each score word and each o_part word was pushed in
    integer of_t [0:(1<<20)-1];
    integer sf_wi, sf_ri, of_wi, of_ri;
    reg [15:0] lfsr;
    reg busy_q = 0;
    reg [1023:0] dir;
    wire take = q_v && k_v && v_v && q_rdy && k_rdy && v_rdy;

    // the event log and the monitors, sampled at the posedge: the DUT's registered outputs show the cycle that ends there
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (start) begin $fdisplay(fd, "s %0d", cyc); starts <= starts + 1; s_at = cyc; end
        if (busy !== busy_q) $fdisplay(fd, "b %0d %b", cyc, busy);
        busy_q <= busy;
        if (g.dut.sm_start) begin
            $fdisplay(fd, "m %0d", cyc);
            $display("softmax run %0d starts %0d cycles after start", runs, cyc - s_at);
            runs = runs + 1;
        end
        if (take) begin
            taken <= taken + 1;
            if (taken == NW - 1) $fdisplay(fd, "l %0d", cyc);
        end
        if (o_v) $fdisplay(fd, "w %0d %h", cyc, o_d);
        if (done) begin $fdisplay(fd, "d %0d", cyc); dones <= dones + 1; d_at = cyc; end
        if (!reset) begin
            if (g.dut.sc_v) begin sf_t[sf_wi] = cyc; sf_wi = sf_wi + 1; end
            if (g.dut.op_v) begin of_t[of_wi] = cyc; of_wi = of_wi + 1; end
            if (g.dut.s_rd) begin
                if (g.dut.sf_empty) un_sf <= un_sf + 1;
                else begin                          // a word pushed in cycle c can be taken from cycle c + 2
                    if (cyc - sf_t[sf_ri] - 2 < sl_sf) sl_sf <= cyc - sf_t[sf_ri] - 2;
                    sf_ri = sf_ri + 1;
                end
            end
            if (g.dut.op_rd) begin
                if (g.dut.of_empty) un_of <= un_of + 1;
                else begin
                    if (cyc - of_t[of_ri] - 2 < sl_of) sl_of <= cyc - of_t[of_ri] - 2;
                    of_ri = of_ri + 1;
                end
            end
            if (g.dut.pf_pop && g.dut.pf_empty) un_pf <= un_pf + 1;
            if (g.dut.sc_v && g.dut.sf_full) ov_sf <= ov_sf + 1;
            if (g.dut.p_v && g.dut.pf_full) ov_pf <= ov_pf + 1;
            if (g.dut.op_v && g.dut.of_full) ov_of <= ov_of + 1;
            if (g.dut.sf_cnt > mx_sf) mx_sf <= g.dut.sf_cnt;
            if (g.dut.pf_cnt > mx_pf) mx_pf <= g.dut.pf_cnt;
            if (g.dut.of_cnt > mx_of) mx_of <= g.dut.of_cnt;
        end
        if (cyc > 4000000) $fatal(1, "timeout");
        // a stall watchdog: 20,000 cycles without a row word, a FIFO strobe or an O word means a wedged DUT
        if (take || o_v || g.dut.s_rd || g.dut.p_v || g.dut.op_rd || start || reset) quiet <= 0;
        else begin quiet <= quiet + 1; if (quiet > 20000) $fatal(1, "stall"); end
    end

    // the rows: NSEQ rows on the three ports in step; a word is presented at the negedge, on all three ports and only
    // when the three readies are high there (each is a function of registers alone, so it holds until the posedge that
    // takes the word)
    task idle_cycle;
        begin @(negedge clk); q_v = 0; k_v = 0; v_v = 0; end
    endtask
    task gap;                           // +gaps=1: idle cycles here, each further one with probability 1/4
        begin
            lfsr = {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
            while (gaps && lfsr[0] && lfsr[1] && !kill) begin
                idle_cycle;
                lfsr = {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
            end
        end
    endtask
    task rows;
        integer i, w, got;
        begin
            for (i = 0; i < NSEQ && !kill; i = i + 1) begin
                for (w = 0; w < NTQ && !kill; w = w + 1) begin
                    repeat (STEP - 1) begin gap; idle_cycle; end
                    gap;
                    got = 0;
                    while (!got && !kill) begin
                        @(negedge clk);
                        got = q_rdy && k_rdy && v_rdy;
                        q_v = got; k_v = got; v_v = got;
                        q_d = q_hex[i*NTQ + w]; k_d = k_hex[i*NTQ + w]; v_d = v_hex[i*NTQ + w];
                    end
                end
                repeat (RATE - NTQ * STEP) begin gap; idle_cycle; end
            end
            idle_cycle;
        end
    endtask
    task stimulus;                      // start and the rows, each at its own cycle after the reset release
        begin
            fork
                begin repeat (start_at) @(negedge clk); if (!kill) begin start = 1; @(negedge clk); start = 0; end end
                begin repeat (rows_at - 1) @(negedge clk); rows; end
            join
        end
    endtask

    initial begin
        if (!$value$plusargs("dir=%s", dir)) $fatal(1, "no +dir");
        if (!$value$plusargs("start_at=%d", start_at)) start_at = 0;
        if (!$value$plusargs("rows_at=%d", rows_at)) rows_at = 1;
        if (!$value$plusargs("gaps=%d", gaps)) gaps = 0;
        if (!$value$plusargs("reset_after=%d", reset_after)) reset_after = 0;
        if (RATE < NTQ * STEP || rows_at < 1) $fatal(1, "RATE below the row's word cycles, or rows_at < 1");
        $readmemh({dir, "/q.hex"}, q_hex);
        $readmemh({dir, "/k.hex"}, k_hex);
        $readmemh({dir, "/v.hex"}, v_hex);
        fd = $fopen({dir, "/o.out"}, "w");
        cyc = 0; dones = 0; starts = 0; kill = 0; quiet = 0; taken = 0; s_at = 0; d_at = 0; runs = 0; lfsr = 16'hACE1;
        un_sf = 0; un_pf = 0; un_of = 0; ov_sf = 0; ov_pf = 0; ov_of = 0; mx_sf = 0; mx_pf = 0; mx_of = 0;
        sl_sf = 1 << 30; sl_of = 1 << 30; sf_wi = 0; sf_ri = 0; of_wi = 0; of_ri = 0;
        repeat (3) @(negedge clk);
        reset = 0;
        $fdisplay(fd, "r %0d", cyc);
        if (reset_after > 0) begin
            fork
                stimulus;
                begin
                    wait (starts >= 1);
                    repeat (reset_after) @(negedge clk);
                    kill = 1;
                end
            join
            @(negedge clk); reset = 1; q_v = 0; k_v = 0; v_v = 0; start = 0;
            $display("reset %0d cycles after start", cyc - s_at);
            repeat (2) @(negedge clk);
            $readmemh({dir, "/q2.hex"}, q_hex);     // the rerun's own data: nothing of the first run may show
            $readmemh({dir, "/k2.hex"}, k_hex);
            $readmemh({dir, "/v2.hex"}, v_hex);
            reset = 0; kill = 0; dones = 0; taken = 0; runs = 0;
            mx_sf = 0; mx_pf = 0; mx_of = 0; sl_sf = 1 << 30; sl_of = 1 << 30; sf_wi = 0; sf_ri = 0; of_wi = 0; of_ri = 0;
            $fdisplay(fd, "r %0d", cyc);
        end
        stimulus;
        wait (dones >= 1);
        repeat (40) @(negedge clk);     // any stale word after done would be logged and counted
        $display("start -> done %0d cycles", d_at - s_at);
        $fdisplay(fd, "under %0d %0d %0d", un_sf, un_pf, un_of);
        $fdisplay(fd, "over %0d %0d %0d", ov_sf, ov_pf, ov_of);
        $fdisplay(fd, "max %0d %0d %0d", mx_sf, mx_pf, mx_of);
        $fdisplay(fd, "slack %0d %0d", sl_sf, sl_of);
        $fdisplay(fd, "param %0d %0d %0d %0d", g.dut.SF_DEPTH, g.dut.PF_DEPTH, g.dut.OF_DEPTH, g.dut.LEAD);
        $fclose(fd);
        $finish;
    end
endmodule
