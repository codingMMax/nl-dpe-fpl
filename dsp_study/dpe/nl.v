// dsp_study/dpe/nl.v — the EXP/LOG unit on one crossbar.
// Function: it applies EXP or LOG to each int8 value of a window. MODE 2 is EXP. MODE 3 is LOG.
// Top module: nl_acam. Other modules: xpose (the transposer) and nl_acam_xbar (the crossbar).
// Speed: one window in 10 cycles; 37 cycles through.
// Hardware: 1 crossbar and two transposers.
// Test: tb/check_nl.py, and tb/check_xpose.py for the transposer. Simulate with -DSIM -DXBAR and rtl/sim/dpe_nldpe.v.
// hybrid/nl.v has the same modules. scripts/check_modules.py checks that the copies are identical.

// xpose: The transposer. It converts a window between bit planes and values. It has two banks, thus windows pass with
//   no gap.
module xpose #(
    parameter E = 64,                       // elements in one window; the word is E bits
    parameter P2B = 1                       // 1: planes in, values out; 0: values in, planes out
) (
    input  wire         clk,
    input  wire         reset,
    input  wire         in_v,
    input  wire [E-1:0] in_d,
    output wire         in_rdy,
    input  wire         out_go,
    output wire         out_pend,
    output reg          out_v,
    output reg  [E-1:0] out_d
);
    localparam NB = E / 8;                  // bytes in one value word
    reg [8*E-1:0] b0, b1;                   // the banks: word w as it arrived at bits w E .. w E + E - 1
    reg [1:0]     full;                     // a bank holds a complete window not yet read out
    reg [2:0]     wi, ro;                   // the word being written / read
    reg           wb, rb, reading;
    wire take = in_v && in_rdy;
    assign in_rdy   = !full[wb];
    assign out_pend = !reading && (rb ? full[1] : full[0]);

    genvar w, i, j, b;
    generate
        for (w = 0; w < 8; w = w + 1) begin : wr
            always @(posedge clk) begin
                if (take && wi == w && !wb) b0[w*E +: E] <= in_d;
                if (take && wi == w &&  wb) b1[w*E +: E] <= in_d;
            end
        end
    endgenerate

    // Each bank, transposed. The wiring is fixed.
    // Values out: byte j of word w is element w NB + j. Planes out: bit i of plane word b is bit b of element i.
    wire [8*E-1:0] t0, t1;
    generate
        if (P2B) begin : p2b
            for (w = 0; w < 8; w = w + 1) begin : ww
                for (j = 0; j < NB; j = j + 1) begin : jj
                    for (b = 0; b < 8; b = b + 1) begin : bb
                        assign t0[w*E + j*8 + b] = b0[b*E + w*NB + j];
                        assign t1[w*E + j*8 + b] = b1[b*E + w*NB + j];
                    end
                end
            end
        end else begin : b2p
            for (b = 0; b < 8; b = b + 1) begin : bb
                for (i = 0; i < E; i = i + 1) begin : ii
                    assign t0[b*E + i] = b0[(i / NB)*E + (i % NB)*8 + b];
                    assign t1[b*E + i] = b1[(i / NB)*E + (i % NB)*8 + b];
                end
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (reset) begin
            full <= 2'b00; wi <= 3'd0; ro <= 3'd0; wb <= 1'b0; rb <= 1'b0; reading <= 1'b0; out_v <= 1'b0;
        end else begin
            if (take) begin
                wi <= wi + 3'd1;
                if (wi == 3'd7) begin
                    wb <= ~wb;
                    if (!wb) full[0] <= 1'b1; else full[1] <= 1'b1;
                end
            end
            if (reading) begin                                   // the writer never touches the bank being read
                ro <= ro + 3'd1;
                if (ro == 3'd7) begin
                    if (!rb) full[0] <= 1'b0; else full[1] <= 1'b0;
                    rb <= ~rb;
                    reading <= out_go && (rb ? full[0] : full[1]);   // straight on with the other bank, or stop
                end
            end else if (out_go && out_pend) begin
                reading <= 1'b1;
            end
            out_v <= reading;
            case ({rb, ro})
                4'd0:  out_d <= t0[0*E +: E];
                4'd1:  out_d <= t0[1*E +: E];
                4'd2:  out_d <= t0[2*E +: E];
                4'd3:  out_d <= t0[3*E +: E];
                4'd4:  out_d <= t0[4*E +: E];
                4'd5:  out_d <= t0[5*E +: E];
                4'd6:  out_d <= t0[6*E +: E];
                4'd7:  out_d <= t0[7*E +: E];
                4'd8:  out_d <= t1[0*E +: E];
                4'd9:  out_d <= t1[1*E +: E];
                4'd10: out_d <= t1[2*E +: E];
                4'd11: out_d <= t1[3*E +: E];
                4'd12: out_d <= t1[4*E +: E];
                4'd13: out_d <= t1[5*E +: E];
                4'd14: out_d <= t1[6*E +: E];
                default: out_d <= t1[7*E +: E];
            endcase
        end
    end
endmodule

// nl_acam: The EXP/LOG unit on one crossbar: values to bit planes, one crossbar, bit planes to values.
module nl_acam #(                             // one parameter on each line: the top generator reads this header
    parameter E = 64,                         // elements in one window (= I)
    parameter Q = 8,                          // values in one word; E = 8 Q
    parameter MODE = 2,                       // 2 EXP, 3 LOG (the nl_dpe_control codes)
    parameter R = 128,                        // the crossbar
    parameter C = 64
) (
    input  wire           clk,
    input  wire           reset,
    input  wire           in_v,
    input  wire [Q*8-1:0] in_d,
    output wire           in_rdy,
    output wire           out_v,
    output wire [Q*8-1:0] out_d
);
    // Guard: E = 8 Q, the window fits the crossbar, and MODE is EXP or LOG.
    generate
        if (E != 8 * Q || E > R || E > C || (MODE != 2 && MODE != 3)) begin : g_bad_param
            nl_acam_parameters_outside_domain u_bad ();
        end
    endgenerate

    wire         pl_v;                        // a plane of the input window is out: the crossbar's strobe
    wire [E-1:0] pl_d;
    wire [C-1:0] dout;
    wire         full;
    reg  [2:0]   pn;                          // planes of the running burst already out
    wire         go = !(pl_v && pn[2] && pn[1]);     // not while planes 6 and 7 are out (the header)
    always @(posedge clk) begin
        if (reset) pn <= 3'd0;
        else if (pl_v) pn <= pn + 3'd1;
    end

    xpose #(.E(E), .P2B(0)) xin (.clk(clk), .reset(reset), .in_v(in_v), .in_d(in_d), .in_rdy(in_rdy),
                                 .out_go(go), .out_pend(), .out_v(pl_v), .out_d(pl_d));
    wire [R-1:0] din;
    generate
        if (R > E) begin : pad
            assign din = {{(R - E){1'b0}}, pl_d};
        end else begin : no_pad
            assign din = pl_d;
        end
    endgenerate
    nl_acam_xbar #(.R(R), .C(C), .MODE(MODE)) x (.clk(clk), .reset(reset), .data_in(din), .w_buf_en(pl_v),
                                                 .data_out(dout), .done(), .full(full));
    xpose #(.E(E), .P2B(1)) xout (.clk(clk), .reset(reset), .in_v(full), .in_d(dout[E-1:0]), .in_rdy(),
                                  .out_go(1'b1), .out_pend(), .out_v(out_v), .out_d(out_d));
endmodule

// nl_acam_xbar: One crossbar with identity weights and a fixed ACAM form.
module nl_acam_xbar #(
    parameter R = 128,
    parameter C = 64,
    parameter [1:0] MODE = 2'b10
) (
    input  wire         clk,
    input  wire         reset,
    input  wire [R-1:0] data_in,
    input  wire         w_buf_en,
    output wire [C-1:0] data_out,
    output wire         done,
    output wire         full
);
`ifdef SIM
    dpe #(.KERNEL_WIDTH(R), .NUM_COLS(C)) u_dpe (
`else
    dpe u_dpe (
`endif
        .clk(clk), .reset(reset), .data_in(data_in), .nl_dpe_control(MODE),
        .shift_add_control(1'b0), .w_buf_en(w_buf_en), .shift_add_bypass(1'b0), .load_output_reg(1'b0),
        .load_input_reg(1'b0), .data_out(data_out), .dpe_done(done), .reg_full(full));
endmodule
