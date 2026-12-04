// dsp_study/dsp/full_precision/nl.v — the exp unit as a table, full precision (PLAN.md, exp.md D40 and D39).
// It is a copy of dsp/nl.v with the exp unit of the full-precision softmax in place of the EXP and LOG tables.
// Function: it applies P = 2^-u to each value of a word. u has UB bits, with 12 fraction bits (log2 units). P has 17
//   bits: the largest code is 2^17 - 1.
// Top module: nl_clb. Other module: nl_table, the table of the exp unit. ref.py writes it. Do not edit it.
// Speed: one word in each cycle; 4 cycles through.
// Hardware: CLBs only. No head uses this file: dsp_softmax has the same unit in its lanes (softmax.v).
// Test: run.py sim nl.

// nl_table: The table of the exp unit: 256 entries of 2^(-i/256), each with the step to the next entry. ref.py
//   writes it (nl_table_text). Do not edit it.
module nl_table #(
    parameter MODE = 2                      // 2 EXP: the table of 2^(-i/256). It is the only mode
) (
    input  wire [7:0]  x,                   // i: the top 8 fraction bits of the exp input u
    output wire [26:0] y                    // {t[i] - t[i+1] (9 bits), t[i] (18 bits)}, t[i] = round(2^17 2^(-i/256))
);
    function [26:0] exp27;
        input [7:0] v;
        case (v)
            8'h00: exp27 = 27'h58a0000;  8'h01: exp27 = 27'h589fe9e;  8'h02: exp27 = 27'h581fd3c;  8'h03: exp27 = 27'h581fbdc;
            8'h04: exp27 = 27'h579fa7c;  8'h05: exp27 = 27'h579f91e;  8'h06: exp27 = 27'h575f7c0;  8'h07: exp27 = 27'h571f663;
            8'h08: exp27 = 27'h569f507;  8'h09: exp27 = 27'h569f3ad;  8'h0a: exp27 = 27'h565f253;  8'h0b: exp27 = 27'h561f0fa;
            8'h0c: exp27 = 27'h55defa2;  8'h0d: exp27 = 27'h559ee4b;  8'h0e: exp27 = 27'h559ecf5;  8'h0f: exp27 = 27'h551eb9f;
            8'h10: exp27 = 27'h54dea4b;  8'h11: exp27 = 27'h54de8f8;  8'h12: exp27 = 27'h545e7a5;  8'h13: exp27 = 27'h545e654;
            8'h14: exp27 = 27'h541e503;  8'h15: exp27 = 27'h53de3b3;  8'h16: exp27 = 27'h539e264;  8'h17: exp27 = 27'h535e116;
            8'h18: exp27 = 27'h531dfc9;  8'h19: exp27 = 27'h52dde7d;  8'h1a: exp27 = 27'h529dd32;  8'h1b: exp27 = 27'h529dbe8;
            8'h1c: exp27 = 27'h521da9e;  8'h1d: exp27 = 27'h521d956;  8'h1e: exp27 = 27'h51dd80e;  8'h1f: exp27 = 27'h515d6c7;
            8'h20: exp27 = 27'h515d582;  8'h21: exp27 = 27'h515d43d;  8'h22: exp27 = 27'h50dd2f8;  8'h23: exp27 = 27'h509d1b5;
            8'h24: exp27 = 27'h509d073;  8'h25: exp27 = 27'h501cf31;  8'h26: exp27 = 27'h501cdf1;  8'h27: exp27 = 27'h4fdccb1;
            8'h28: exp27 = 27'h4f9cb72;  8'h29: exp27 = 27'h4f5ca34;  8'h2a: exp27 = 27'h4f1c8f7;  8'h2b: exp27 = 27'h4f1c7bb;
            8'h2c: exp27 = 27'h4edc67f;  8'h2d: exp27 = 27'h4e5c544;  8'h2e: exp27 = 27'h4e5c40b;  8'h2f: exp27 = 27'h4e1c2d2;
            8'h30: exp27 = 27'h4ddc19a;  8'h31: exp27 = 27'h4ddc063;  8'h32: exp27 = 27'h4d5bf2c;  8'h33: exp27 = 27'h4d5bdf7;
            8'h34: exp27 = 27'h4d1bcc2;  8'h35: exp27 = 27'h4cdbb8e;  8'h36: exp27 = 27'h4c9ba5b;  8'h37: exp27 = 27'h4c9b929;
            8'h38: exp27 = 27'h4c1b7f7;  8'h39: exp27 = 27'h4c1b6c7;  8'h3a: exp27 = 27'h4bdb597;  8'h3b: exp27 = 27'h4b9b468;
            8'h3c: exp27 = 27'h4b5b33a;  8'h3d: exp27 = 27'h4b5b20d;  8'h3e: exp27 = 27'h4adb0e0;  8'h3f: exp27 = 27'h4adafb5;
            8'h40: exp27 = 27'h4a9ae8a;  8'h41: exp27 = 27'h4a5ad60;  8'h42: exp27 = 27'h4a5ac37;  8'h43: exp27 = 27'h49dab0e;
            8'h44: exp27 = 27'h49da9e7;  8'h45: exp27 = 27'h499a8c0;  8'h46: exp27 = 27'h495a79a;  8'h47: exp27 = 27'h495a675;
            8'h48: exp27 = 27'h48da550;  8'h49: exp27 = 27'h48da42d;  8'h4a: exp27 = 27'h489a30a;  8'h4b: exp27 = 27'h489a1e8;
            8'h4c: exp27 = 27'h481a0c6;  8'h4d: exp27 = 27'h4819fa6;  8'h4e: exp27 = 27'h47d9e86;  8'h4f: exp27 = 27'h4799d67;
            8'h50: exp27 = 27'h4759c49;  8'h51: exp27 = 27'h4759b2c;  8'h52: exp27 = 27'h4719a0f;  8'h53: exp27 = 27'h46d98f3;
            8'h54: exp27 = 27'h46997d8;  8'h55: exp27 = 27'h46996be;  8'h56: exp27 = 27'h46195a4;  8'h57: exp27 = 27'h465948c;
            8'h58: exp27 = 27'h45d9373;  8'h59: exp27 = 27'h459925c;  8'h5a: exp27 = 27'h4599146;  8'h5b: exp27 = 27'h4559030;
            8'h5c: exp27 = 27'h4518f1b;  8'h5d: exp27 = 27'h4518e07;  8'h5e: exp27 = 27'h44d8cf3;  8'h5f: exp27 = 27'h4498be0;
            8'h60: exp27 = 27'h4458ace;  8'h61: exp27 = 27'h44589bd;  8'h62: exp27 = 27'h43d88ac;  8'h63: exp27 = 27'h43d879d;
            8'h64: exp27 = 27'h43d868e;  8'h65: exp27 = 27'h435857f;  8'h66: exp27 = 27'h4358472;  8'h67: exp27 = 27'h4318365;
            8'h68: exp27 = 27'h4318259;  8'h69: exp27 = 27'h42d814d;  8'h6a: exp27 = 27'h4298042;  8'h6b: exp27 = 27'h4257f38;
            8'h6c: exp27 = 27'h4217e2f;  8'h6d: exp27 = 27'h4217d27;  8'h6e: exp27 = 27'h41d7c1f;  8'h6f: exp27 = 27'h41d7b18;
            8'h70: exp27 = 27'h4157a11;  8'h71: exp27 = 27'h415790c;  8'h72: exp27 = 27'h4157807;  8'h73: exp27 = 27'h40d7702;
            8'h74: exp27 = 27'h40d75ff;  8'h75: exp27 = 27'h40974fc;  8'h76: exp27 = 27'h40973fa;  8'h77: exp27 = 27'h40572f8;
            8'h78: exp27 = 27'h40171f7;  8'h79: exp27 = 27'h3fd70f7;  8'h7a: exp27 = 27'h3fd6ff8;  8'h7b: exp27 = 27'h3f96ef9;
            8'h7c: exp27 = 27'h3f56dfb;  8'h7d: exp27 = 27'h3f56cfe;  8'h7e: exp27 = 27'h3f16c01;  8'h7f: exp27 = 27'h3ed6b05;
            8'h80: exp27 = 27'h3ed6a0a;  8'h81: exp27 = 27'h3e9690f;  8'h82: exp27 = 27'h3e56815;  8'h83: exp27 = 27'h3e1671c;
            8'h84: exp27 = 27'h3e16624;  8'h85: exp27 = 27'h3e1652c;  8'h86: exp27 = 27'h3d96434;  8'h87: exp27 = 27'h3d9633e;
            8'h88: exp27 = 27'h3d56248;  8'h89: exp27 = 27'h3d56153;  8'h8a: exp27 = 27'h3d1605e;  8'h8b: exp27 = 27'h3cd5f6a;
            8'h8c: exp27 = 27'h3cd5e77;  8'h8d: exp27 = 27'h3c95d84;  8'h8e: exp27 = 27'h3c55c92;  8'h8f: exp27 = 27'h3c55ba1;
            8'h90: exp27 = 27'h3bd5ab0;  8'h91: exp27 = 27'h3c159c1;  8'h92: exp27 = 27'h3bd58d1;  8'h93: exp27 = 27'h3b957e2;
            8'h94: exp27 = 27'h3b556f4;  8'h95: exp27 = 27'h3b55607;  8'h96: exp27 = 27'h3b1551a;  8'h97: exp27 = 27'h3ad542e;
            8'h98: exp27 = 27'h3ad5343;  8'h99: exp27 = 27'h3a95258;  8'h9a: exp27 = 27'h3a9516e;  8'h9b: exp27 = 27'h3a55084;
            8'h9c: exp27 = 27'h3a14f9b;  8'h9d: exp27 = 27'h3a14eb3;  8'h9e: exp27 = 27'h39d4dcb;  8'h9f: exp27 = 27'h3994ce4;
            8'ha0: exp27 = 27'h3994bfe;  8'ha1: exp27 = 27'h3954b18;  8'ha2: exp27 = 27'h3954a33;  8'ha3: exp27 = 27'h391494e;
            8'ha4: exp27 = 27'h38d486a;  8'ha5: exp27 = 27'h38d4787;  8'ha6: exp27 = 27'h38946a4;  8'ha7: exp27 = 27'h38545c2;
            8'ha8: exp27 = 27'h38544e1;  8'ha9: exp27 = 27'h3854400;  8'haa: exp27 = 27'h37d431f;  8'hab: exp27 = 27'h37d4240;
            8'hac: exp27 = 27'h37d4161;  8'had: exp27 = 27'h3794082;  8'hae: exp27 = 27'h3753fa4;  8'haf: exp27 = 27'h3753ec7;
            8'hb0: exp27 = 27'h3713dea;  8'hb1: exp27 = 27'h36d3d0e;  8'hb2: exp27 = 27'h36d3c33;  8'hb3: exp27 = 27'h3693b58;
            8'hb4: exp27 = 27'h3693a7e;  8'hb5: exp27 = 27'h36539a4;  8'hb6: exp27 = 27'h36538cb;  8'hb7: exp27 = 27'h36137f2;
            8'hb8: exp27 = 27'h35d371a;  8'hb9: exp27 = 27'h35d3643;  8'hba: exp27 = 27'h359356c;  8'hbb: exp27 = 27'h3553496;
            8'hbc: exp27 = 27'h35533c1;  8'hbd: exp27 = 27'h35532ec;  8'hbe: exp27 = 27'h3513217;  8'hbf: exp27 = 27'h34d3143;
            8'hc0: exp27 = 27'h34d3070;  8'hc1: exp27 = 27'h3492f9d;  8'hc2: exp27 = 27'h3492ecb;  8'hc3: exp27 = 27'h3452df9;
            8'hc4: exp27 = 27'h3412d28;  8'hc5: exp27 = 27'h3412c58;  8'hc6: exp27 = 27'h33d2b88;  8'hc7: exp27 = 27'h33d2ab9;
            8'hc8: exp27 = 27'h33929ea;  8'hc9: exp27 = 27'h339291c;  8'hca: exp27 = 27'h335284e;  8'hcb: exp27 = 27'h3352781;
            8'hcc: exp27 = 27'h33126b4;  8'hcd: exp27 = 27'h32d25e8;  8'hce: exp27 = 27'h32d251d;  8'hcf: exp27 = 27'h3292452;
            8'hd0: exp27 = 27'h3292388;  8'hd1: exp27 = 27'h32522be;  8'hd2: exp27 = 27'h32521f5;  8'hd3: exp27 = 27'h321212c;
            8'hd4: exp27 = 27'h3212064;  8'hd5: exp27 = 27'h31d1f9c;  8'hd6: exp27 = 27'h31d1ed5;  8'hd7: exp27 = 27'h3191e0e;
            8'hd8: exp27 = 27'h3151d48;  8'hd9: exp27 = 27'h3151c83;  8'hda: exp27 = 27'h3111bbe;  8'hdb: exp27 = 27'h3111afa;
            8'hdc: exp27 = 27'h3111a36;  8'hdd: exp27 = 27'h3091972;  8'hde: exp27 = 27'h30d18b0;  8'hdf: exp27 = 27'h30517ed;
            8'he0: exp27 = 27'h309172c;  8'he1: exp27 = 27'h301166a;  8'he2: exp27 = 27'h30515aa;  8'he3: exp27 = 27'h2fd14e9;
            8'he4: exp27 = 27'h2fd142a;  8'he5: exp27 = 27'h2fd136b;  8'he6: exp27 = 27'h2f912ac;  8'he7: exp27 = 27'h2f911ee;
            8'he8: exp27 = 27'h2f51130;  8'he9: exp27 = 27'h2f51073;  8'hea: exp27 = 27'h2f10fb6;  8'heb: exp27 = 27'h2ed0efa;
            8'hec: exp27 = 27'h2ed0e3f;  8'hed: exp27 = 27'h2ed0d84;  8'hee: exp27 = 27'h2e90cc9;  8'hef: exp27 = 27'h2e50c0f;
            8'hf0: exp27 = 27'h2e90b56;  8'hf1: exp27 = 27'h2e10a9c;  8'hf2: exp27 = 27'h2e109e4;  8'hf3: exp27 = 27'h2e1092c;
            8'hf4: exp27 = 27'h2dd0874;  8'hf5: exp27 = 27'h2d907bd;  8'hf6: exp27 = 27'h2d90707;  8'hf7: exp27 = 27'h2d90651;
            8'hf8: exp27 = 27'h2d5059b;  8'hf9: exp27 = 27'h2d504e6;  8'hfa: exp27 = 27'h2d10431;  8'hfb: exp27 = 27'h2cd037d;
            8'hfc: exp27 = 27'h2cd02ca;  8'hfd: exp27 = 27'h2cd0217;  8'hfe: exp27 = 27'h2c90164;  8'hff: exp27 = 27'h2c900b2;
            default: exp27 = 27'h0000000;
        endcase
    endfunction

    generate
        if (MODE == 2) begin : g_exp
            assign y = exp27(x);
        end else begin : g_bad_param
            nl_table_mode_outside_domain u_bad ();
        end
    endgenerate
endmodule

// nl_clb: The exp unit as tables: Q units, one for each value of the word. One word in each cycle.
module nl_clb #(                              // one parameter on each line: the top generator reads this header
    parameter E = 64,                         // elements in one window
    parameter Q = 8,                          // values in one word
    parameter MODE = 2,                       // 2 EXP: the only mode
    parameter UB = 17,                        // bits of one input value u: 12 fraction bits
    parameter PB = 17                         // bits of one output value P: do not set it
) (
    input  wire            clk,
    input  wire            reset,
    input  wire            in_v,
    input  wire [Q*UB-1:0] in_d,
    output wire            in_rdy,
    output reg             out_v,
    output reg  [Q*PB-1:0] out_d
);
    localparam KE = 12;                       // fraction bits of u
    localparam ZW = UB - KE;                  // integer bits of u

    // Guard: a window has whole words, MODE is EXP, and u has 1 to 8 integer bits.
    generate
        if (Q < 1 || E < Q || E % Q != 0 || MODE != 2 || PB != 17 || ZW < 1 || ZW > 8) begin : g_bad_param
            nl_clb_parameters_outside_domain u_bad ();
        end
    endgenerate

    function [KE:0] step;                     // the table step x the low bits of u, in CLBs: one add for each bit
        input [8:0] slope;
        input [KE-9:0] r;
        integer i;
        begin
            step = {(KE+1){1'b0}};
            for (i = 0; i < KE - 8; i = i + 1) if (r[i]) step = step + ({{(KE-8){1'b0}}, slope} << i);
        end
    endfunction

    assign in_rdy = 1'b1;
    reg            in_vq, v1, v2q;            // the input word, registered; then the stages of the unit
    reg [Q*UB-1:0] in_q;
    always @(posedge clk) begin
        in_vq <= !reset && in_v;
        v1    <= !reset && in_vq;
        v2q   <= !reset && v1;
        out_v <= !reset && v2q;
        in_q  <= in_d;
    end
    // A lane: the table, the linear step, and the shift by the integer part of u with a rounding.
    genvar g;
    generate
        for (g = 0; g < Q; g = g + 1) begin : lane
            wire [UB-1:0] uu = in_q[g*UB +: UB];
            wire [26:0]   tq;
            nl_table #(.MODE(MODE)) u_t (.x(uu[KE-1:KE-8]), .y(tq));
            reg  [26:0]   t1;
            reg  [KE-9:0] r1;
            reg  [ZW-1:0] z1, z2;
            reg  [17:0]   v2;
            wire [KE:0]   st = step(t1[26:18], r1);
            wire [18:0]   ys = {v2, 1'b0} >> z2;                     // 2 val >> z; then (ys + 1) >> 1 rounds
            wire [18:0]   yr = ys + 19'd1;
            always @(posedge clk) begin
                t1 <= tq;           r1 <= uu[KE-9:0];       z1 <= uu[UB-1:KE];
                v2 <= t1[17:0] - {9'd0, st[KE:KE-8]};       z2 <= z1;
                out_d[g*PB +: PB] <= yr[18] ? {PB{1'b1}} : yr[PB:1];
            end
        end
    endgenerate
endmodule
